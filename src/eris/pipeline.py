from dataclasses import dataclass, field
from typing import Iterable, Optional, Any, NamedTuple
from threading import local as thread_local
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import numpy as np

from Bio.Seq import Seq
from Bio.SeqFeature import SimpleLocation, SeqFeature, CompoundLocation

from mappy import ThreadBuffer

from pyfgs import GeneFinder, Model, Gene

from eris.io import TargetDatabase, GenomeAssembly
from eris.genes import ContigGenes, GeneCall
from eris.graph import OVERLAP_SLACK, AssemblyGraph, TopologyEngine
from eris.flanks import FlankSearch, BudgetRule
from eris.hub import Hubs
from eris.alignment import AlignmentBatch, AlignmentRecord, pooled_identity
from eris.interval import Context, Strand
from eris.constants import FeatureType, Orientation, Effect, DEFAULT_MAX_FLANK_DISTANCE
from eris.relation import Relation
from eris.copy_number import CopyNumber, assign_copy_numbers
from eris.locus_ends import Ends, LocusEnds


# DataClasses ----------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class LocationSegment:
    """A single continuous segment of a genomic location (e.g. an exon)."""
    contig: str
    start: int
    end: int
    strand: Strand

    def to_biopython(self) -> SimpleLocation:
        """Convert to a Biopython SimpleLocation object."""
        return SimpleLocation(self.start, self.end, self.strand)


@dataclass(slots=True)
class GenomicFeature:
    """
    Represents a biological feature (e.g. a gene, MGE) which may span multiple segments.

    Example:
        >>> seg = LocationSegment("ctg1", 100, 500, Strand.FORWARD)
        >>> feat = GenomicFeature("geneA", FeatureType.CDS, [seg])
        >>> feat.is_multi_contig
        False
    """
    id: str
    type: FeatureType
    segments: list[LocationSegment]
    qualifiers: dict[str, list[str]] = field(default_factory=dict)
    identity: Optional[float] = None  # Target identity, set only on target features

    @property
    def is_multi_contig(self) -> bool:
        """True if the feature spans more than one contig."""
        return len(set(seg.contig for seg in self.segments)) > 1

    def to_biopython(self) -> SeqFeature:
        """Convert to a Biopython SeqFeature object."""
        if len(self.segments) == 1:
            loc = self.segments[0].to_biopython()
        else:
            loc = CompoundLocation([s.to_biopython() for s in self.segments])
        return SeqFeature(location=loc, type=self.type.value, id=self.id, qualifiers=self.qualifiers)

    @property
    def bounding_start(self) -> int:
        """The absolute minimum start coordinate of all segments."""
        return self.segments[0].start

    @property
    def bounding_end(self) -> int:
        """The absolute maximum end coordinate of all segments."""
        return self.segments[-1].end

    @property
    def bounding_strand(self) -> Strand:
        """The strand of the primary (first) segment."""
        return self.segments[0].strand


@dataclass(slots=True)
class FeatureRelation:
    """
    Describes the topological relationship between a target and a contextual feature.

    Attributes:
        feature: The contextual (passenger or flanking) GenomicFeature.
        spatial: The spatial Context (e.g. UPSTREAM).
        distance_bp: Physical distance in base pairs.
        topological_dist: Distance in graph hops.
        orientation: Relative orientation (SAME or OPPOSITE).
        effect: The Effect of the insertion on the feature (NONE or DISRUPTED).
    """
    feature: GenomicFeature
    spatial: Context
    distance_bp: int
    topological_dist: int
    orientation: Orientation
    effect: Effect = Effect.NONE

    def get_relative_position(self, locus_start: int, locus_end: int) -> str:
        """Returns a string describing the relative position to a locus boundary."""
        g_start = self.feature.bounding_start
        g_end = self.feature.bounding_end
        g_strand = self.feature.bounding_strand

        if locus_end <= g_start:
            return "5_prime_flank" if g_strand == Strand.FORWARD else "3_prime_flank"
        elif locus_start >= g_end:
            return "3_prime_flank" if g_strand == Strand.FORWARD else "5_prime_flank"
        return "overlapping"


@dataclass(slots=True)
class Locus:
    """
    A single assembled genomic region containing a target of interest and its context.

    The locus may be a simple interval on one contig or a complex 'stitched' path
    across multiple contigs in an assembly graph.
    """
    id: str
    contig: str
    start: int
    end: int
    targets: list[GenomicFeature]
    passengers: list['FeatureRelation']
    upstream_flanks: list['FeatureRelation']
    downstream_flanks: list['FeatureRelation']
    fractional_depth: Optional[float] = 1.0  # Fractional depth in variant mode, copy number in collapse; None: no depth
    copy_number: Optional[CopyNumber] = None  # Collapse mode only

    def extract_sequence(self, genome: 'GenomeAssembly', graph: AssemblyGraph) -> str:
        """
        Extracts the nucleotide sequence of the locus from the assembly.

        A local locus is its slice of the contig; across the origin of a circular contig, it runs on round the circle
        (docs/adr/0001). A stitched locus follows its contig path: each contig on the strand it is read on, the edge
        overlap with the contig before it counted once, cut to the ends of the target on the first and last contigs.
        `graph` is `genome`'s assembly graph, for the edge overlaps.
        """
        if len(segments := self.targets[0].segments) == 1:
            circumference = graph.circumference(self.contig)
            if self.end <= circumference:
                return str(genome[self.contig][self.start:self.end])
            circle = str(genome[self.contig][:circumference])  # a self-link's overlap repeats the first bases
            return circle[self.start:] + circle[:self.end - circumference]

        parts, prev = [], None
        for seg in segments:
            seq = genome[seg.contig]
            if seg.strand == Strand.REVERSE:
                seq = seq.reverse_complement()
            skip = graph.overlap(prev.contig, prev.strand, seg.contig, seg.strand) if prev else 0
            parts.append(str(seq[skip:]))
            prev = seg
        path = "".join(parts)

        # Bases before the target on the first contig and after it on the last, as each is read
        first, last = segments[0], segments[-1]
        head = first.start if first.strand != Strand.REVERSE else len(genome[first.contig]) - first.end
        tail = len(genome[last.contig]) - last.end if last.strand != Strand.REVERSE else last.start
        return path[head:len(path) - tail]

# Constants ------------------------------------------------------------------------------------------------------------
MIN_SHARED_FRACTION = 0.5  # Of the shorter alignment, for two alignments to be one IS copy


# Functions ------------------------------------------------------------------------------------------------------------
def _shares_half(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    """Whether two ranges share at least half the shorter one's bases."""
    shared = min(a_end, b_end) - max(a_start, b_start)
    return shared >= MIN_SHARED_FRACTION * min(a_end - a_start, b_end - b_start)


class _AcrossOrigin(NamedTuple):
    """A target across a circular contig's origin: its two halves in the target's direction, and where it lies."""
    halves: tuple['AlignmentRecord', 'AlignmentRecord']
    start: int  # on the half before the origin
    end: int  # past the circumference, on the half after it


def halves_across_origin(alignments: 'AlignmentBatch', circumference: int) -> list[tuple[int, int]]:
    """
    Pairs of alignments on a circular contig that are the two halves of one target running across its origin
    (docs/adr/0001, #86): the same target on the same strand, one ending within OVERLAP_SLACK of where the circle
    closes and the other starting within OVERLAP_SLACK of the contig's start, with as many target bases missing
    between them, within OVERLAP_SLACK, as the circle has between them. A half before the origin may run on into the
    bases a self-link's overlap repeats. Each alignment is in one pair at most; the closest fits pair first.

    Returns:
        Each pair's indices into `alignments`, the half before the origin first.
    """
    candidates = []
    for before in np.flatnonzero(alignments.t_ends >= circumference - OVERLAP_SLACK):
        for after in np.flatnonzero(alignments.t_starts <= OVERLAP_SLACK):
            if (before == after or alignments.q_names[before] != alignments.q_names[after]
                    or alignments.strands[before] != alignments.strands[after]):
                continue
            # Read forwards, the target runs from the contig's end into its start; read backwards, the other way
            first, second = (before, after) if alignments.strands[before] != Strand.REVERSE else (after, before)
            target_gap = int(alignments.q_starts[second] - alignments.q_ends[first])
            circle_gap = int(circumference - alignments.t_ends[before] + alignments.t_starts[after])
            if (misfit := abs(target_gap - circle_gap)) <= OVERLAP_SLACK:
                candidates.append((misfit, int(before), int(after)))
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()
    for _, i, j in sorted(candidates):
        if i not in used and j not in used:
            pairs.append((i, j))
            used.update((i, j))
    return pairs


def same_copy_groups(alignments: 'AlignmentBatch', tolerance: int = 0) -> list[np.ndarray]:
    """
    Groups the alignments on one contig by the IS copy they lie on (#57, docs/adr/0006).

    Two alignments are one copy when they share at least half the shorter one's bases, as near-identical targets
    (IS1A, IS1R) aligning to one copy do, or when they are two pieces of one alignment: the same target on the same
    strand, touching or overlapping on the contig, and following on in the target in that order, as when a deletion in
    the contig splits it. Copies that merely touch or overlap by a few bases stay apart, even copies of the same target.
    Grouping is transitive.

    Args:
        alignments: The alignments on one contig.
        tolerance: Above 0, alignments up to this many bp apart on the contig are also one group.

    Returns:
        Each group's indices into `alignments`, in contig order, groups ordered by their first alignment.
    """
    order = np.lexsort((alignments.t_ends, alignments.t_starts))
    t_s, t_e = alignments.t_starts[order], alignments.t_ends[order]
    q_s, q_e = alignments.q_starts[order], alignments.q_ends[order]
    names, strands = alignments.q_names[order], alignments.strands[order]
    n = len(order)
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def pieces_of_one_alignment(i: int, j: int) -> bool:
        """j starts at or after i on the contig and touches it; do they follow on in the target, in strand order?"""
        if names[i] != names[j] or strands[i] != strands[j] or t_s[j] > t_e[i]:
            return False
        if _shares_half(q_s[i], q_e[i], q_s[j], q_e[j]):
            return False  # each covers the same part of the target, so two copies
        return bool(q_s[j] > q_s[i]) if strands[i] != Strand.REVERSE else bool(q_s[j] < q_s[i])

    for i in range(n):
        for j in range(i + 1, n):
            if t_s[j] > t_e[i] + tolerance:
                break  # sorted by start, so no later alignment reaches i either
            if (_shares_half(t_s[i], t_e[i], t_s[j], t_e[j]) or pieces_of_one_alignment(i, j)
                    or (tolerance > 0 and t_s[j] - t_e[i] <= tolerance)):
                parent[root(j)] = root(i)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    return [order[g] for g in groups.values()]


def _group_sharing_half(groups: list[list[_AcrossOrigin]], start: int, end: int) -> list[_AcrossOrigin] | None:
    """The first group with a target across the origin sharing at least half the shorter one's bases with a span."""
    return next((g for g in groups if any(_shares_half(start, end, t.start, t.end) for t in g)), None)


# Classes --------------------------------------------------------------------------------------------------------------
class LocusBuilder:
    """
    Orchestrates the assembly of loci from raw alignments and genomic context.

    It uses the TopologyEngine to resolve graph-spanning alignments and then
    identifies flanking and passenger genes for each identified locus.
    """
    __slots__ = ('topology_engine', 'genome', 'target_feature_type', 'locus_tolerance', 'alignments',
                 'flank_search', 'hubs')

    def __init__(self, topology_engine: 'TopologyEngine', genome: 'GenomeAssembly',
                 target_feature_type: FeatureType = FeatureType.CDS,
                 flank_budget: int = 3, locus_tolerance: int = 0,
                 genes: Optional[dict[str, ContigGenes]] = None,
                 max_flank_distance: Optional[int] = DEFAULT_MAX_FLANK_DISTANCE,
                 overlap_gene_fraction: Optional[float] = None):
        """
        Initialize the LocusBuilder.

        Args:
            topology_engine: The stitcher, and through it the assembly graph.
            genome: The full assembly and metadata.
            target_feature_type: Classification for primary alignment targets.
            flank_budget: The maximum number of flank genes reported on each side of a locus.
            locus_tolerance: Alignments up to this many bp apart share a locus; at 0, only those on one IS copy do.
            genes: Each contig's gene calls. A flank, at any hop, whose frame runs open from its start site back to
                a target end is disrupted (#126, #131).
            max_flank_distance: Max distance (bp) from the target to a flank, on its own contig or across the
                graph; None for no limit.
            overlap_gene_fraction: A gene crossing a target end with at least this fraction of its length inside the
                target is the target's own gene: a passenger is INSIDE it, not disrupted, and a flank is skipped as a
                piece of the target without using up the flank budget (#102). None to leave every crossing gene
                crossing.
        """
        self.topology_engine = topology_engine
        self.genome = genome
        self.target_feature_type = target_feature_type
        self.locus_tolerance = locus_tolerance
        self.hubs = Hubs(topology_engine.graph)
        rule = BudgetRule.PER_BRANCH if self._collapse else BudgetRule.SHARED
        self.flank_search = FlankSearch(topology_engine.graph, genes or {}, flank_budget, max_flank_distance, rule,
                                        overlap_gene_fraction)

    @property
    def _collapse(self) -> bool:
        """Whether loci are resolved in collapse mode, one per repeat hub, rather than variant mode."""
        return getattr(self.topology_engine, 'mode', 'variant') == 'collapse'

    def assemble(self, alignments: dict, min_coverage: float = 0.30, min_identity: float = 0.0) -> Iterable['Locus']:
        """
        The main entry point for generating loci.

        Stitches graph-spanning alignments and processes local alignments
        to produce a sequence of Locus objects. Filtering happens after stitching,
        so a low-identity fragment can still join a stitched path; the path is then
        kept or dropped on its pooled target identity. On a circular contig, a target's two halves across its origin
        are joined into one local locus first, and kept or dropped together (docs/adr/0001, #86).
        """

        # The real alignments, before stitching adds synthetic records: a hub's branches are measured from them (#65)
        locus_ends = LocusEnds(self.topology_engine.graph, self.hubs, alignments, hub_branches=self._collapse)
        # Now expects a list of paths (lists of AlignmentRecords) instead of pairs
        cleaned_alignments, resolved_paths = self.topology_engine.resolve_split_alignments(alignments)

        # Filter and yield STITCHED paths
        kept_paths = []
        for path in resolved_paths:
            # Calculate total coverage of the stitched path against the IS query
            coverage = (path[-1].q_end - path[0].q_start) / path[0].q_length
            if coverage >= min_coverage and pooled_identity(path) >= min_identity:
                kept_paths.append(path)
        if self._collapse:
            kept_paths = self._one_path_per_hub(kept_paths)
        for path in kept_paths:
            yield self._stitch(path, locus_ends)

        # Filter and yield LOCAL (unstitched) alignments
        for contig_id, batch in cleaned_alignments.items():
            if contig_id in self.topology_engine.graph.circular:
                batch, across = self._build_across_origin(contig_id, batch, locus_ends, min_coverage, min_identity)
                yield from across
            cov_mask = ((batch.q_ends - batch.q_starts) / batch.q_lengths) >= min_coverage
            id_mask = batch.identities >= min_identity
            intact_batch = batch.filter(cov_mask & id_mask)

            if len(intact_batch) > 0:
                for locus in self._build_local(contig_id, intact_batch, locus_ends):
                    yield locus

    def _one_path_per_hub(self, paths: list[list['AlignmentRecord']]) -> list[list['AlignmentRecord']]:
        """
        Keeps one stitched path per repeat hub (#14). Near-identical targets (IS1A, IS1R, ...) each stitch their own
        path through the contigs one collapsed repeat covers end to end, mostly as synthetic records, and would each
        report the whole hub. Paths whose hubs share a contig, directly or through another path, are one locus; the
        one that aligns the most target bases names it.
        """
        groups = self.hubs.group([self.hubs.of_path(path) for path in paths])

        def aligned_bases(path: list['AlignmentRecord']) -> tuple[int, float]:
            """Target bases the path's real fragments align, then pooled identity to break ties."""
            return sum(f.q_end - f.q_start for f in path if f.idx != -1), pooled_identity(path)
        return [max((paths[i] for i in members), key=aligned_bases) for _, members in groups]

    def _add_context(self, locus: 'Locus', ends: Ends) -> None:
        """Searches for the genomic context of a locus from its ends, its passengers and flanks, and adds it to it."""
        context = self.flank_search.search(ends)
        for relations, related in ((locus.passengers, context.passengers), (locus.upstream_flanks, context.upstream),
                                   (locus.downstream_flanks, context.downstream)):
            relations.extend(_feature_relation(g.gene, g.hops, g.relation) for g in related)

    def _build_local(self, contig: str, alignment_batch: 'AlignmentBatch', locus_ends: LocusEnds) -> list['Locus']:
        """
        Identifies loci within a single contig: one per IS copy its alignments lie on (see
        `same_copy_groups`), so two IS copies that only touch are two loci, each with its own strand and sides (#57).
        """
        loci = []
        for group in same_copy_groups(alignment_batch, self.locus_tolerance):
            targets = [alignment_batch.get_record(idx) for idx in group]
            ends = locus_ends.local(targets)
            span = ends.upstream

            target_features = [
                GenomicFeature(t.q_name, self.target_feature_type,
                               [LocationSegment(contig, t.t_start, t.t_end, Strand(t.strand))],
                               identity=t.identity)
                for t in targets
            ]

            # Collapse mode's copy number is set once every locus is built (see assign_copy_numbers)
            locus = Locus(
                id=f"locus_{uuid4().hex[:8]}", contig=contig, start=span.start, end=span.end,
                targets=target_features, passengers=[], upstream_flanks=[], downstream_flanks=[],
                fractional_depth=1.0 if self.genome.has_depth else None
            )

            self._add_context(locus, ends)

            loci.append(locus)

        return loci

    def _build_across_origin(self, contig: str, alignment_batch: 'AlignmentBatch', locus_ends: LocusEnds,
                             min_coverage: float, min_identity: float) -> tuple['AlignmentBatch', list['Locus']]:
        """
        The loci whose target runs across the origin of the circular `contig`, each one local locus ending past the
        circumference (docs/adr/0001, #86), and the alignments left for the contig's other loci. A target's two halves
        are kept or dropped together, on the coverage of both and their pooled identity. Targets across the origin
        that share at least half their bases, as near-identical targets on one copy do, are one locus, and so is any
        other kept alignment sharing half its bases with it, read on either side of the origin.
        """
        circumference = self.topology_engine.graph.circumference(contig)
        used = np.zeros(len(alignment_batch), dtype=bool)
        groups: list[list[_AcrossOrigin]] = []
        for before_idx, after_idx in halves_across_origin(alignment_batch, circumference):
            used[[before_idx, after_idx]] = True
            before, after = alignment_batch.get_record(before_idx), alignment_batch.get_record(after_idx)
            halves = (before, after) if before.strand != Strand.REVERSE else (after, before)
            if ((halves[1].q_end - halves[0].q_start) / before.q_length < min_coverage
                    or pooled_identity(halves) < min_identity):
                continue
            target = _AcrossOrigin(halves, before.t_start, circumference + after.t_end)
            if (group := _group_sharing_half(groups, target.start, target.end)) is None:
                groups.append([target])
            else:
                group.append(target)

        # Any other kept alignment on a copy across the origin, laid on the circle on whichever side of it it is
        loci: list[tuple[list[_AcrossOrigin], list[GenomicFeature]]] = [(group, []) for group in groups]
        kept = (alignment_batch.q_ends - alignment_batch.q_starts) / alignment_batch.q_lengths >= min_coverage
        kept &= alignment_batch.identities >= min_identity
        for idx in np.flatnonzero(kept & ~used):
            rec = alignment_batch.get_record(int(idx))
            for start, end in ((rec.t_start, rec.t_end), (rec.t_start + circumference, rec.t_end + circumference)):
                if (group := _group_sharing_half(groups, start, end)) is not None:
                    loci[groups.index(group)][1].append(GenomicFeature(
                        rec.q_name, self.target_feature_type, [LocationSegment(contig, start, end, Strand(rec.strand))],
                        identity=rec.identity))
                    used[idx] = True
                    break

        built = []
        for group, others in loci:
            targets = [GenomicFeature(t.halves[0].q_name, self.target_feature_type,
                                      [LocationSegment(contig, t.start, t.end, Strand(t.halves[0].strand))],
                                      identity=pooled_identity(t.halves)) for t in group] + others
            start = min(t.segments[0].start for t in targets)
            end = max(t.segments[0].end for t in targets)
            locus = Locus(id=f"locus_{uuid4().hex[:8]}", contig=contig, start=start, end=end, targets=targets,
                          passengers=[], upstream_flanks=[], downstream_flanks=[],
                          fractional_depth=1.0 if self.genome.has_depth else None)
            self._add_context(locus, locus_ends.across_origin(contig, start, end, Strand(group[0].halves[0].strand)))
            built.append(locus)
        return alignment_batch.filter(~used), built

    def _stitch(self, fragments: list['AlignmentRecord'], locus_ends: LocusEnds) -> 'Locus':
        """Stitches multiple fragments into a single multi-contig locus."""
        first = fragments[0]
        last = fragments[-1]

        if self._collapse:
            metric_val = 1.0  # Copy number is set once every locus is built (see assign_copy_numbers)
        elif not self.genome.has_depth:
            metric_val = None
        else:
            # Calculate the fractional flow of the stitched path
            source_depth = self.genome.contig_depths.get(first.t_name, 1.0)
            bottleneck_depth = min(self.genome.contig_depths.get(f.t_name, 1.0) for f in fragments)
            metric_val = round(bottleneck_depth / source_depth, 3) if source_depth > 0 else 1.0

        # 1. Build the multi-segment target feature across ALL fragments
        segments = [LocationSegment(f.t_name, f.t_start, f.t_end, Strand(f.strand)) for f in fragments]
        target_feature = GenomicFeature(
            id=f"{first.q_name}_stitched",
            type=self.target_feature_type,
            segments=segments,
            identity=pooled_identity(fragments)
        )

        locus = Locus(
            id=f"locus_split_{uuid4().hex[:8]}",
            contig="|".join(f.t_name for f in fragments),
            start=first.t_start,
            end=last.t_end,
            targets=[target_feature], passengers=[],
            upstream_flanks=[], downstream_flanks=[],
            fractional_depth=metric_val  # Holds either frac_depth or copy_number; NEW: Assign it to the Locus
        )

        # 2. CONTEXT: passengers across ALL fragments, including unaligned synthetic bubbles; flanks upstream from the
        # first fragment, downstream from the last
        self._add_context(locus, locus_ends.stitched(fragments))

        return locus


def _feature_relation(gene: GeneCall, hops: int, relation: Relation) -> FeatureRelation:
    """A relation of `gene`, reached across `hops` links, with the feature the report names it by."""
    feature = GenomicFeature(id=gene.id, type=FeatureType.CDS,
                             segments=[LocationSegment(gene.contig, gene.start, gene.end, gene.strand)])
    return FeatureRelation(feature=feature, spatial=relation.context, distance_bp=relation.distance_bp,
                           topological_dist=hops, orientation=relation.orientation, effect=relation.effect)


class Pipeline:
    """
    High-level eris pipeline manager.

    Orchestrates the entire workflow: contig processing, target mapping,
    gene calling, graph building, and locus assembly. Uses a thread pool
    for parallel contig processing.
    """
    __slots__ = ('target_db', '_gene_finder', 'flank_budget', 'locus_tolerance', '_executor', 'mode', 'min_coverage',
                 'min_identity', 'max_flank_distance', 'graph', 'overlap_gene_fraction')
    _THREAD_LOCAL = thread_local()

    def __init__(self, target_db: 'TargetDatabase', flank_budget: int = 3, locus_tolerance: int = 0,
                 max_workers: Optional[int] = None, mode: str = 'variant', min_coverage: float = 0.30,
                 min_identity: float = 0.0, max_flank_distance: Optional[int] = DEFAULT_MAX_FLANK_DISTANCE,
                 overlap_gene_fraction: Optional[float] = None):
        """
        Initialize the Pipeline.

        Args:
            target_db: Database of mapping targets (e.g. antibiotic resistance genes).
            flank_budget: The maximum number of flank genes reported on each side of a locus.
            locus_tolerance: Merging tolerance for adjacent hits.
            max_workers: Number of threads for parallel processing.
            mode: Resolution mode, 'variant' or 'collapse'.
            min_coverage: Minimum target coverage for a locus target to be reported.
            min_identity: Minimum target identity for a locus target to be reported.
            max_flank_distance: Max distance (bp) from a target to a flank, on its own contig or across the graph;
                None for no limit.
            overlap_gene_fraction: A gene crossing a target end with at least this fraction of its length inside the
                target is the target's own gene: a passenger is INSIDE it, not disrupted, and a flank is skipped as a
                piece of the target without using up the flank budget (#102). None to leave every crossing gene
                crossing.
        """
        self.target_db = target_db
        self.flank_budget = flank_budget
        self.locus_tolerance = locus_tolerance
        self.mode = mode
        self.min_coverage = min_coverage
        self.min_identity = min_identity
        self.max_flank_distance = max_flank_distance
        self.overlap_gene_fraction = overlap_gene_fraction
        self.graph: Optional[AssemblyGraph] = None  # the assembly graph of the genome last run, set by __call__
        self._gene_finder = GeneFinder(model=Model.Complete, whole_genome=False)
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._executor.shutdown(cancel_futures=True, wait=False)
        self._gene_finder = None

    def _process_contig(self, contig: tuple[str, Seq]) -> tuple[
        str, Optional[ContigGenes], Optional[AlignmentBatch], list[Gene]]:
        """
        Worker function for processing a single contig (Mapping + Gene Calling). Each gene's start site is read here,
        once, while the contig's sequence is at hand (#126). Returns the contig's gene calls, None if it has none, its
        target alignments, None if it has none, and the raw gene finder genes, for the gene files.
        """

        if not hasattr(self._THREAD_LOCAL, "buf"):
            self._THREAD_LOCAL.buf = ThreadBuffer()

        contig_genes, aln_batch = None, None
        contig_id, contig_seq = contig

        if alns := list(self.target_db.aligner.map(str(contig_seq), buf=self._THREAD_LOCAL.buf)):
            aln_batch = AlignmentBatch.from_mappy(contig_id, len(contig_seq), alns).swap_sides().cull_overlaps()

        sequence = bytes(contig_seq)
        if genes := self._gene_finder.find_genes(sequence):
            contig_genes = ContigGenes.from_records(contig_id, genes, sequence)

        return contig_id, contig_genes, aln_batch, genes

    def __call__(self, genome: 'GenomeAssembly', out: Optional[Any] = None) -> Iterable['Locus']:
        """Runs the full pipeline on a genome assembly."""
        alignments, contig_genes = {}, {}

        for contig_id, c_genes, a_batch, genes in self._executor.map(self._process_contig, genome):
            if c_genes:
                contig_genes[contig_id] = c_genes
                if out:
                    out.write_global_genes(contig_id, bytes(genome[contig_id]), genes)
            if a_batch:
                alignments[contig_id] = a_batch

        self.graph = graph = AssemblyGraph.from_genome(genome)
        topology_engine = TopologyEngine(graph, genome.contig_depths, mode=self.mode)
        builder = LocusBuilder(
            topology_engine=topology_engine,
            genome=genome,
            target_feature_type=self.target_db.feature_type,
            flank_budget=self.flank_budget,
            locus_tolerance=self.locus_tolerance,
            genes=contig_genes,
            max_flank_distance=self.max_flank_distance,
            overlap_gene_fraction=self.overlap_gene_fraction,
        )

        loci = builder.assemble(alignments, min_coverage=self.min_coverage, min_identity=self.min_identity)
        if self.mode == 'collapse':
            # A walk out of one locus's hub stops at any other locus's hub, so every locus must be built first
            loci = list(loci)
            assign_copy_numbers(loci, genome, graph)
        yield from loci