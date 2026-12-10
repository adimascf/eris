from dataclasses import dataclass, field
from typing import Iterable, Optional, Any
from threading import local as thread_local
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import numpy as np

from Bio.Seq import Seq
from Bio.SeqFeature import SimpleLocation, SeqFeature, CompoundLocation

from mappy import ThreadBuffer

from pyfgs import GeneFinder, Model, Gene, Mutation

from eris.io import TargetDatabase, GenomeAssembly, gene_id
from eris.graph import AssemblyGraph, TopologyEngine
from eris.flanks import FlankSearch, FlankCandidate, TargetSpan, BudgetRule
from eris.hub import Hubs
from eris.alignment import AlignmentBatch, AlignmentRecord, pooled_identity
from eris.interval import IntervalBatch, Context, Strand, Interval, inside_enough
from eris.constants import CROSSING, FeatureType, Orientation, Effect, DEFAULT_MAX_FLANK_DISTANCE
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
        effect: Combined Effect flags (e.g. TRUNCATED).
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

        A local locus is its slice of the contig. A stitched locus follows its contig path: each contig on the strand
        it is read on, the edge overlap with the contig before it counted once, cut to the ends of the target on the
        first and last contigs. `graph` is `genome`'s assembly graph, for the edge overlaps.
        """
        if len(segments := self.targets[0].segments) == 1:
            return str(genome[self.contig][self.start:self.end])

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


# Classes --------------------------------------------------------------------------------------------------------------
class LocusBuilder:
    """
    Orchestrates the assembly of loci from raw alignments and genomic context.

    It uses the TopologyEngine to resolve graph-spanning alignments and then
    identifies flanking and passenger genes for each identified locus.
    """
    __slots__ = ('topology_engine', 'genome', 'target_feature_type', 'locus_tolerance', 'features', 'genes',
                 'gene_intervals', 'alignments', 'flank_search', 'hubs', 'overlap_gene_fraction')

    def __init__(self, topology_engine: 'TopologyEngine', genome: 'GenomeAssembly',
                 target_feature_type: FeatureType = FeatureType.CDS,
                 flank_budget: int = 3, locus_tolerance: int = 0,
                 features: dict[str, list[GenomicFeature]] = None,
                 genes: dict[str, list[Gene]] = None,
                 max_flank_distance: Optional[int] = DEFAULT_MAX_FLANK_DISTANCE,
                 gene_intervals: Optional[dict[str, IntervalBatch]] = None,
                 overlap_gene_fraction: Optional[float] = None):
        """
        Initialize the LocusBuilder.

        Args:
            topology_engine: The stitcher, and through it the assembly graph.
            genome: The full assembly and metadata.
            target_feature_type: Classification for primary alignment targets.
            flank_budget: The maximum number of flank genes reported on each side of a locus.
            locus_tolerance: Alignments up to this many bp apart share a locus; at 0, only those on one IS copy do.
            features: Dictionary of GenomicFeatures per contig.
            genes: Dictionary of PyFGS Gene objects per contig.
            max_flank_distance: Max distance (bp) from the target to a flank, on its own contig or across the
                graph; None for no limit.
            gene_intervals: Each contig's genes as intervals sorted by start, indexing `features` and `genes` by
                their original indices.
            overlap_gene_fraction: A gene crossing a target end with at least this fraction of its length inside the
                target is the target's own gene: a passenger is INSIDE it, not disrupted, and a flank is skipped as a
                piece of the target without using up the flank budget (#102). None to leave every crossing gene
                crossing.
        """
        self.topology_engine = topology_engine
        self.overlap_gene_fraction = overlap_gene_fraction
        self.genome = genome
        self.target_feature_type = target_feature_type
        self.locus_tolerance = locus_tolerance
        self.features = features or {}
        self.genes = genes or {}
        self.gene_intervals = gene_intervals or {}
        self.hubs = Hubs(topology_engine.graph)
        rule = BudgetRule.PER_BRANCH if self._collapse else BudgetRule.SHARED
        self.flank_search = FlankSearch(topology_engine.graph, self.gene_intervals, flank_budget, max_flank_distance,
                                        rule, overlap_gene_fraction)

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
        kept or dropped on its pooled target identity.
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
            cov_mask = ((batch.q_ends - batch.q_starts) / batch.q_lengths) >= min_coverage
            id_mask = batch.identities >= min_identity
            intact_batch = batch.filter(cov_mask & id_mask)

            if len(intact_batch) > 0:
                contig_gene_intervals = self.gene_intervals.get(contig_id, IntervalBatch.empty())
                for locus in self._build_local(contig_id, intact_batch, contig_gene_intervals, locus_ends):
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

    def _add_flanks(self, locus: 'Locus', ends: Ends) -> None:
        """Searches for the flanks of a locus from its ends and adds them to it."""
        flanks = self.flank_search.search(ends.upstream, ends.downstream, branches=ends.branches)
        locus.upstream_flanks.extend(self._flank(c, ends.upstream) for c in flanks.upstream)
        locus.downstream_flanks.extend(self._flank(c, ends.downstream) for c in flanks.downstream)

    def _passenger(self, contig: str, idx: int, intervals: 'IntervalBatch', target_strand: Strand,
                   target_bounds: tuple[int, int], open_ends: tuple[bool, bool] = (False, False),
                   beyond: tuple[int, int] = (0, 0)) -> FeatureRelation:
        """
        The relation of gene `idx` of `intervals`, inside the target's span, to the target. `open_ends` marks the
        bounds, low then high, that are not target ends but junctions where a stitched target runs on into its next
        piece: a gene crossing one does not cross the target there (#101). `beyond` is the target bases, low then
        high, that run on past the contig end beyond each bound (#66): a gene's bases between the bound and the
        contig end are inside the target for --overlap-gene-fraction (#102), though the gene still crosses the bound.
        """
        gene_strand = Strand(intervals.strands[idx])
        gene_start, gene_end = int(intervals.starts[idx]), int(intervals.ends[idx])
        low, high = target_bounds
        target = Interval(min(low, gene_start) if open_ends[0] else low,
                          max(high, gene_end) if open_ends[1] else high, target_strand)
        spatial = target.relate(Interval(gene_start, gene_end, gene_strand))
        target_ends = tuple(bound for bound, is_open in zip(target_bounds, open_ends) if not is_open)
        # The gene's bases inside the target, which runs on past a junction or a contig end (#102)
        inside_bp = min(target.end + beyond[1], gene_end) - max(target.start - beyond[0], gene_start)
        return self._resolve_relation(contig, int(intervals.original_indices[idx]), gene_strand, spatial, 0, 0,
                                      target_strand, target_ends, inside_bp)

    def _flank(self, candidate: FlankCandidate, span: TargetSpan) -> FeatureRelation:
        """The relation of a flank the flank search found on one side of `span` to its target."""
        return self._resolve_relation(candidate.contig, candidate.gene_index, candidate.strand, candidate.context,
                                      candidate.gap, candidate.hops, span.strand, (span.start, span.end),
                                      candidate.inside_bp)

    def _resolve_relation(self, contig: str, orig_idx: int, gene_strand: Strand, spatial: Context, dist: int,
                          topo: int, target_strand: Strand, target_ends: tuple[int, ...],
                          inside_bp: int = 0) -> FeatureRelation:
        """
        Creates a FeatureRelation for a gene, by its original index on its contig, and a target, whose ends on the
        gene's contig are `target_ends`. `inside_bp` is the gene's bases inside the target: a crossing passenger with
        at least `overlap_gene_fraction` of its length inside is the target's own gene, so it is INSIDE, not disrupted
        (#102). The flank search has already skipped such flanks.
        """
        feature = self.features[contig][orig_idx]  # type: GenomicFeature
        raw_pyfgs_gene = self.genes[contig][orig_idx]  # type: Gene

        effect = Effect.NONE

        if spatial in CROSSING:
            length = feature.bounding_end - feature.bounding_start
            if self.overlap_gene_fraction is not None and inside_enough(inside_bp, length,
                                                                        self.overlap_gene_fraction):
                spatial = Context.INSIDE
            else:
                effect = Effect.DISRUPTED

        # If the gene was biologically broken by the insertion. `target_ends` are on the target's own contig, so a
        # gene reached across a link (topo > 0) cannot be checked against them (#64).
        if topo == 0 and target_ends and (raw_pyfgs_gene.insertions or raw_pyfgs_gene.deletions):
            # Dynamically fetch the sequence from the genome for the mutation checker
            for mut in raw_pyfgs_gene.mutations(bytes(self.genome[contig])):  # type: Mutation
                if any(abs(mut.pos - end) <= 5 for end in target_ends):
                    effect = Effect.TRUNCATED if effect == Effect.NONE else effect | Effect.TRUNCATED
                    break

        if target_strand == Strand.UNSTRANDED or gene_strand == Strand.UNSTRANDED:
            orientation = Orientation.NONE
        elif target_strand == gene_strand:
            orientation = Orientation.SAME
        else:
            orientation = Orientation.OPPOSITE

        return FeatureRelation(
            feature=feature, spatial=spatial, distance_bp=dist,
            topological_dist=topo, orientation=orientation, effect=effect
        )

    def _build_local(self, contig: str, alignment_batch: 'AlignmentBatch', gene_intervals: 'IntervalBatch',
                     locus_ends: LocusEnds) -> list['Locus']:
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

            for idx in gene_intervals.query(span.start, span.end):
                locus.passengers.append(self._passenger(contig, idx, gene_intervals, span.strand,
                                                        (span.start, span.end), beyond=_beyond_low_high(span)))

            self._add_flanks(locus, ends)

            loci.append(locus)

        return loci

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

        # 2. FLANKS: upstream from the first fragment, downstream from the last
        ends = locus_ends.stitched(fragments)
        self._add_flanks(locus, ends)

        # 3. INSIDE PASSENGERS (Sweep across ALL fragments, including unaligned synthetic bubbles). Only the start of
        # the first fragment and the end of the last, along the path, are target ends; the others are junctions (#101)
        for i, frag in enumerate(fragments):
            f_ints = self.gene_intervals.get(frag.t_name)
            if f_ints:
                runs_on_from, runs_on_to = i > 0, i < len(fragments) - 1
                open_ends = (runs_on_from, runs_on_to) if frag.strand >= 0 else (runs_on_to, runs_on_from)
                # Only the outer ends can run on past a contig end: `ends.upstream` from the first fragment's start,
                # `ends.downstream` from the last fragment's end
                up = _beyond_low_high(ends.upstream) if not runs_on_from else (0, 0)
                down = _beyond_low_high(ends.downstream) if not runs_on_to else (0, 0)
                beyond = (up[0] + down[0], up[1] + down[1])
                for idx in f_ints.query(frag.t_start, frag.t_end):
                    locus.passengers.append(self._passenger(frag.t_name, idx, f_ints, Strand(frag.strand),
                                                            (frag.t_start, frag.t_end), open_ends, beyond))

        return locus


def _beyond_low_high(span: TargetSpan) -> tuple[int, int]:
    """The target bases a span runs on past the contig end beyond its low then its high bound (#66)."""
    if span.strand == Strand.REVERSE:
        return span.beyond_downstream, span.beyond_upstream
    return span.beyond_upstream, span.beyond_downstream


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
        str, Optional[IntervalBatch], Optional[AlignmentBatch], list[GenomicFeature], list[Gene]]:
        """Worker function for processing a single contig (Mapping + Gene Calling)."""

        if not hasattr(self._THREAD_LOCAL, "buf"):
            self._THREAD_LOCAL.buf = ThreadBuffer()

        gene_batch, aln_batch, features, genes = None, None, [], []
        contig_id, contig_seq = contig

        if alns := list(self.target_db.aligner.map(str(contig_seq), buf=self._THREAD_LOCAL.buf)):
            aln_batch = AlignmentBatch.from_mappy(contig_id, len(contig_seq), alns).swap_sides().cull_overlaps()

        if genes := self._gene_finder.find_genes(bytes(contig_seq)):
            num_genes = len(genes)
            starts = np.empty(num_genes, dtype=np.int32)
            ends = np.empty(num_genes, dtype=np.int32)
            strands = np.empty(num_genes, dtype=np.int8)

            for i, g in enumerate(genes):
                starts[i] = g.start
                ends[i] = g.end
                strands[i] = g.strand
                features.append(GenomicFeature(
                    id=gene_id(contig_id, g),
                    type=FeatureType.CDS,
                    segments=[LocationSegment(contig_id, g.start, g.end, Strand(g.strand))]
                ))

            gene_batch = IntervalBatch(starts=starts, ends=ends, strands=strands,
                                       original_indices=np.arange(num_genes, dtype=np.int32)).sort()

        return contig_id, gene_batch, aln_batch, features, genes

    def __call__(self, genome: 'GenomeAssembly', out: Optional[Any] = None) -> Iterable['Locus']:
        """Runs the full pipeline on a genome assembly."""
        alignments, gene_intervals, gene_features, gene_cds = {}, {}, {}, {}

        for contig_id, g_batch, a_batch, features, genes in self._executor.map(self._process_contig, genome):
            if g_batch:
                gene_intervals[contig_id] = g_batch
                gene_features[contig_id] = features
                gene_cds[contig_id] = genes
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
            features=gene_features,
            genes=gene_cds,
            max_flank_distance=self.max_flank_distance,
            gene_intervals=gene_intervals,
            overlap_gene_fraction=self.overlap_gene_fraction,
        )

        loci = builder.assemble(alignments, min_coverage=self.min_coverage, min_identity=self.min_identity)
        if self.mode == 'collapse':
            # A walk out of one locus's hub stops at any other locus's hub, so every locus must be built first
            loci = list(loci)
            assign_copy_numbers(loci, genome, graph)
        yield from loci