"""
The flank search: the genes flanking one locus on each side, along the target's own contig and out across the
assembly graph.
"""
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from typing import NamedTuple, Optional, cast

import numpy as np

from eris.constants import Context, Strand
from eris.graph import AssemblyGraph, Edge, is_self_link
from eris.interval import Interval, IntervalBatch
from eris.relation import End, Relation, relate, same_strand


# The (start, end) of target alignments on one contig, read along the walk that enters it
WalkSpans = tuple[tuple[int, int], ...]
# A gene's frameshift positions on its contig, by its contig and its original index there
Frameshifts = Callable[[str, int], Sequence[int]]


# Classes --------------------------------------------------------------------------------------------------------------
class TargetSpan(NamedTuple):
    """
    Where an IS copy's target lies on one contig.

    Attributes:
        contig: The contig.
        start: Start on the contig.
        end: End on the contig.
        strand: The strand the target is read on, FORWARD or REVERSE; it sets which side is upstream.
        beyond_upstream: Target bases that run on past the contig end upstream of the target (#66).
        beyond_downstream: Target bases that run on past the contig end downstream of it.
        upstream_junction: Whether the span's upstream bound is a junction where a stitched target runs on from its
            previous piece (#101), not a target end: a gene crossing it does not cross the target there (#109).
        downstream_junction: Whether its downstream bound is a junction where the target runs on into its next piece.
    """
    contig: str
    start: int
    end: int
    strand: Strand
    beyond_upstream: int = 0
    beyond_downstream: int = 0
    upstream_junction: bool = False
    downstream_junction: bool = False


class Branch(NamedTuple):
    """
    One link leaving a repeat hub, walked with the full flank budget (#56).

    Attributes:
        link: The link, from one of the hub's contigs on that side (#62).
        carried: Target bases the copy along this branch carries onto `link.v` past the link's overlap (#65).
        targets: The target alignments on `link.v`, read along the walk, when they cover it end to end and the link
            leaves the middle of the hub (#62). A gene lying at least half inside one of them is a piece of an IS, not a
            flank, and is skipped there without using up the budget. Empty otherwise.
    """
    link: Edge
    carried: int = 0
    targets: WalkSpans = ()


class HubBranches(NamedTuple):
    """
    The other links leaving a collapse-mode stitched locus's repeat hub, besides those the search from the locus's own
    ends already follows.

    Attributes:
        upstream: The branches on the upstream side.
        downstream: The branches on the downstream side.
        blocked: Contigs never entered, on either side, so that no branch loops back into the hub and reports its genes
            as flanks.
    """
    upstream: tuple[Branch, ...] = ()
    downstream: tuple[Branch, ...] = ()
    blocked: frozenset[str] = frozenset()


class FlankCandidate(NamedTuple):
    """
    One gene flanking a locus.

    Attributes:
        contig: The gene's contig.
        gene_index: The gene's original index on its contig.
        hops: Links crossed to reach the gene; 0 on the target's own contig.
        relation: How the gene stands to the target: UPSTREAM or DOWNSTREAM, or crossing the target's end on that side
            (#64); on the target's own contig (hop 0), against both of the target's ends.
    """
    contig: str
    gene_index: int
    hops: int
    relation: Relation


class Flanks(NamedTuple):
    """A locus's flanks on each side: hop-0 genes nearest first, then genes across the graph in the order reached."""
    upstream: list[FlankCandidate]
    downstream: list[FlankCandidate]


class BudgetRule(Enum):
    """
    How the flank budget is shared between the links a search follows. PER_BRANCH (collapse mode): every link starts
    with the budget of the contig it leaves, so every copy collapsed into a repeat gets flanks. SHARED (variant mode):
    links leaving one contig draw that contig's budget down in turn, as each copy is already its own locus and a budget
    per branch would only fan its flanks out.
    """
    PER_BRANCH = 'per_branch'
    SHARED = 'shared'


class _Side(NamedTuple):
    """One side's search, worked out from its target span."""
    contig: str
    boundary: int  # the target's end on this side, in contig coordinates
    direction: int  # 1 to walk the contig forwards, -1 backwards
    context: Context
    target: Interval
    beyond: int
    ends: tuple[Optional[End], Optional[End]]  # the target's ends on its own contig (see `_hop_0_ends`)


class _Step(NamedTuple):
    """One contig queued in a side's graph walk."""
    contig: str
    exit_strand: Strand  # the strand it is read on, so it is left by its end, or on '-', its start
    budget: int  # flanks still to find past it
    hops: int  # links crossed on reaching its next contig
    start: int  # where it starts along the walk, relative to where the target ends
    links: Optional[tuple[Edge, ...]] = None  # the links to follow, or None for every link leaving it
    targets: WalkSpans = ()  # a branch's targets on the contig its link enters (see Branch)


class FlankSearch:
    """
    Searches the flanks of one locus at a time.

    Each side is searched first along the target's own contig (hop 0), then breadth-first across the assembly graph out
    of the contig end on that side, and, for a repeat hub, along each of its branches on that side. A side reports at
    most `budget` genes from its own contig, and the graph walk takes whatever budget is left at each contig (see
    BudgetRule). Genes further than `max_distance` from the target are left out wherever they lie (#55), and a gene the
    graph walk reports for one side is not reported again for the other (#54).
    """
    __slots__ = ('graph', 'genes', 'budget', 'max_distance', 'rule', 'overlap_gene_fraction', 'frameshifts')

    def __init__(self, graph: AssemblyGraph, genes: Mapping[str, IntervalBatch], budget: int,
                 max_distance: Optional[int], rule: BudgetRule, overlap_gene_fraction: Optional[float] = None,
                 frameshifts: Optional[Frameshifts] = None):
        """
        Args:
            graph: The assembly graph.
            genes: Each contig's genes, sorted by start.
            budget: Max flanks on each side.
            max_distance: Max flank distance in bp, on the target's own contig or across the graph; None for no limit.
            rule: How the budget is shared between links.
            overlap_gene_fraction: A gene crossing a target end with at least this fraction of its length inside the
                target is a piece of the target, skipped without using up the budget (#102); None to skip none.
            frameshifts: Looks up a gene's frameshift positions on its contig, which truncate a gene on the target's
                own contig near a target end; None for a genome without any.
        """
        self.graph = graph
        self.genes = genes
        self.budget = budget
        self.max_distance = max_distance
        self.rule = rule
        self.overlap_gene_fraction = overlap_gene_fraction
        self.frameshifts = frameshifts

    def search(self, first: TargetSpan, last: Optional[TargetSpan] = None, *,
               branches: Optional[HubBranches] = None) -> Flanks:
        """
        The flanks of one locus: upstream of `first` and downstream of `last` (by default `first`), plus along the
        branches of its repeat hub, if any.
        """
        branches = branches or HubBranches()
        claimed: set[tuple[str, int]] = set()  # genes the graph walks report; shared by both sides, never by loci
        upstream = self._side_flanks(self._upstream(first), branches.upstream, branches.blocked, claimed)
        # A hop-0 gene crossing both target ends is a flank on both sides, so it is reported upstream if it fits (#109)
        reported_upstream = frozenset((c.contig, c.gene_index) for c in upstream if c.hops == 0)
        downstream = self._side_flanks(self._downstream(last or first), branches.downstream, branches.blocked,
                                       claimed, reported_upstream)
        return Flanks(upstream, downstream)

    @staticmethod
    def _upstream(span: TargetSpan) -> _Side:
        forward = _read_forward(span.strand)
        return _Side(span.contig, span.start if forward else span.end, -1 if forward else 1, Context.UPSTREAM,
                     Interval(span.start, span.end, span.strand), span.beyond_upstream, _hop_0_ends(span))

    @staticmethod
    def _downstream(span: TargetSpan) -> _Side:
        forward = _read_forward(span.strand)
        return _Side(span.contig, span.end if forward else span.start, 1 if forward else -1, Context.DOWNSTREAM,
                     Interval(span.start, span.end, span.strand), span.beyond_downstream, _hop_0_ends(span))

    def _side_flanks(self, side: _Side, branches: tuple[Branch, ...], blocked: frozenset[str],
                     claimed: set[tuple[str, int]], reported_upstream: frozenset[tuple[str, int]] = frozenset()
                     ) -> list[FlankCandidate]:
        """
        One side's flanks, leaving out the hop-0 genes in `reported_upstream` (see `_own_contig`). The graph walk places every contig by where it starts along the walk, relative to where the
        target ends: past the side's boundary by `side.beyond`, or for a branch, past the hub's edge by its `carried`.
        Linked contigs share their link's overlap, so each overlap is counted once.
        """
        limit = self.max_distance
        found = self._own_contig(side, reported_upstream)
        left = self.budget - len(found)

        length = self.graph.contig_lengths[side.contig]
        walk_boundary = side.boundary if side.direction == 1 else length - side.boundary
        exit_strand = Strand.FORWARD if side.direction == 1 else Strand.REVERSE
        queue = [_Step(side.contig, exit_strand, left, 1, -(walk_boundary + side.beyond))]
        queue += [_Step(b.link.u, b.link.u_strand, self.budget, 1, -self.graph.contig_lengths[b.link.u] - b.carried,
                        (b.link,), b.targets) for b in branches]
        visited = {(step.contig, step.exit_strand) for step in queue}
        wrapped = False  # whether this side's walk has gone round a circular contig's origin, from any start

        while queue:
            step = queue.pop(0)
            if step.budget <= 0:
                continue
            left = step.budget
            links = self.graph.links_from(step.contig, step.exit_strand) if step.links is None else step.links
            for link in links:
                if link.u_strand != step.exit_strand or link.v in blocked:
                    continue
                if self.rule is BudgetRule.PER_BRANCH:
                    left = step.budget
                entered = link.v
                entered_start = step.start + self.graph.contig_lengths[step.contig] - link.overlap
                if limit is not None and entered_start > limit:
                    continue  # checked before the visited mark, so it may still be entered by a shorter way
                # The self-link of a circular contig leads back to its start across the origin: go round it once
                if entered in self.graph.circular and is_self_link(link) and not wrapped:
                    wrapped = True
                elif (entered, link.v_strand) in visited:
                    continue
                visited.add((entered, link.v_strand))

                reported, charged = self._across_link(side, entered, link.v_strand, entered_start, step.hops, left,
                                                      claimed, step.targets)
                found += reported
                left -= charged
                if left > 0:
                    queue.append(_Step(entered, link.v_strand, left, step.hops + 1, entered_start))
        return found

    def _own_contig(self, side: _Side, reported_upstream: frozenset[tuple[str, int]] = frozenset()
                    ) -> list[FlankCandidate]:
        """
        The flanks on the target's own contig, nearest first, up to the budget: genes crossing the target's end on this
        side, then genes past it. A gene crossing both ends sticks out of both sides, so it is reported once: downstream
        only if the upstream search, out of budget, left it out of `reported_upstream` (#109).
        """
        genes = self.genes.get(side.contig)
        if not genes:
            return []
        original_indices = cast(np.ndarray, genes.original_indices)
        target = side.target
        forward = target.strand == Strand.FORWARD
        upstream, downstream = side.ends
        found, taken = [], 0
        for i in _nearest_first(genes, side):
            if taken >= self.budget:
                break
            index, strand = int(original_indices[i]), Strand(genes.strands[i])
            start, end = int(genes.starts[i]), int(genes.ends[i])
            gene = (start, end) if forward else (-end, -start)
            relation = relate(*gene, same_strand(strand, target.strand), upstream=upstream, downstream=downstream,
                              hops=0, overlap_gene_fraction=self.overlap_gene_fraction)
            if relation.context == Context.INSIDE:
                continue  # a piece of the target, a passenger, skipped without using up the budget (#102)
            if relation.context == Context.OVERLAPPING and (side.contig, index) in reported_upstream:
                continue  # crossing both ends, already reported upstream, so it uses up no budget here
            taken += 1
            if self.max_distance is not None and relation.distance_bp > self.max_distance:
                continue
            # Frameshifts only add TRUNCATED, so only reported genes are looked up: the lookup reads the whole contig
            if shifts := (self.frameshifts(side.contig, index) if self.frameshifts else ()):
                relation = relate(*gene, same_strand(strand, target.strand), upstream=upstream,
                                  downstream=downstream, hops=0, frameshifts=[p if forward else -p for p in shifts],
                                  overlap_gene_fraction=self.overlap_gene_fraction)
            found.append(FlankCandidate(side.contig, index, 0, relation))
        return found

    def _across_link(self, side: _Side, contig: str, strand: Strand, start: int, hops: int, budget: int,
                     claimed: set[tuple[str, int]], targets: WalkSpans = ()
                     ) -> tuple[list[FlankCandidate], int]:
        """
        The flanks on a contig the graph walk enters on `strand`, starting at `start` relative to the target's end:
        up to `budget` genes from the end it is entered by, within the max flank distance, that no walk of this locus
        has reported. Only the target's end on this side is in reach, so a gene runs back over it (#64) or lies past
        it. A gene the relation puts inside the target, as one ending before that end (#100) or with at least
        `overlap_gene_fraction` of its length inside (#102), or one at least half inside one of `targets`, read along
        the walk (#62), is a piece of a target: it is skipped without using up the budget or being claimed. Returns
        them and the budget they use up, which counts genes reached back across a circular origin that are then
        dropped.
        """
        genes = self.genes.get(contig)
        if genes is None:
            return [], 0
        n = len(genes)
        forward = strand == Strand.FORWARD
        length = self.graph.contig_lengths[contig]
        # Where each gene starts and ends once the contig is read along the walk
        in_walk_order = np.arange(n) if forward else np.arange(n)[::-1]
        walk_starts = genes.starts[in_walk_order] if forward else length - genes.ends[in_walk_order]
        walk_ends = genes.ends[in_walk_order] if forward else length - genes.starts[in_walk_order]
        in_targets = _inside_targets(walk_starts, walk_ends, targets) if targets else np.zeros(n, dtype=bool)
        # The walk runs downstream in the target's direction, or upstream against it
        downstream = side.context == Context.DOWNSTREAM

        nearest: list[tuple[int, Relation]] = []  # (gene, relation) of the first genes outside the target, to budget
        for k in range(n):
            if len(nearest) >= budget:
                break
            if in_targets[k]:
                continue
            i = int(in_walk_order[k])
            # Relative to the target's end, along the walk
            gene_start, gene_end = int(walk_starts[k]) + int(start), int(walk_ends[k]) + int(start)
            gene_strand = Strand(genes.strands[i] if forward else -genes.strands[i])
            same = same_strand(gene_strand, side.target.strand)
            if downstream:
                relation = relate(gene_start, gene_end, same, upstream=None, downstream=End(0), hops=hops,
                                  overlap_gene_fraction=self.overlap_gene_fraction)
            else:
                relation = relate(-gene_end, -gene_start, same, upstream=End(0), downstream=None, hops=hops,
                                  overlap_gene_fraction=self.overlap_gene_fraction)
            if relation.context != Context.INSIDE:
                nearest.append((i, relation))
        if self.max_distance is not None:
            nearest = [(i, r) for i, r in nearest if r.distance_bp <= self.max_distance]
        original_indices = cast(np.ndarray, genes.original_indices)
        unclaimed = [(i, r) for i, r in nearest if (contig, int(original_indices[i])) not in claimed]
        across_origin = contig == side.contig and contig in self.graph.circular

        found = []
        for i, relation in unclaimed:
            index = int(original_indices[i])
            claimed.add((contig, index))
            if across_origin and not _before_target(genes, i, side):
                continue
            found.append(FlankCandidate(contig, index, hops, relation))
        return found, len(unclaimed)


# Functions ------------------------------------------------------------------------------------------------------------
def _read_forward(strand: Strand) -> bool:
    """Whether a target on `strand` is read along its contig; ValueError if it has no strand."""
    if strand == Strand.UNSTRANDED:
        raise ValueError("A target span needs a strand to tell its upstream from its downstream")
    return strand == Strand.FORWARD


def _hop_0_ends(span: TargetSpan) -> tuple[Optional[End], Optional[End]]:
    """
    The upstream then downstream end of a span's target, as `relate` takes them on the target's own contig, read in
    the target's direction. Each is where the span stops, and runs on past the contig end by what the span's target
    does there (#66), as for a passenger, so a crossing gene's bases inside the target are counted the same either way
    (#109). A bound that is a junction is no target end, so it is None.
    """
    forward = _read_forward(span.strand)
    upstream, downstream = (span.start, span.end) if forward else (-span.end, -span.start)
    return (None if span.upstream_junction else End(int(upstream), span.beyond_upstream),
            None if span.downstream_junction else End(int(downstream), span.beyond_downstream))


def _nearest_first(genes: IntervalBatch, side: _Side) -> np.ndarray:
    """
    The genes on the target's own contig that reach past its end on this side, crossing it or wholly past it, nearest
    first by their gap to it, a crossing gene's being 0. Genes are sorted by start, so walking backwards their ends are
    unsorted wherever one gene nests another, and a search on them can miss or misplace a gene (#109): every gene is
    checked instead. Genes the same gap away come in the order they lie along the walk.
    """
    starts, ends = genes.starts, genes.ends
    if side.direction == -1:
        reaching = np.flatnonzero(starts < side.boundary)[::-1]
        gaps = np.maximum(0, side.boundary - ends[reaching])
    else:
        reaching = np.flatnonzero(ends > side.boundary)
        gaps = np.maximum(0, starts[reaching] - side.boundary)
    return reaching[np.argsort(gaps, kind='stable')]


def _before_target(genes: IntervalBatch, i: int, side: _Side) -> bool:
    """
    Whether gene `i`, reached back on the target's own contig across a circular origin, lies wholly before the target
    in the walk's direction. Going any further round the circle would reach the target itself. On a circle with few
    genes, a gene can still flank the target on both sides.
    """
    if side.direction == 1:
        return bool(genes.ends[i] <= side.target.start)
    return bool(genes.starts[i] >= side.target.end)


def _inside_targets(starts: np.ndarray, ends: np.ndarray, targets: WalkSpans) -> np.ndarray:
    """Whether each gene from `starts` to `ends` lies at least half inside one of `targets`."""
    lengths = np.maximum(1, ends - starts)
    inside = np.zeros(len(starts), dtype=bool)
    for t_start, t_end in targets:
        inside |= np.minimum(ends, t_end) - np.maximum(starts, t_start) >= 0.5 * lengths
    return inside
