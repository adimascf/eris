"""
The flank search: a locus's genomic context, each gene call reported once. A gene inside the target is a passenger; a
gene crossing an outer end of the target is a flank on the side it sticks out of, as are the genes flanking each side,
along the target's own contig and out across the assembly graph.
"""
from collections.abc import Mapping
from enum import Enum
from typing import NamedTuple, Optional, TYPE_CHECKING

from eris.constants import Context, Strand
from eris.genes import ContigGenes, GeneCall, WalkGene
from eris.graph import AssemblyGraph, Edge, is_self_link
from eris.interval import Interval
from eris.relation import Relation, TargetAxis

if TYPE_CHECKING:
    from eris.locus_ends import Ends


# The (start, end) of target alignments on one contig, read along the walk that enters it
WalkSpans = tuple[tuple[int, int], ...]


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

    def axis(self, overlap_gene_fraction: Optional[float] = None) -> TargetAxis:
        """
        The span's contig laid along its target's direction, on which genes there are related to the target: each end
        runs on past the contig end by what the target does there (#66), and a junction is no end (#101).
        """
        return TargetAxis.on_contig(self.start, self.end, self.strand, upstream_runs_on=self.beyond_upstream,
                                    downstream_runs_on=self.beyond_downstream,
                                    upstream_junction=self.upstream_junction,
                                    downstream_junction=self.downstream_junction,
                                    overlap_gene_fraction=overlap_gene_fraction)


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


class RelatedGene(NamedTuple):
    """
    One gene of a locus's genomic context: a passenger or a flank.

    Attributes:
        gene: The gene.
        hops: Links crossed to reach the gene; 0 for a passenger and on the target's own contig.
        relation: How the gene stands to the target: INSIDE for a passenger; for a flank, UPSTREAM or DOWNSTREAM, or
            crossing the target's end on that side (#64), and on the target's own contig (hop 0), against both of the
            target's ends.
    """
    gene: GeneCall
    hops: int
    relation: Relation


class GenomicContext(NamedTuple):
    """
    A locus's passengers and flanks, each gene call reported once (#109).

    Attributes:
        passengers: The genes inside the target, piece by piece in path order, each piece's genes in start order.
        upstream: The flanks upstream: hop-0 genes nearest first, then genes across the graph in the order reached.
        downstream: The flanks downstream, in the same order.
    """
    passengers: list[RelatedGene]
    upstream: list[RelatedGene]
    downstream: list[RelatedGene]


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
    axis: TargetAxis  # the target's own contig, laid along the target's direction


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
    Searches the genomic context of one locus at a time.

    Its passengers are the genes inside the target, swept piece by piece. Each side is searched first along the
    target's own contig (hop 0), then breadth-first across the assembly graph out of the contig end on that side, and,
    for a repeat hub, along each of its branches on that side. A side reports at most `budget` genes from its own
    contig, and the graph walk takes whatever budget is left at each contig (see BudgetRule). Genes further than
    `max_distance` from the target are left out wherever they lie (#55), and a gene the graph walk reports for one side
    is not reported again for the other (#54).
    """
    __slots__ = ('graph', 'genes', 'budget', 'max_distance', 'rule', 'overlap_gene_fraction')

    def __init__(self, graph: AssemblyGraph, genes: Mapping[str, ContigGenes], budget: int,
                 max_distance: Optional[int], rule: BudgetRule, overlap_gene_fraction: Optional[float] = None):
        """
        Args:
            graph: The assembly graph.
            genes: Each contig's gene calls. A gene's start site disrupts a flank, at any hop, whose frame runs open
                from its start back to the target end (#126, #131).
            budget: Max flanks on each side.
            max_distance: Max flank distance in bp, on the target's own contig or across the graph; None for no limit.
            rule: How the budget is shared between links.
            overlap_gene_fraction: A gene crossing a target end with at least this fraction of its length inside the
                target is a piece of the target, skipped without using up the budget (#102); None to skip none.
        """
        self.graph = graph
        self.genes = genes
        self.budget = budget
        self.max_distance = max_distance
        self.rule = rule
        self.overlap_gene_fraction = overlap_gene_fraction

    def search(self, ends: 'Ends') -> GenomicContext:
        """
        The genomic context of one locus: the passengers inside each of its target's pieces, and the flanks upstream of
        its upstream end and downstream of its downstream end, plus along the branches of its repeat hub, if any.
        """
        passengers = self._passengers(ends.pieces)
        branches = ends.branches or HubBranches()
        claimed: set[GeneCall] = set()  # genes the graph walks report; shared by both sides, never by loci
        upstream = self._side_flanks(self._upstream(ends.upstream), branches.upstream, branches.blocked, claimed)
        # A hop-0 gene crossing both target ends is a flank on both sides, so it is reported upstream if it fits (#109)
        reported_upstream = frozenset(c.gene for c in upstream if c.hops == 0)
        downstream = self._side_flanks(self._downstream(ends.downstream), branches.downstream, branches.blocked,
                                       claimed, reported_upstream)
        return GenomicContext(passengers, upstream, downstream)

    def _passengers(self, pieces: tuple[TargetSpan, ...]) -> list[RelatedGene]:
        """
        The genes inside the target, piece by piece. A junction where a stitched target runs on into its next piece is
        no end, so a gene crossing it is inside (#101). Target bases that run on past the contig end count as inside for
        `overlap_gene_fraction` (#102), though a gene there still crosses the end (#66). A gene crossing an outer end
        of the target is a flank on the side it sticks out of, which `_own_contig` reports (#109).
        """
        passengers = []
        for span in pieces:
            genes = self.genes.get(span.contig)
            if not genes:
                continue
            axis = span.axis(self.overlap_gene_fraction)
            for gene in genes.overlapping(span.start, span.end):
                relation = axis.relate(gene.interval)
                if relation.context == Context.INSIDE:
                    passengers.append(RelatedGene(gene, 0, relation))
        return passengers

    def _upstream(self, span: TargetSpan) -> _Side:
        forward = _read_forward(span.strand)
        return _Side(span.contig, span.start if forward else span.end, -1 if forward else 1, Context.UPSTREAM,
                     Interval(span.start, span.end, span.strand), span.beyond_upstream,
                     span.axis(self.overlap_gene_fraction))

    def _downstream(self, span: TargetSpan) -> _Side:
        forward = _read_forward(span.strand)
        return _Side(span.contig, span.end if forward else span.start, 1 if forward else -1, Context.DOWNSTREAM,
                     Interval(span.start, span.end, span.strand), span.beyond_downstream,
                     span.axis(self.overlap_gene_fraction))

    def _side_flanks(self, side: _Side, branches: tuple[Branch, ...], blocked: frozenset[str],
                     claimed: set[GeneCall], reported_upstream: frozenset[GeneCall] = frozenset()
                     ) -> list[RelatedGene]:
        """
        One side's flanks, leaving out the hop-0 genes in `reported_upstream` (see `_own_contig`). The graph walk places
        every contig by where it starts along the walk, relative to where the target ends: past the side's boundary
        by `side.beyond`, or for a branch, past the hub's edge by its `carried`. Linked contigs share their link's
        overlap, so each overlap is counted once.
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

    def _own_contig(self, side: _Side, reported_upstream: frozenset[GeneCall] = frozenset()
                    ) -> list[RelatedGene]:
        """
        The flanks on the target's own contig, nearest first, up to the budget: genes crossing the target's end on this
        side, then genes past it. A gene crossing both ends sticks out of both sides, so it is reported once: downstream
        only if the upstream search, out of budget, left it out of `reported_upstream` (#109). On a circular contig, a
        gene round the circle past the target's other end is not reached: a target across the origin is laid on the
        circle from the half on this side, and the genes beyond its far end are inside it or flank its other side (#86).
        """
        genes = self.genes.get(side.contig)
        if not genes:
            return []
        circumference = self.graph.circumference(side.contig)
        found, taken = [], 0
        for gene in genes.reaching_past(side.boundary, side.direction):
            if taken >= self.budget:
                break
            if gene.start < side.target.end - circumference or gene.end > side.target.start + circumference:
                continue
            relation = side.axis.relate(gene.interval, start_site=gene.start_site)
            if relation.context == Context.INSIDE:
                continue  # a piece of the target, a passenger, skipped without using up the budget (#102)
            if relation.context == Context.OVERLAPPING and gene in reported_upstream:
                continue  # crossing both ends, already reported upstream, so it uses up no budget here
            taken += 1
            if self.max_distance is not None and relation.distance_bp > self.max_distance:
                continue
            found.append(RelatedGene(gene, 0, relation))
        return found

    def _across_link(self, side: _Side, contig: str, strand: Strand, start: int, hops: int, budget: int,
                     claimed: set[GeneCall], targets: WalkSpans = ()
                     ) -> tuple[list[RelatedGene], int]:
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
        length = self.graph.contig_lengths[contig]
        axis = TargetAxis.across_link(length, strand, int(start), downstream=side.context == Context.DOWNSTREAM,
                                      overlap_gene_fraction=self.overlap_gene_fraction)

        nearest: list[tuple[GeneCall, Relation]] = []  # the first genes outside the target, to budget
        for walked in genes.along(strand, length):
            if len(nearest) >= budget:
                break
            if targets and _inside_targets(walked, targets):
                continue
            # Read on the gene's own strand, so the same whichever strand the walk enters its contig on (#131)
            relation = axis.relate(walked.gene.interval, start_site=walked.gene.start_site)
            if relation.context != Context.INSIDE:
                nearest.append((walked.gene, relation))
        if self.max_distance is not None:
            nearest = [(g, r) for g, r in nearest if r.distance_bp <= self.max_distance]
        unclaimed = [(g, r) for g, r in nearest if g not in claimed]
        across_origin = contig == side.contig and contig in self.graph.circular

        found = []
        for gene, relation in unclaimed:
            claimed.add(gene)
            if across_origin and not _before_target(gene, side):
                continue
            found.append(RelatedGene(gene, hops, relation))
        return found, len(unclaimed)


# Functions ------------------------------------------------------------------------------------------------------------
def _read_forward(strand: Strand) -> bool:
    """Whether a target on `strand` is read along its contig; ValueError if it has no strand."""
    if strand == Strand.UNSTRANDED:
        raise ValueError("A target span needs a strand to tell its upstream from its downstream")
    return strand == Strand.FORWARD


def _before_target(gene: GeneCall, side: _Side) -> bool:
    """
    Whether `gene`, reached back on the target's own contig across a circular origin, lies wholly before the target
    in the walk's direction. Going any further round the circle would reach the target itself. On a circle with few
    genes, a gene can still flank the target on both sides.
    """
    if side.direction == 1:
        return bool(gene.end <= side.target.start)
    return bool(gene.start >= side.target.end)


def _inside_targets(gene: WalkGene, targets: WalkSpans) -> bool:
    """Whether a gene, read along the walk, lies at least half inside one of `targets`."""
    length = max(1, gene.end - gene.start)
    return any(min(gene.end, t_end) - max(gene.start, t_start) >= 0.5 * length for t_start, t_end in targets)
