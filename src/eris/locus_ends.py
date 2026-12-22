"""
Locus ends: where each side of a locus's target ends, and the branches a repeat hub's copies leave by. The flank search
starts from them (see `eris.flanks.TargetSpan` and `eris.flanks.HubBranches`).
"""
from collections.abc import Iterable, Mapping
from typing import NamedTuple, Optional

from eris.alignment import AlignmentBatch, AlignmentRecord
from eris.constants import Context, Strand
from eris.flanks import Branch, HubBranches, TargetSpan, WalkSpans
from eris.graph import OVERLAP_SLACK, STRICT_SLACK, AssemblyGraph, Edge
from eris.hub import Hubs


# Classes --------------------------------------------------------------------------------------------------------------
class Ends(NamedTuple):
    """
    A locus's ends, as the flank search takes them.

    Attributes:
        upstream: The target span the upstream flanks are searched from; its `beyond_upstream` is set.
        downstream: The target span the downstream flanks are searched from; its `beyond_downstream` is set. For a local
            locus it is `upstream`.
        pieces: Every span of the target, in path order, its passengers are swept from: `upstream`, then the middle
            pieces of a stitched target, each with both bounds a junction (#101), then `downstream`. For a local locus,
            its one span.
        branches: The branches of a collapse-mode stitched locus's repeat hub; None if it has none.
    """
    upstream: TargetSpan
    downstream: TargetSpan
    pieces: tuple[TargetSpan, ...]
    branches: Optional[HubBranches] = None


class _SideLinks(NamedTuple):
    """The links a hub's branches leave by on one side: out of its outermost contig there, and out of its middle."""
    outer: list[Edge]
    middle: list[Edge]


_NO_LINKS = (_SideLinks([], []), _SideLinks([], []))


class LocusEnds:
    """
    Works out the ends of the loci of one run.

    Args:
        graph: The assembly graph.
        hubs: The repeat hubs of `graph`.
        alignments: Each contig's real alignments, before stitching: synthetic stitch records overshoot by one overlap.
        hub_branches: Whether a stitched locus's repeat hub has branches, as in collapse mode, where one locus stands
            for every copy collapsed into its hub. In variant mode each path through a hub is its own locus.
    """
    def __init__(self, graph: AssemblyGraph, hubs: Hubs, alignments: Mapping[str, AlignmentBatch],
                 hub_branches: bool):
        self._graph = graph
        self._hubs = hubs
        self._alignments = alignments
        self._hub_branches = hub_branches

    def local(self, records: list[AlignmentRecord]) -> Ends:
        """
        The ends of a local locus: the span of its IS copy's alignments on one contig, read on its first target's
        strand. Both sides run on past the contig end by what the alignment nearest it leaves unaligned (see
        `_beyond_contig_end`).
        """
        strand = Strand(records[0].strand)
        start, end = int(min(r.t_start for r in records)), int(max(r.t_end for r in records))
        span = TargetSpan(records[0].t_name, start, end, strand,
                          _beyond_contig_end(records, strand, Context.UPSTREAM, self._graph),
                          _beyond_contig_end(records, strand, Context.DOWNSTREAM, self._graph))
        return Ends(span, span, (span,))

    def across_origin(self, contig: str, start: int, end: int, strand: Strand) -> Ends:
        """
        The ends of a local locus whose target runs across the origin of the circular `contig` (docs/adr/0001, #86),
        from `start` on the half before the origin to `end` past the circumference, read on `strand`. Each side is
        measured with the whole target laid on the circle from the half on that side: as given for the half before
        the origin, one circumference back for the half after it. Its passengers are swept from the two halves, which
        run on into each other at the origin.
        """
        circumference = self._graph.circumference(contig)
        before = TargetSpan(contig, start, end, strand)
        after = TargetSpan(contig, start - circumference, end - circumference, strand)
        forward = strand == Strand.FORWARD  # read forwards, the target leaves the circle's end into its start
        before_half = TargetSpan(contig, start, circumference, strand, upstream_junction=not forward,
                                 downstream_junction=forward)
        after_half = TargetSpan(contig, 0, end - circumference, strand, upstream_junction=forward,
                                downstream_junction=not forward)
        if forward:
            return Ends(before, after, (before_half, after_half))
        return Ends(after, before, (after_half, before_half))

    def stitched(self, fragments: list[AlignmentRecord]) -> Ends:
        """
        The ends of a stitched locus: upstream from its first fragment, downstream from its last, each read on its own
        strand, the pieces between them, plus its repeat hub's branches. Only the start of the first fragment and the
        end of the last, along the path, are target ends; the others are junctions where the target runs on (#101).
        """
        first, last = fragments[0], fragments[-1]
        has_junctions = len(fragments) > 1  # the first runs on into the next piece downstream, the last on from one upstream
        upstream = TargetSpan(first.t_name, first.t_start, first.t_end, Strand(first.strand),
                              beyond_upstream=_beyond_contig_end([first], Strand(first.strand), Context.UPSTREAM,
                                                                 self._graph),
                              downstream_junction=has_junctions)
        downstream = TargetSpan(last.t_name, last.t_start, last.t_end, Strand(last.strand),
                                beyond_downstream=_beyond_contig_end([last], Strand(last.strand), Context.DOWNSTREAM,
                                                                     self._graph),
                                upstream_junction=has_junctions)
        middle = tuple(TargetSpan(f.t_name, f.t_start, f.t_end, Strand(f.strand), upstream_junction=True,
                                  downstream_junction=True) for f in fragments[1:-1])
        return Ends(upstream, downstream, (upstream, *middle, downstream), self._branches(fragments))

    def _branches(self, fragments: list[AlignmentRecord]) -> Optional[HubBranches]:
        """
        The branches of a stitched path's repeat hub (see `_branch_links`), each with the target its copy carries onto
        the branch (see `_carried_past_link`), and a middle branch with the targets covering its first contig (see
        `_covering_targets`); None if it has none. Once a hub's branches are walked, none may loop back into the
        stitched path: its genes are passengers.
        """
        upstream, downstream = self._branch_links(fragments)
        if not any(upstream + downstream):
            return None
        lengths = self._graph.contig_lengths

        def side_branches(links: _SideLinks) -> tuple[Branch, ...]:
            outer = [Branch(e, _carried_past_link(e, self._alignments, lengths)) for e in links.outer]
            middle = [Branch(e, _carried_past_link(e, self._alignments, lengths),
                             _covering_targets(e, self._alignments, lengths)) for e in links.middle]
            return tuple(outer + middle)

        return HubBranches(side_branches(upstream), side_branches(downstream), frozenset(f.t_name for f in fragments))

    def _branch_links(self, fragments: list[AlignmentRecord]) -> tuple[_SideLinks, _SideLinks]:
        """
        The links leaving a stitched path's repeat hub upstream and downstream, other than those the flank search from
        the path's own end contig already follows (#56). A hub reported once stands
        for every copy collapsed into it, so each of its links is a branch with its own flanks. The outer links leave
        the hub's outermost contig on that side (see `Hubs.leaving_outermost`). The middle links leave any contig
        between its first and last (#62), except those entering the stitched path. Links out of the hub's other
        outermost contig on this side are neither: on the real-read benchmark they added one false flank and no true
        one. Empty without hub branches.
        """
        if not self._hub_branches:
            return _NO_LINKS
        hub = self._hubs.of_path(fragments)
        if not hub:
            return _NO_LINKS
        path = {f.t_name for f in fragments}
        # fragments are in the target's direction, so the hub's first contig is upstream
        (first, _), (last, _) = hub.contigs[0], hub.contigs[-1]
        links_by_side: list[_SideLinks] = []
        for side, end, outer in ((-1, fragments[0], first), (1, fragments[-1], last)):
            middle = [e for e in self._hubs.leaving(hub, side) if e.u not in (first, last) and e.v not in path]
            if end.t_name == outer:  # the walk starts on the hub's edge, so it already leaves by every outer link
                links_by_side.append(_SideLinks([], middle))
                continue
            # The search from the end contig follows the branch along the link into it
            links_by_side.append(_SideLinks([e for e in self._hubs.leaving_outermost(hub, side)
                                             if (e.v, e.v_strand) != (end.t_name, end.strand * side)], middle))
        return links_by_side[0], links_by_side[1]


# Functions ------------------------------------------------------------------------------------------------------------
def _beyond_contig_end(records: Iterable[AlignmentRecord], strand: Strand, side: Context,
                       graph: AssemblyGraph) -> int:
    """
    How much of a locus's target runs on past the contig end a flank search leaves by (#66): the target bases an
    alignment leaves unaligned at that end, when it reaches the end within the largest overlap of a link leaving it
    plus OVERLAP_SLACK and those bases are more than the contig has left, so the rest of the copy is on the next
    contig. Of several alignments that do, the one nearest the end counts. 0 if none does: an alignment that stops
    inside the contig, or short of it by more than its unaligned bases, is a truncated copy, whose missing bases are
    nowhere. Synthetic stitch records are left out: they overshoot by one overlap.

    Args:
        records: The locus's alignments on the contig.
        strand: The strand the locus is read on, which sets which contig end is upstream.
        side: Context.UPSTREAM or Context.DOWNSTREAM, the side the flank search leaves by.
        graph: The assembly graph, for the overlaps of the links leaving the contig.
    """
    walk_direction = strand if side == Context.DOWNSTREAM else -strand
    exit_strand = Strand.FORWARD if walk_direction == 1 else Strand.REVERSE
    best: Optional[tuple[int, int]] = None  # (gap to the contig end, target bases past the alignment there)
    for rec in records:
        if rec.idx == -1:
            continue
        tolerance = graph.exit_overlap(rec.t_name, exit_strand) + OVERLAP_SLACK
        gap = rec.t_length - rec.t_end if walk_direction == 1 else rec.t_start
        if gap > tolerance:
            continue
        # The target's own 3' end lies past the contig end it is read towards, its 5' end past the other
        reads_towards = (rec.strand == Strand.FORWARD) == (walk_direction == 1)
        past = rec.q_length - rec.q_end if reads_towards else rec.q_start
        if past <= gap:
            continue  # the rest of the target would fit on this contig, where it does not align
        if best is None or (gap, -past) < (best[0], -best[1]):
            best = (gap, past)
    return 0 if best is None else best[1]


def _carried_past_link(link: Edge, alignments: Mapping[str, AlignmentBatch],
                       contig_lengths: Mapping[str, int]) -> int:
    """
    How far a copy's target runs onto a hub branch's first contig `link.v` past the overlap it shares with the hub
    (#65), read along the walk: the furthest end of an alignment that starts where the contig is entered, within
    STRICT_SLACK. 0 if none does. The hub's edge is target end to end, so a copy carrying on past it starts in
    the overlap; an alignment starting past it is another IS beside this one.

    Args:
        link: The link from the hub into the branch.
        alignments: Each contig's real alignments, before stitching.
        contig_lengths: Each contig's length.
    """
    batch = alignments.get(link.v)
    if batch is None or not len(batch):
        return 0
    if link.v_strand == Strand.FORWARD:
        starts, ends = batch.t_starts, batch.t_ends
    else:
        length = contig_lengths[link.v]
        starts, ends = length - batch.t_ends, length - batch.t_starts
    entering = starts <= STRICT_SLACK
    if not entering.any():
        return 0
    return max(0, int(ends[entering].max()) - link.overlap)


def _covering_targets(link: Edge, alignments: Mapping[str, AlignmentBatch],
                      contig_lengths: Mapping[str, int]) -> WalkSpans:
    """
    The target alignments on a hub branch's first contig `link.v`, read along the walk and in the order they start,
    when between them they cover it end to end (#62): no stretch of it, at either end or between two of them, longer
    than the link's overlap plus STRICT_SLACK. Any target counts, not only the copy's own, as a loop of one copy can
    carry another IS inside it. Empty if they do not cover it.

    Args:
        link: The link from the hub into the branch.
        alignments: Each contig's real alignments, before stitching.
        contig_lengths: Each contig's length.
    """
    batch = alignments.get(link.v)
    if batch is None or not len(batch):
        return ()
    length = contig_lengths[link.v]
    if link.v_strand == Strand.FORWARD:
        spans = zip(batch.t_starts.tolist(), batch.t_ends.tolist())
    else:
        spans = zip((length - batch.t_ends).tolist(), (length - batch.t_starts).tolist())
    targets = tuple(sorted(spans))
    slack = link.overlap + STRICT_SLACK
    reached = 0
    for start, end in targets:
        if start > reached + slack:
            return ()
        reached = max(reached, end)
    return targets if length - reached <= slack else ()
