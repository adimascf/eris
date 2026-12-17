"""
How one gene stands to one IS copy's target: a passenger or a flank, on which side, how far away, and what the
insertion does to it. A gene is related to a target only on a TargetAxis: its contig laid along the target's
direction, so upstream is always lower. Callers give positions on the contig, and the axis turns them.
"""
from collections.abc import Iterable
from typing import NamedTuple, Optional

from eris.constants import CROSSING, Context, Effect, Orientation, Strand
from eris.interval import Interval


# Constants ------------------------------------------------------------------------------------------------------------
FRAMESHIFT_REACH = 5  # bp from a target end within which a frameshift truncates a gene
_ROUNDING_TOLERANCE = 1e-9  # bp; far below one base, far above the rounding error of a fraction times a gene length


# Classes --------------------------------------------------------------------------------------------------------------
class End(NamedTuple):
    """
    One outer end of a target.

    Attributes:
        at: Where the end is: genes are judged crossing it, and their gap measured, here.
        runs_on: Target bases that run on past `at`, outward, such as past a contig end (#66). They count as inside
            the target for --overlap-gene-fraction (#102), but do not move the end. Across a link, the walk measures
            from where the target ends, past the contig end or a hub branch's edge (#65), so nothing runs on there.
    """
    at: int
    runs_on: int = 0


class StartSite(NamedTuple):
    """
    What a gene's sequence says about its start codon, read on the gene's strand (#126, ADR 0010).

    Attributes:
        open_reach: The furthest in bp a target end can lie back from the start codon with no whole in-frame stop
            codon between them: the gene's frame runs open that far back, at most to its contig's edge.
        shine_dalgarno: Whether a strong Shine-Dalgarno motif ends 5-10 bp before the start codon, the mark of a real
            start.
    """
    open_reach: int
    shine_dalgarno: bool


class Relation(NamedTuple):
    """
    How one gene stands to one target.

    Attributes:
        context: Where the gene lies against the target, read in the target's direction.
        distance_bp: The gap in bp between the gene and the target end it lies past, never negative: 0 for a gene
            inside the target or crossing an end (ADR 0007).
        effect: What the insertion does to the gene.
        orientation: Whether the gene is on the target's strand.
    """
    context: Context
    distance_bp: int
    effect: Effect
    orientation: Orientation


class TargetAxis(NamedTuple):
    """
    One contig laid along a target's direction, so that upstream is always lower: genes on it are related to the
    target here, and only here, from where they lie on the contig.

    Attributes:
        sign: 1 where the contig runs in the target's direction, -1 where it runs against it.
        offset: Where the contig's position 0 lies on the axis.
        upstream: The target's upstream end on the axis, or None where it is not a target end (see `_relate`).
        downstream: The target's downstream end on the axis, or None likewise.
        hops: Links crossed to reach the contig; 0 on the target's own contig.
        overlap_gene_fraction: See `_relate`.
    """
    sign: int
    offset: int
    upstream: Optional[End]
    downstream: Optional[End]
    hops: int = 0
    overlap_gene_fraction: Optional[float] = None

    @classmethod
    def on_contig(cls, start: int, end: int, strand: Strand, *, upstream_runs_on: int = 0,
                  downstream_runs_on: int = 0, upstream_junction: bool = False, downstream_junction: bool = False,
                  overlap_gene_fraction: Optional[float] = None) -> 'TargetAxis':
        """
        The axis of a target from `start` to `end` on its own contig, read on `strand`. Each end runs on past the
        contig end beyond it by its `runs_on` (#66), and is None where it is a junction with the next piece (#101).
        ValueError if the target has no strand, as then it has no upstream.
        """
        if strand == Strand.UNSTRANDED:
            raise ValueError("A target needs a strand to tell its upstream from its downstream")
        sign = int(strand)
        upstream, downstream = (start, end) if sign == 1 else (-end, -start)
        return cls(sign, 0, None if upstream_junction else End(int(upstream), int(upstream_runs_on)),
                   None if downstream_junction else End(int(downstream), int(downstream_runs_on)),
                   0, overlap_gene_fraction)

    @classmethod
    def across_link(cls, length: int, entered: Strand, starts_at: int, *, downstream: bool, hops: int,
                    overlap_gene_fraction: Optional[float] = None) -> 'TargetAxis':
        """
        The axis of a contig `length` bp long that a flank search enters across a link on strand `entered`, walking
        `downstream` of the target or upstream of it, with the contig starting `starts_at` bp along the walk past
        where the target ends: negative where the target runs on onto the contig. Only that end is in reach (#64).
        The target's own strand on its contig plays no part, as the walk reads the target in the direction it walks
        (#129).
        """
        # Along the walk, a contig entered on '+' runs from `starts_at`, and one entered on '-' runs back from `length`
        walk_sign, walk_offset = (1, starts_at) if entered == Strand.FORWARD else (-1, length + starts_at)
        # Walking downstream runs in the target's direction, and walking upstream against it
        turn = 1 if downstream else -1
        return cls(turn * walk_sign, turn * walk_offset, None if downstream else End(0),
                   End(0) if downstream else None, hops, overlap_gene_fraction)

    @property
    def _target_strand(self) -> Strand:
        """The strand of the contig that the target is read on."""
        return Strand.FORWARD if self.sign == 1 else Strand.REVERSE

    def relate(self, gene: Interval, *, frameshifts: Iterable[int] = (),
               start_site: Optional[StartSite] = None) -> Relation:
        """
        The relation to the target of a gene lying at `gene` on the contig, with frameshifts at the contig positions
        `frameshifts` and start site `start_site` (see `_relate`).
        """
        start, end = self._position(gene.start), self._position(gene.end)
        return _relate(min(start, end), max(start, end), _same_strand(Strand(gene.strand), self._target_strand),
                      upstream=self.upstream, downstream=self.downstream, hops=self.hops,
                      frameshifts=[self._position(p) for p in frameshifts],
                      overlap_gene_fraction=self.overlap_gene_fraction, start_site=start_site)

    def _position(self, contig_position: int) -> int:
        """Where a contig position lies on the axis."""
        return self.sign * int(contig_position) + self.offset


# Functions ------------------------------------------------------------------------------------------------------------
def _relate(start: int, end: int, same_strand: Optional[bool], *, upstream: Optional[End], downstream: Optional[End],
            hops: int, frameshifts: Iterable[int] = (), overlap_gene_fraction: Optional[float] = None,
            start_site: Optional[StartSite] = None) -> Relation:
    """
    The relation of a gene from `start` to `end` to a target, both read in the target's direction.

    Args:
        start: The gene's start.
        end: The gene's end.
        same_strand: Whether the gene is on the target's strand; None when either has no strand.
        upstream: The target's upstream end, or None where it is not a target end: a junction where a stitched target
            runs on into its next piece (#101), or an end out of reach across a link.
        downstream: The target's downstream end, or None likewise.
        hops: Links crossed to reach the gene; 0 on the target's own contig.
        frameshifts: The gene's frameshift positions. One within FRAMESHIFT_REACH bp of an end truncates the gene, but
            only at hop 0: across a link, the target's ends are not on the gene's contig (ADR 0007).
        overlap_gene_fraction: A gene crossing an end with at least this fraction of its length inside the target is
            the target's own gene, so it is inside, not disrupted (#102); None to leave every crossing gene crossing.
        start_site: The gene's start site, or None if not looked up. A gene past an end whose start faces it, whose
            frame runs open back to it and whose start has no Shine-Dalgarno motif is the 3' piece of a gene the
            insertion split, restarted past it, so it is DISRUPTED (#126, ADR 0010). Unlike a frameshift, this holds
            at any hop (#131): the open reach stops at the gene's contig's edge, so across a link the rule fires only
            where the target's end lies on the gene's own contig, and the open stretch it relies on is checked there.

    Returns:
        A gene past an end is UPSTREAM or DOWNSTREAM of it. A gene crossing an end is OVERLAPPING_START,
        OVERLAPPING_END, or OVERLAPPING for both, and DISRUPTED. Any other gene, as one wholly inside the target
        (#100), is INSIDE.
    """
    effect = Effect.NONE
    if upstream is not None and end <= upstream.at:
        context, distance = Context.UPSTREAM, upstream.at - end
    elif downstream is not None and start >= downstream.at:
        context, distance = Context.DOWNSTREAM, start - downstream.at
    else:
        distance = 0
        context = _crossing(start < upstream.at if upstream is not None else False,
                            end > downstream.at if downstream is not None else False)
        if context in CROSSING:
            if (overlap_gene_fraction is not None
                    and inside_enough(_inside_bp(start, end, upstream, downstream), end - start,
                                      overlap_gene_fraction)):
                context = Context.INSIDE
            else:
                effect = Effect.DISRUPTED

    if _open_frame_piece(context, distance, same_strand, start_site):
        effect = Effect.DISRUPTED
    if hops == 0 and _near_an_end(frameshifts, upstream, downstream):
        effect = Effect.TRUNCATED if effect == Effect.NONE else effect | Effect.TRUNCATED

    orientation = Orientation.NONE if same_strand is None else (
        Orientation.SAME if same_strand else Orientation.OPPOSITE)
    return Relation(context, distance, effect, orientation)


def inside_enough(inside_bp: int, length: int, fraction: float) -> bool:
    """
    Whether a gene `length` bp long, with `inside_bp` of them inside a target, has at least `fraction` of its length
    inside it: for a gene crossing a target end, whether it is the target's own gene (#102). A small tolerance keeps
    exactly that fraction from falling short by floating-point rounding: 0.55 * 180 is 99.00000000000001.
    """
    return inside_bp >= fraction * length - _ROUNDING_TOLERANCE


def _same_strand(gene: Strand, target: Strand) -> Optional[bool]:
    """Whether a gene is on its target's strand, for `_relate`; None when either has no strand."""
    if Strand.UNSTRANDED in (gene, target):
        return None
    return gene == target


def _crossing(crosses_upstream: bool, crosses_downstream: bool) -> Context:
    """The context of a gene not past either end, from the ends it crosses."""
    if crosses_upstream:
        return Context.OVERLAPPING if crosses_downstream else Context.OVERLAPPING_START
    return Context.OVERLAPPING_END if crosses_downstream else Context.INSIDE


def _inside_bp(start: int, end: int, upstream: Optional[End], downstream: Optional[End]) -> int:
    """
    A gene's bases inside the target, which runs on past each end by its `runs_on`, and past a junction as far as the
    gene does.
    """
    low = upstream.at - upstream.runs_on if upstream is not None else start
    high = downstream.at + downstream.runs_on if downstream is not None else end
    return min(high, end) - max(low, start)


def _open_frame_piece(context: Context, distance: int, same_strand: Optional[bool],
                      start_site: Optional[StartSite]) -> bool:
    """
    Whether a gene past an end, `distance` bp from it, is a 3' piece restarted past it: its start faces the end, its
    frame runs open back to it, and its start has no Shine-Dalgarno motif.
    """
    if start_site is None or same_strand is None or start_site.shine_dalgarno or distance > start_site.open_reach:
        return False
    # Read in the target's direction, a gene on the target's strand starts at its upstream end
    return context == Context.DOWNSTREAM if same_strand else context == Context.UPSTREAM


def _near_an_end(frameshifts: Iterable[int], upstream: Optional[End], downstream: Optional[End]) -> bool:
    """Whether any frameshift lies within FRAMESHIFT_REACH bp of a target end."""
    ends = [e.at for e in (upstream, downstream) if e is not None]
    return any(abs(pos - at) <= FRAMESHIFT_REACH for pos in frameshifts for at in ends)
