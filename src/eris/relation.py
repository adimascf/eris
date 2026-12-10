"""
How one gene stands to one IS copy's target: a passenger or a flank, on which side, how far away, and what the
insertion does to it. Every position here is read in the target's own direction, so upstream is always lower.
"""
from collections.abc import Iterable
from typing import NamedTuple, Optional

from eris.constants import CROSSING, Context, Effect, Orientation, Strand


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


# Functions ------------------------------------------------------------------------------------------------------------
def relate(start: int, end: int, same_strand: Optional[bool], *, upstream: Optional[End], downstream: Optional[End],
           hops: int, frameshifts: Iterable[int] = (), overlap_gene_fraction: Optional[float] = None) -> Relation:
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


def same_strand(gene: Strand, target: Strand) -> Optional[bool]:
    """Whether a gene is on its target's strand, for `relate`; None when either has no strand."""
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


def _near_an_end(frameshifts: Iterable[int], upstream: Optional[End], downstream: Optional[End]) -> bool:
    """Whether any frameshift lies within FRAMESHIFT_REACH bp of a target end."""
    ends = [e.at for e in (upstream, downstream) if e is not None]
    return any(abs(pos - at) <= FRAMESHIFT_REACH for pos in frameshifts for at in ends)
