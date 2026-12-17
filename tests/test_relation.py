import pytest

from eris.constants import Context, Effect, Orientation, Strand
from eris.interval import Interval
from eris.relation import Relation, StartSite, TargetAxis, inside_enough

C, E = Context, Effect
F, R, U = Strand.FORWARD, Strand.REVERSE, Strand.UNSTRANDED


def _relation(context, distance=0, effect=E.NONE, orientation=Orientation.SAME):
    return Relation(context, distance, effect, orientation)


def _target(**ends):
    """A target from 0 to 100 on '+' on its own contig, so the contig's positions are the axis's."""
    return TargetAxis.on_contig(0, 100, F, **ends)


def _link(downstream: bool):
    """
    A 1000 bp contig entered across a link 100 bp past the target's end, so a contig position 100 bp further on than
    the axis position, or back from the contig's end walking upstream: only the end the walk leaves from is in reach.
    """
    if downstream:
        return TargetAxis.across_link(1000, F, -100, downstream=True, hops=1)
    return TargetAxis.across_link(1000, R, -100, downstream=False, hops=1)


def _gene(start, end, strand=F):
    return Interval(start, end, strand)


TARGET = _target()
DOWN_LINK, UP_LINK = _link(True), _link(False)


@pytest.mark.parametrize("axis, gene, expected", [
    # Flanks, measured as a gap from the end they lie past
    (TARGET, _gene(-50, -10), _relation(C.UPSTREAM, 10)),
    (TARGET, _gene(120, 200), _relation(C.DOWNSTREAM, 20)),
    (TARGET, _gene(-50, 0), _relation(C.UPSTREAM, 0)),
    (TARGET, _gene(100, 150), _relation(C.DOWNSTREAM, 0)),
    # A gene wholly inside the target is inside it (#100), up to both ends
    (TARGET, _gene(10, 90), _relation(C.INSIDE)),
    (TARGET, _gene(0, 100), _relation(C.INSIDE)),
    # A crossing gene is 0 bp away and disrupted, never a negative distance (ADR 0007)
    (TARGET, _gene(-20, 30), _relation(C.OVERLAPPING_START, 0, E.DISRUPTED)),
    (TARGET, _gene(80, 150), _relation(C.OVERLAPPING_END, 0, E.DISRUPTED)),
    (TARGET, _gene(-10, 110), _relation(C.OVERLAPPING, 0, E.DISRUPTED)),
    # A junction between stitched pieces of a target is not an end, so nothing crosses it (#101)
    (_target(upstream_junction=True), _gene(-20, 30), _relation(C.INSIDE)),
    (_target(downstream_junction=True), _gene(80, 150), _relation(C.INSIDE)),
    (_target(upstream_junction=True, downstream_junction=True), _gene(-10, 110), _relation(C.INSIDE)),
    # Across a link only the end the walk leaves from is in reach: a gene ending before it is inside (#100)
    (DOWN_LINK, _gene(70, 90), _relation(C.INSIDE)),
    (DOWN_LINK, _gene(70, 170), _relation(C.OVERLAPPING_END, 0, E.DISRUPTED)),
    (DOWN_LINK, _gene(110, 150), _relation(C.DOWNSTREAM, 10)),
    (UP_LINK, _gene(830, 930), _relation(C.OVERLAPPING_START, 0, E.DISRUPTED)),
    # A target running on past an end is judged at that end for crossing and for the gap (#66)
    (_target(downstream_runs_on=40), _gene(90, 140), _relation(C.OVERLAPPING_END, 0, E.DISRUPTED)),
    (_target(downstream_runs_on=40), _gene(110, 200), _relation(C.DOWNSTREAM, 10)),
])
def test_a_gene_is_placed_against_the_target_ends(axis, gene, expected):
    assert axis.relate(gene) == expected


@pytest.mark.parametrize("ends, gene, fraction, expected", [
    ({}, _gene(80, 150), 0.5, _relation(C.OVERLAPPING_END, 0, E.DISRUPTED)),  # 20 of 70 bp inside
    ({}, _gene(50, 150), 0.5, _relation(C.INSIDE)),  # exactly half
    ({}, _gene(60, 150), 0.5, _relation(C.OVERLAPPING_END, 0, E.DISRUPTED)),  # 40 of 90
    ({}, _gene(-60, 40), 0.4, _relation(C.INSIDE)),  # exactly 40 of 100 at the start
    ({}, _gene(-10, 110), 0.5, _relation(C.INSIDE)),  # over the whole target, 100 of 120
    ({}, _gene(-200, 300), 0.5, _relation(C.OVERLAPPING, 0, E.DISRUPTED)),  # 100 of 500
    # 99 of 180 bp: exactly 0.55, though 0.55 * 180 is 99.00000000000001
    ({}, _gene(1, 181), 0.55, _relation(C.INSIDE)),
    # A gene starting at the target's end has nothing inside, even at a fraction of 0
    ({}, _gene(100, 200), 0.0, _relation(C.DOWNSTREAM, 0)),
    # Bases past an end the target runs on over count as inside (#66)
    ({"downstream_runs_on": 40}, _gene(90, 140), 0.9, _relation(C.INSIDE)),
    ({"upstream_runs_on": 30}, _gene(-20, 10), 0.9, _relation(C.INSIDE)),
    ({"downstream_runs_on": 20}, _gene(90, 140), 0.9, _relation(C.OVERLAPPING_END, 0, E.DISRUPTED)),  # 30 of 50
    # Past a junction the target runs on as far as the gene does
    ({"downstream_junction": True}, _gene(-60, 30), 0.5, _relation(C.OVERLAPPING_START, 0, E.DISRUPTED)),
    ({"upstream_junction": True}, _gene(70, 130), 0.5, _relation(C.INSIDE)),
])
def test_a_crossing_gene_at_least_the_overlap_gene_fraction_inside_the_target_is_inside_it(ends, gene, fraction,
                                                                                         expected):
    # #102
    assert _target(overlap_gene_fraction=fraction, **ends).relate(gene) == expected


def test_across_a_link_a_crossing_gene_at_least_the_overlap_gene_fraction_inside_the_target_is_inside_it():
    axis = TargetAxis.across_link(1000, F, -100, downstream=True, hops=1, overlap_gene_fraction=0.5)
    assert axis.relate(_gene(70, 130)) == _relation(C.INSIDE)  # 30 of 60 bp before the end


@pytest.mark.parametrize("axis, gene, frameshifts, effect", [
    (TARGET, _gene(10, 98), [97], E.TRUNCATED),
    (TARGET, _gene(100, 200), [105], E.TRUNCATED),  # 5 bp from the end
    (TARGET, _gene(100, 200), [106], E.NONE),  # 6 bp
    (TARGET, _gene(-100, 0), [-5], E.TRUNCATED),
    (TARGET, _gene(80, 150), [102], E.DISRUPTED | E.TRUNCATED),
    (TARGET, _gene(80, 150), [130, 99], E.DISRUPTED | E.TRUNCATED),
    # Only at hop 0: across a link the target's ends are not on the gene's contig (ADR 0007)
    (DOWN_LINK, _gene(110, 150), [101], E.NONE),
    # A junction is not an end (#101), and a target running on is still judged where its end is (#66)
    (_target(upstream_junction=True), _gene(-50, 50), [0], E.NONE),
    (_target(downstream_runs_on=40), _gene(90, 200), [140], E.DISRUPTED),
])
def test_a_frameshift_within_5_bp_of_a_target_end_truncates_the_gene(axis, gene, frameshifts, effect):
    assert axis.relate(gene, frameshifts=frameshifts).effect == effect


def test_a_truncated_gene_inside_the_target_at_the_overlap_gene_fraction_is_inside_and_truncated():
    assert _target(overlap_gene_fraction=0.5).relate(_gene(50, 150), frameshifts=[101]) == _relation(
        C.INSIDE, 0, E.TRUNCATED)


# An open-frame piece (#126, ADR 0010): a flank whose start faces the target end, its frame open back to it
OPEN = StartSite(open_reach=50, shine_dalgarno=False)


@pytest.mark.parametrize("axis, gene, start, expected", [
    # The 3' piece of a split gene, restarted past the IS: its start faces the end and its frame runs open back to it
    (TARGET, _gene(120, 300), OPEN, _relation(C.DOWNSTREAM, 20, E.DISRUPTED)),
    (TARGET, _gene(-300, -20, R), OPEN, _relation(C.UPSTREAM, 20, E.DISRUPTED, Orientation.OPPOSITE)),
    (TARGET, _gene(150, 300), OPEN, _relation(C.DOWNSTREAM, 50, E.DISRUPTED)),  # a gap of exactly its open reach
    (TARGET, _gene(151, 300), OPEN, _relation(C.DOWNSTREAM, 51)),  # an in-frame stop lies between it and the end
    # A strong Shine-Dalgarno motif before its start marks a real start, so an intact gene
    (TARGET, _gene(120, 300), StartSite(50, True), _relation(C.DOWNSTREAM, 20)),
    # Its stop, not its start, faces the end
    (TARGET, _gene(120, 300, R), OPEN, _relation(C.DOWNSTREAM, 20, orientation=Orientation.OPPOSITE)),
    (TARGET, _gene(-300, -20), OPEN, _relation(C.UPSTREAM, 20)),
    (TARGET, _gene(120, 300, U), OPEN, _relation(C.DOWNSTREAM, 20, orientation=Orientation.NONE)),
    # At any hop: across a link the gap still has to fit its open reach, read on its own contig (#131)
    (DOWN_LINK, _gene(120, 300), OPEN, _relation(C.DOWNSTREAM, 20, E.DISRUPTED)),
    (UP_LINK, _gene(700, 880, R), OPEN, _relation(C.UPSTREAM, 20, E.DISRUPTED, Orientation.OPPOSITE)),
    (UP_LINK, _gene(700, 880), OPEN, _relation(C.UPSTREAM, 20)),  # its stop faces the end
    (DOWN_LINK, _gene(151, 300), OPEN, _relation(C.DOWNSTREAM, 51)),
    # No start site looked up
    (TARGET, _gene(120, 300), None, _relation(C.DOWNSTREAM, 20)),
])
def test_a_flank_whose_frame_runs_open_from_its_start_back_to_the_target_end_is_disrupted(axis, gene, start,
                                                                                         expected):
    assert axis.relate(gene, start_site=start) == expected


def test_an_open_frame_piece_with_a_frameshift_at_the_target_end_is_both_disrupted_and_truncated():
    assert TARGET.relate(_gene(103, 300), start_site=OPEN, frameshifts=[104]).effect == (
        E.DISRUPTED | E.TRUNCATED)


@pytest.mark.parametrize("strand, orientation", [
    (F, Orientation.SAME), (R, Orientation.OPPOSITE), (U, Orientation.NONE)])
def test_a_relation_is_oriented_by_whether_gene_and_target_share_a_strand(strand, orientation):
    assert TARGET.relate(_gene(120, 200, strand)).orientation == orientation


@pytest.mark.parametrize("inside_bp, length, fraction, expected", [
    (50, 100, 0.5, True), (49, 100, 0.5, False), (99, 180, 0.55, True), (0, 100, 0.0, True)])
def test_inside_enough_allows_exactly_the_fraction_despite_float_rounding(inside_bp, length, fraction, expected):
    assert inside_enough(inside_bp, length, fraction) is expected


OPP = Orientation.OPPOSITE


def _minus(**ends):
    """A target from 100 to 200 on '-' on its own contig: its upstream end is at 200, its downstream end at 100."""
    return TargetAxis.on_contig(100, 200, R, **ends)


@pytest.mark.parametrize("strand, gene, expected", [
    # Read on '+', upstream lies below the target on the contig
    (F, _gene(40, 90), _relation(C.UPSTREAM, 10)),
    (F, _gene(220, 300, R), _relation(C.DOWNSTREAM, 20, orientation=OPP)),
    (F, _gene(80, 130), _relation(C.OVERLAPPING_START, 0, E.DISRUPTED)),
    # Read on '-', upstream lies above it, and a gene on '-' is on the target's strand
    (R, _gene(210, 260, R), _relation(C.UPSTREAM, 10)),
    (R, _gene(20, 80), _relation(C.DOWNSTREAM, 20, orientation=OPP)),
    (R, _gene(80, 130, R), _relation(C.OVERLAPPING_END, 0, E.DISRUPTED)),
    (R, _gene(120, 180, U), _relation(C.INSIDE, orientation=Orientation.NONE)),
])
def test_a_gene_on_the_targets_own_contig_is_read_in_the_targets_direction(strand, gene, expected):
    assert TargetAxis.on_contig(100, 200, strand).relate(gene) == expected


# A 1000 bp contig a walk enters across a link, starting 100 bp past where the target ends
@pytest.mark.parametrize("downstream, entered, gene, expected", [
    # Walking downstream, the walk's own strand is the target's
    (True, F, _gene(50, 200), _relation(C.DOWNSTREAM, 150)),
    (True, R, _gene(800, 950, R), _relation(C.DOWNSTREAM, 150)),
    (True, R, _gene(800, 950), _relation(C.DOWNSTREAM, 150, orientation=OPP)),
    # Walking upstream, against it, whatever strand the target has on its own contig (#129)
    (False, F, _gene(50, 200), _relation(C.UPSTREAM, 150, orientation=OPP)),
    (False, R, _gene(800, 950), _relation(C.UPSTREAM, 150)),
    (False, R, _gene(800, 950, R), _relation(C.UPSTREAM, 150, orientation=OPP)),
])
def test_a_gene_across_a_link_is_read_along_the_walk_whatever_the_targets_own_strand(downstream, entered, gene,
                                                                                    expected):
    axis = TargetAxis.across_link(1000, entered, 100, downstream=downstream, hops=1)
    assert axis.relate(gene) == expected


@pytest.mark.parametrize("downstream, entered, gene, expected", [
    # The target runs on 50 bp onto the contig, so a gene there crosses its end or lies inside it (#64, #100)
    (True, F, _gene(0, 100), _relation(C.OVERLAPPING_END, 0, E.DISRUPTED)),
    (True, F, _gene(10, 40), _relation(C.INSIDE)),
    (False, R, _gene(900, 1000, R), _relation(C.OVERLAPPING_START, 0, E.DISRUPTED, OPP)),
    (False, R, _gene(960, 990), _relation(C.INSIDE)),
])
def test_across_a_link_only_the_target_end_the_walk_leaves_from_is_in_reach(downstream, entered, gene, expected):
    axis = TargetAxis.across_link(1000, entered, -50, downstream=downstream, hops=1)
    assert axis.relate(gene) == expected


@pytest.mark.parametrize("axis, gene, frameshifts, start_site, expected", [
    # A frameshift is placed on the contig, and truncates within 5 bp of the end in the target's direction
    (_minus(), _gene(40, 98, R), [96], None, _relation(C.DOWNSTREAM, 2, E.TRUNCATED)),
    (_minus(), _gene(40, 98, R), [94], None, _relation(C.DOWNSTREAM, 2)),
    # Run-on past the contig end beyond the upstream end counts as inside the target (#66, #102)
    (_minus(upstream_runs_on=40, overlap_gene_fraction=0.9), _gene(190, 240, R), [], None, _relation(C.INSIDE)),
    (_minus(upstream_runs_on=40), _gene(190, 240, R), [], None, _relation(C.OVERLAPPING_START, 0, E.DISRUPTED)),
    # A junction at the downstream bound, the low one on '-', is not an end (#101)
    (_minus(downstream_junction=True), _gene(80, 130, R), [], None, _relation(C.INSIDE)),
    # On '-' a gene's start is its high end: one on the target's strand starts facing the downstream end (ADR 0010)
    (_minus(), _gene(20, 80, R), [], OPEN, _relation(C.DOWNSTREAM, 20, E.DISRUPTED)),
    (_minus(), _gene(20, 80), [], OPEN, _relation(C.DOWNSTREAM, 20, orientation=OPP)),
    # Across a link, frameshifts never truncate, but an open-frame piece is still disrupted (ADR 0007, #131)
    (TargetAxis.across_link(1000, R, 0, downstream=False, hops=1), _gene(900, 980, R), [998], OPEN,
     _relation(C.UPSTREAM, 20, E.DISRUPTED, OPP)),
])
def test_frameshifts_and_start_sites_are_read_on_the_targets_axis(axis, gene, frameshifts, start_site, expected):
    assert axis.relate(gene, frameshifts=frameshifts, start_site=start_site) == expected


def test_a_target_without_a_strand_has_no_axis():
    with pytest.raises(ValueError):
        TargetAxis.on_contig(100, 200, U)
