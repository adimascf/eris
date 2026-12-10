import pytest

from eris.constants import Context, Effect, Orientation
from eris.relation import End, Relation, inside_enough, relate

C, E = Context, Effect
# A target from 0 to 100 in its own direction, with both its ends
TARGET = {"upstream": End(0), "downstream": End(100)}


def _relation(context, distance=0, effect=E.NONE, orientation=Orientation.SAME):
    return Relation(context, distance, effect, orientation)


@pytest.mark.parametrize("gene, ends, expected", [
    # Flanks, measured as a gap from the end they lie past
    ((-50, -10), TARGET, _relation(C.UPSTREAM, 10)),
    ((120, 200), TARGET, _relation(C.DOWNSTREAM, 20)),
    ((-50, 0), TARGET, _relation(C.UPSTREAM, 0)),
    ((100, 150), TARGET, _relation(C.DOWNSTREAM, 0)),
    # A gene wholly inside the target is inside it (#100), up to both ends
    ((10, 90), TARGET, _relation(C.INSIDE)),
    ((0, 100), TARGET, _relation(C.INSIDE)),
    # A crossing gene is 0 bp away and disrupted, never a negative distance (ADR 0007)
    ((-20, 30), TARGET, _relation(C.OVERLAPPING_START, 0, E.DISRUPTED)),
    ((80, 150), TARGET, _relation(C.OVERLAPPING_END, 0, E.DISRUPTED)),
    ((-10, 110), TARGET, _relation(C.OVERLAPPING, 0, E.DISRUPTED)),
    # A junction between stitched pieces of a target is not an end, so nothing crosses it (#101)
    ((-20, 30), {"upstream": None, "downstream": End(100)}, _relation(C.INSIDE)),
    ((80, 150), {"upstream": End(0), "downstream": None}, _relation(C.INSIDE)),
    ((-10, 110), {"upstream": None, "downstream": None}, _relation(C.INSIDE)),
    # Across a link only the end the walk leaves from is in reach: a gene ending before it is inside (#100)
    ((-30, -10), {"upstream": None, "downstream": End(0)}, _relation(C.INSIDE)),
    ((-30, 70), {"upstream": None, "downstream": End(0)}, _relation(C.OVERLAPPING_END, 0, E.DISRUPTED)),
    ((10, 50), {"upstream": None, "downstream": End(0)}, _relation(C.DOWNSTREAM, 10)),
    ((-70, 30), {"upstream": End(0), "downstream": None}, _relation(C.OVERLAPPING_START, 0, E.DISRUPTED)),
    # A target running on past an end is judged at that end for crossing and for the gap (#66)
    ((90, 140), {"upstream": End(0), "downstream": End(100, runs_on=40)},
     _relation(C.OVERLAPPING_END, 0, E.DISRUPTED)),
    ((110, 200), {"upstream": End(0), "downstream": End(100, runs_on=40)}, _relation(C.DOWNSTREAM, 10)),
])
def test_relate_places_a_gene_against_the_target_ends(gene, ends, expected):
    assert relate(*gene, True, hops=0, **ends) == expected


@pytest.mark.parametrize("gene, ends, fraction, expected", [
    ((80, 150), TARGET, 0.5, _relation(C.OVERLAPPING_END, 0, E.DISRUPTED)),  # 20 of 70 bp inside
    ((50, 150), TARGET, 0.5, _relation(C.INSIDE)),  # exactly half
    ((60, 150), TARGET, 0.5, _relation(C.OVERLAPPING_END, 0, E.DISRUPTED)),  # 40 of 90
    ((-60, 40), TARGET, 0.4, _relation(C.INSIDE)),  # exactly 40 of 100 at the start
    ((-10, 110), TARGET, 0.5, _relation(C.INSIDE)),  # over the whole target, 100 of 120
    ((-200, 300), TARGET, 0.5, _relation(C.OVERLAPPING, 0, E.DISRUPTED)),  # 100 of 500
    # 99 of 180 bp: exactly 0.55, though 0.55 * 180 is 99.00000000000001
    ((1, 181), TARGET, 0.55, _relation(C.INSIDE)),
    # A gene starting at the target's end has nothing inside, even at a fraction of 0
    ((100, 200), TARGET, 0.0, _relation(C.DOWNSTREAM, 0)),
    # Bases past an end the target runs on over count as inside (#66)
    ((90, 140), {"upstream": End(0), "downstream": End(100, runs_on=40)}, 0.9, _relation(C.INSIDE)),
    ((-20, 10), {"upstream": End(0, runs_on=30), "downstream": End(100)}, 0.9, _relation(C.INSIDE)),
    ((90, 140), {"upstream": End(0), "downstream": End(100, runs_on=20)}, 0.9,
     _relation(C.OVERLAPPING_END, 0, E.DISRUPTED)),  # 30 of 50
    # Past a junction the target runs on as far as the gene does
    ((-60, 30), {"upstream": End(0), "downstream": None}, 0.5, _relation(C.OVERLAPPING_START, 0, E.DISRUPTED)),
    ((-30, 30), {"upstream": None, "downstream": End(0)}, 0.5, _relation(C.INSIDE)),
])
def test_a_crossing_gene_at_least_the_overlap_gene_fraction_inside_the_target_is_inside_it(gene, ends, fraction,
                                                                                         expected):
    # #102
    assert relate(*gene, True, hops=0, overlap_gene_fraction=fraction, **ends) == expected


@pytest.mark.parametrize("gene, ends, frameshifts, hops, effect", [
    ((10, 98), TARGET, [97], 0, E.TRUNCATED),
    ((100, 200), TARGET, [105], 0, E.TRUNCATED),  # 5 bp from the end
    ((100, 200), TARGET, [106], 0, E.NONE),  # 6 bp
    ((-100, 0), TARGET, [-5], 0, E.TRUNCATED),
    ((80, 150), TARGET, [102], 0, E.DISRUPTED | E.TRUNCATED),
    ((80, 150), TARGET, [130, 99], 0, E.DISRUPTED | E.TRUNCATED),
    # Only at hop 0: across a link the target's ends are not on the gene's contig (ADR 0007)
    ((10, 50), {"upstream": None, "downstream": End(0)}, [1], 1, E.NONE),
    # A junction is not an end (#101), and a target running on is still judged where its end is (#66)
    ((-50, 50), {"upstream": None, "downstream": End(100)}, [0], 0, E.NONE),
    ((90, 200), {"upstream": End(0), "downstream": End(100, runs_on=40)}, [140], 0, E.DISRUPTED),
])
def test_a_frameshift_within_5_bp_of_a_target_end_truncates_the_gene(gene, ends, frameshifts, hops, effect):
    assert relate(*gene, True, hops=hops, frameshifts=frameshifts, **ends).effect == effect


def test_a_truncated_gene_inside_the_target_at_the_overlap_gene_fraction_is_inside_and_truncated():
    assert relate(50, 150, True, hops=0, frameshifts=[101], overlap_gene_fraction=0.5, **TARGET) == _relation(
        C.INSIDE, 0, E.TRUNCATED)


@pytest.mark.parametrize("same_strand, orientation", [
    (True, Orientation.SAME), (False, Orientation.OPPOSITE), (None, Orientation.NONE)])
def test_a_relation_is_oriented_by_whether_gene_and_target_share_a_strand(same_strand, orientation):
    assert relate(120, 200, same_strand, hops=0, **TARGET).orientation == orientation


@pytest.mark.parametrize("inside_bp, length, fraction, expected", [
    (50, 100, 0.5, True), (49, 100, 0.5, False), (99, 180, 0.55, True), (0, 100, 0.0, True)])
def test_inside_enough_allows_exactly_the_fraction_despite_float_rounding(inside_bp, length, fraction, expected):
    assert inside_enough(inside_bp, length, fraction) is expected
