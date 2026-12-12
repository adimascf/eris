import importlib.util
import itertools
import random
import sys
from pathlib import Path

import pytest

# The builder is a script, not part of the eris package; it imports build_relation_truth from the same directory
_SCRIPTS = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_spec = importlib.util.spec_from_file_location("build_synthetic_insertions", _SCRIPTS / "build_synthetic_insertions.py")
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)

REPLICON = "chr"


def gene(tag, start, end, strand="+"):
    cds = synth.Cds(REPLICON, start, end, strand, partial=False, pseudo=False, gene=tag, product=f"{tag} product")
    return tag, cds


def genes(*entries):
    return dict(entries)


def target(name="ISX", length=100, tsd=4):
    return synth.Target(name=name, identifier=f"{name}_fam_group", sequence="A" * length, tsd=tsd)


def insertion(point, strand="+", tsd=4, length=100, kind="mid_gene", hosts=(), name="ISX", copy_name="ISX_1"):
    return synth.Insertion(copy_name=copy_name, target=target(name, length, tsd), strand=strand, point=point,
                           kind=kind, hosts=tuple(hosts))


# Target-site duplication and genome building ------------------------------------------------------------------------

def test_the_target_site_is_duplicated_on_each_side_of_the_insertion():
    reference = "AAAACCCCGGGGTTTT"  # the site at 4..8 is 'CCCC'
    ins = synth.Insertion("ISX_1", synth.Target("ISX", "ISX_fam_group", "GGG", 4), "+", 4, "mid_gene", ())

    assert synth.build_genome(reference, [ins]) == "AAAA" + "CCCC" + "GGG" + "CCCC" + "GGGGTTTT"


def test_an_insertion_on_the_minus_strand_carries_the_reverse_complement():
    reference = "AAAACCCCGGGGTTTT"
    ins = synth.Insertion("ISX_1", synth.Target("ISX", "ISX_fam_group", "ATTG", 2), "-", 4, "mid_gene", ())

    assert synth.build_genome(reference, [ins]) == "AAAA" + "CC" + "CAAT" + "CC" + "CCGGGGTTTT"


def test_an_is_without_a_target_site_duplication_inserts_only_itself():
    reference = "AAAACCCCGGGGTTTT"
    ins = synth.Insertion("ISX_1", synth.Target("ISX", "ISX_fam_group", "GGG", 0), "+", 4, "mid_gene", ())

    assert synth.build_genome(reference, [ins]) == "AAAA" + "GGG" + "CCCCGGGGTTTT"


def test_several_insertions_are_written_in_reference_order():
    reference = "".join("ACGT"[i % 4] for i in range(40))
    first = synth.Insertion("ISX_1", synth.Target("ISX", "ISX_fam_group", "GGG", 2), "+", 4, "mid_gene", ())
    second = synth.Insertion("ISY_1", synth.Target("ISY", "ISY_fam_group", "TTTT", 0), "+", 20, "mid_gene", ())

    built = synth.build_genome(reference, [second, first])

    assert built == reference[:6] + "GGG" + reference[4:6] + reference[6:20] + "TTTT" + reference[20:]


# Liftover -----------------------------------------------------------------------------------------------------------

def test_liftover_leaves_coordinates_before_the_first_insertion_alone():
    lift = synth.Liftover([insertion(point=1000, tsd=4, length=100)])

    assert lift(0) == 0
    assert lift(1000) == 1000
    assert lift(1004) == 1004 + 104  # the first base after the target site sits past the inserted block


def test_liftover_adds_up_the_blocks_before_a_coordinate():
    first = insertion(point=1000, tsd=4, length=100, copy_name="ISX_1")
    second = insertion(point=5000, tsd=0, length=50, copy_name="ISX_2")

    lift = synth.Liftover([first, second])

    assert lift(2000) == 2000 + 104
    assert lift(6000) == 6000 + 104 + 50


def test_the_is_span_is_the_inserted_sequence_without_its_duplicated_site():
    ins = insertion(point=1000, tsd=4, length=100)
    lift = synth.Liftover([ins])

    assert lift.span(ins) == (1004, 1104)
    assert lift(1004) == 1104 + 4  # the duplicated site follows the IS


def test_a_disrupted_gene_spans_the_insertion_after_liftover():
    ins = insertion(point=1500, tsd=4, length=100)
    lift = synth.Liftover([ins])
    start, end = lift(1000), lift(2000)
    is_start, is_end = lift.span(ins)

    assert start < is_start < is_end < end
    assert end - start == 1000 + 104


# Which genes an insertion disrupts ------------------------------------------------------------------------------------

def test_a_site_strictly_inside_a_gene_disrupts_it():
    assert synth.hosts_at(500, 4, genes(gene("g1", 100, 900))) == ("g1",)


def test_a_site_outside_every_gene_disrupts_nothing():
    assert synth.hosts_at(950, 4, genes(gene("g1", 100, 900))) == ()


def test_a_site_in_the_overlap_of_two_genes_disrupts_both():
    both = genes(gene("g1", 100, 900), gene("g2", 800, 1600))

    assert synth.hosts_at(850, 4, both) == ("g1", "g2")


def test_a_site_straddling_a_gene_boundary_is_refused():
    assert synth.hosts_at(898, 4, genes(gene("g1", 100, 900))) is None


def test_a_site_flush_with_the_gene_end_is_refused():
    # Its duplicate would leave a whole copy of the gene before the IS, so the insertion would not cut it
    assert synth.hosts_at(896, 4, genes(gene("g1", 100, 900))) is None


def test_a_site_one_base_short_of_the_gene_end_disrupts_it():
    assert synth.hosts_at(895, 4, genes(gene("g1", 100, 900))) == ("g1",)


def test_a_site_starting_at_the_first_base_of_a_gene_is_refused():
    assert synth.hosts_at(100, 4, genes(gene("g1", 100, 900))) is None


def test_an_insertion_just_past_the_last_base_of_a_gene_disrupts_nothing():
    assert synth.hosts_at(900, 4, genes(gene("g1", 100, 900))) == ()


# Placing the insertion point ------------------------------------------------------------------------------------------

@pytest.fixture
def rng():
    return random.Random(0)  # noqa: S311  reproducible test data, not a secret


def test_mid_gene_points_land_near_the_middle_of_the_gene(rng):
    _, g = gene("g1", 1000, 2000)

    for _ in range(20):
        point = synth.propose_point("mid_gene", (g,), tsd=4, rng=rng)
        assert 1250 <= point <= 1750


def test_a_point_inside_the_left_end_is_one_to_ten_bases_in(rng):
    _, g = gene("g1", 1000, 2000)

    for _ in range(20):
        assert synth.propose_point("inside_left_end", (g,), tsd=4, rng=rng) - 1000 in range(1, 11)


def test_a_point_inside_the_right_end_leaves_one_to_ten_bases_of_the_gene(rng):
    _, g = gene("g1", 1000, 2000)

    for _ in range(20):
        point = synth.propose_point("inside_right_end", (g,), tsd=4, rng=rng)
        assert 2000 - (point + 4) in range(1, 11)


def test_a_point_at_the_stop_codon_sits_in_the_last_codon_of_a_forward_gene(rng):
    _, g = gene("g1", 1000, 2000, "+")

    assert synth.propose_point("at_stop", (g,), tsd=0, rng=rng) == 1999


def test_a_forward_gene_has_no_stop_codon_point_for_an_is_that_duplicates_more_bases(rng):
    # The site would reach past the gene's last base, leaving a whole copy of the gene before the IS
    _, g = gene("g1", 1000, 2000, "+")

    assert synth.propose_point("at_stop", (g,), tsd=4, rng=rng) is None


def test_a_point_at_the_stop_codon_sits_in_the_first_codon_of_a_reverse_gene(rng):
    _, g = gene("g1", 1000, 2000, "-")

    assert synth.propose_point("at_stop", (g,), tsd=4, rng=rng) == 1001


def test_a_point_outside_a_gene_is_one_to_fifty_bases_away(rng):
    _, g = gene("g1", 1000, 2000)
    distances = set()

    for _ in range(40):
        point = synth.propose_point("outside_gene", (g,), tsd=4, rng=rng)
        distances.add(point - 2000 if point >= 2000 else 1000 - (point + 4))
    assert distances and all(d in range(1, 51) for d in distances)


def test_a_one_bp_outside_point_leaves_a_single_base_between_the_gene_and_the_site(rng):
    _, g = gene("g1", 1000, 2000)
    points = {synth.propose_point("one_bp_outside", (g,), tsd=4, rng=rng) for _ in range(20)}

    assert points == {2001, 1000 - 4 - 1}


def test_a_convergent_pair_point_sits_in_the_gap_between_the_two_genes(rng):
    _, left = gene("g1", 1000, 2000, "+")
    _, right = gene("g2", 2020, 3000, "-")

    for _ in range(20):
        point = synth.propose_point("convergent_pair", (left, right), tsd=4, rng=rng)
        assert point >= 2000 and point + 4 <= 2020


def test_an_overlapping_pair_point_sits_inside_the_shared_bases(rng):
    _, left = gene("g1", 1000, 2000, "+")
    _, right = gene("g2", 1900, 3000, "+")

    for _ in range(20):
        point = synth.propose_point("shared_bases", (left, right), tsd=4, rng=rng)
        assert point > 1900 and point + 4 < 2000


def test_a_gene_too_short_for_the_kind_has_no_point(rng):
    _, g = gene("g1", 1000, 1006)

    assert synth.propose_point("at_stop", (g,), tsd=20, rng=rng) is None


# Truth rows -----------------------------------------------------------------------------------------------------------

def one_insertion_truth(point, all_genes, tsd=4, length=100, strand="+", kind="mid_gene", **kwargs):
    ins = synth.Insertion("ISX_1", synth.Target("ISX", "ISX_fam_group", "A" * length, tsd), strand, point, kind,
                          synth.hosts_at(point, tsd, all_genes) or ())
    return synth.build_truth([ins], all_genes, synth.Liftover([ins]), REPLICON, **kwargs)


def test_a_disrupted_gene_becomes_one_truth_piece_on_each_side():
    rows = one_insertion_truth(1500, genes(gene("g1", 1000, 2000)))

    assert [r["effect"] for r in rows] == ["disrupted", "disrupted"]
    assert {r["side"] for r in rows} == {"upstream", "downstream"}
    assert {r["locus_tag"] for r in rows} == {"g1"}
    assert all(r["distance_bp"] == 0 and r["partial"] for r in rows)


def test_the_two_pieces_of_a_disrupted_gene_abut_the_is():
    rows = one_insertion_truth(1500, genes(gene("g1", 1000, 2000)))
    upstream = next(r for r in rows if r["side"] == "upstream")
    downstream = next(r for r in rows if r["side"] == "downstream")

    assert (upstream["cds_start"], upstream["cds_end"]) == (1000, 1504)
    assert (downstream["cds_start"], downstream["cds_end"]) == (1604, 2104)


def test_sides_are_read_in_the_direction_of_the_insertion():
    forward = one_insertion_truth(1500, genes(gene("g1", 1000, 2000)), strand="+")
    reverse = one_insertion_truth(1500, genes(gene("g1", 1000, 2000)), strand="-")
    first = lambda rows: next(r["side"] for r in rows if r["cds_start"] == 1000)

    assert first(forward) == "upstream"
    assert first(reverse) == "downstream"


def test_an_intact_neighbour_is_a_truth_flank_with_no_effect():
    rows = one_insertion_truth(2500, genes(gene("g1", 1000, 2000), gene("g2", 3000, 4000)))

    assert [(r["locus_tag"], r["effect"], r["distance_bp"]) for r in rows] == [
        ("g1", "none", 504), ("g2", "none", 500)]


def test_a_neighbour_beyond_the_flank_distance_is_left_out():
    rows = one_insertion_truth(2500, genes(gene("g1", 1000, 2000), gene("g2", 3000, 4000)), max_flank_distance=502)

    assert [r["locus_tag"] for r in rows] == ["g2"]


def test_only_the_nearest_flanks_of_each_side_are_written():
    nearby = genes(gene("g1", 1000, 2000), gene("g2", 2100, 2200), gene("g3", 2300, 2400))
    rows = one_insertion_truth(5000, nearby, max_flank_distance=5000, flank_budget=2)

    assert [r["locus_tag"] for r in rows] == ["g3", "g2"]


def test_both_genes_sharing_the_target_site_bases_are_disrupted():
    rows = one_insertion_truth(1950, genes(gene("g1", 1000, 2000), gene("g2", 1900, 3000)),
                               kind="shared_bases")

    assert {(r["locus_tag"], r["effect"]) for r in rows} == {("g1", "disrupted"), ("g2", "disrupted")}
    assert len(rows) == 4


def test_both_genes_of_a_convergent_pair_are_untouched():
    rows = one_insertion_truth(2005, genes(gene("g1", 1000, 2000, "+"), gene("g2", 2020, 3000, "-")),
                               kind="convergent_pair")

    assert {(r["locus_tag"], r["effect"]) for r in rows} == {("g1", "none"), ("g2", "none")}


def test_truth_rows_carry_the_synthetic_is_coordinates():
    rows = one_insertion_truth(1500, genes(gene("g1", 1000, 2000)))

    assert {(r["is_id"], r["is_start"], r["is_end"], r["is_strand"]) for r in rows} == {("ISX_1", 1504, 1604, "+")}


# Planning and determinism ---------------------------------------------------------------------------------------------

def many_genes(blocks=60, stride=12_000):
    """Blocks of a convergent pair 20 bp apart, a gene overlapping the second of them, and a lone gene."""
    entries = []
    for i in range(blocks):
        base = 10_000 + i * stride
        entries += [gene(f"g{i}a", base, base + 1500, "+"), gene(f"g{i}b", base + 1520, base + 3000, "-"),
                    gene(f"g{i}c", base + 2900, base + 4400, "+"), gene(f"g{i}d", base + 6000, base + 7500, "+")]
    return genes(*entries)


def test_every_planned_insertion_is_valid_and_spaced_out():
    targets = [target("ISA", 800, 9), target("ISB", 1200, 0), target("ISC", 2500, 8)]
    all_genes = many_genes()

    insertions = synth.plan_insertions(all_genes, targets, forbidden=[(0, 10_000)], seed=1)

    points = sorted(i.point for i in insertions)
    assert len(insertions) >= 50
    assert all(b - a >= synth.MIN_SPACING for a, b in itertools.pairwise(points))
    assert all(p >= 10_000 for p in points)
    for i in insertions:
        assert synth.hosts_at(i.point, i.target.tsd, all_genes) == i.hosts


def test_the_insertions_in_a_gene_are_balanced_between_the_two_orientations():
    targets = [target("ISA", 800, 9), target("ISB", 1200, 0), target("ISC", 2500, 8)]
    all_genes = many_genes()

    insertions = synth.plan_insertions(all_genes, targets, forbidden=[], seed=1)

    in_gene = [i for i in insertions if i.hosts]
    same = sum(i.strand == all_genes[i.hosts[0]].strand for i in in_gene)
    assert abs(same - (len(in_gene) - same)) <= 1


def test_an_insertion_never_touches_a_gene_the_truth_cannot_label():
    """A site inside a partial, pseudo or non-coding gene would cut a gene the truth never calls disrupted."""
    targets = [target("ISA", 800, 9)]
    all_genes = many_genes()
    tag, pseudo = gene("pseudo1", 10_000 + 6000, 10_000 + 7500, "+")
    all_genes[tag] = synth.Cds(REPLICON, pseudo.start, pseudo.end, "+", partial=False, pseudo=True, gene="pseudo1")
    del all_genes["g0d"]  # the complete gene those coordinates held

    insertions = synth.plan_insertions(all_genes, targets, forbidden=[], seed=2)

    assert all(not (pseudo.start < i.point and i.point + 9 < pseudo.end) for i in insertions)
    assert all(not (i.point < pseudo.end and pseudo.start < i.point + 9) for i in insertions)


def test_the_planned_insertions_cover_every_kind_and_both_orientations():
    targets = [target("ISA", 800, 9), target("ISB", 1200, 0), target("ISC", 2500, 8)]
    insertions = synth.plan_insertions(many_genes(), targets, forbidden=[], seed=1)

    assert {i.kind for i in insertions} == {kind.name for kind in synth.KINDS}
    assert {i.strand for i in insertions} == {"+", "-"}
    assert len({i.target.name for i in insertions}) == 3


def test_edge_cases_are_about_a_sixth_of_the_insertions():
    targets = [target("ISA", 800, 9), target("ISB", 1200, 0)]
    insertions = synth.plan_insertions(many_genes(), targets, forbidden=[], seed=1)

    edge = sum(i.kind in synth.EDGE_KINDS for i in insertions)
    assert 0.1 <= edge / len(insertions) <= 0.2


def test_the_same_seed_plans_the_same_insertions():
    targets = [target("ISA", 800, 9), target("ISB", 1200, 0)]
    all_genes = many_genes()

    first = synth.plan_insertions(all_genes, targets, forbidden=[], seed=7)
    second = synth.plan_insertions(all_genes, targets, forbidden=[], seed=7)
    other = synth.plan_insertions(all_genes, targets, forbidden=[], seed=8)

    assert first == second
    assert first != other


def test_insertions_are_named_per_is_in_genome_order():
    targets = [target("ISA", 800, 9), target("ISB", 1200, 0)]
    insertions = synth.plan_insertions(many_genes(), targets, forbidden=[], seed=3)

    by_name = {}
    for i in sorted(insertions, key=lambda i: i.point):
        by_name.setdefault(i.target.name, []).append(i.copy_name)
    for name, copies in by_name.items():
        assert copies == [f"{name}_{n}" for n in range(1, len(copies) + 1)]


def test_the_pieces_of_a_disrupted_gene_rebuild_its_coding_sequence():
    """The two pieces hold the whole CDS, with the duplicated target site in both of them."""
    reference = "".join("ACGT"[(i * 7) % 4] for i in range(3000))
    all_genes = genes(gene("g1", 1000, 2000))
    ins = synth.Insertion("ISX_1", synth.Target("ISX", "ISX_fam_group", "A" * 100, 4), "+", 1500, "mid_gene", ("g1",))
    built = synth.build_genome(reference, [ins])
    rows = synth.build_truth([ins], all_genes, synth.Liftover([ins]), REPLICON)
    piece = lambda name: next(built[r["cds_start"]:r["cds_end"]] for r in rows if r["piece"] == name)

    assert piece("5prime") + piece("3prime") == reference[1000:1504] + reference[1500:2000]


def test_the_same_seed_writes_byte_identical_outputs(tmp_path):
    reference = "".join("ACGT"[(i * 7) % 4] for i in range(800_000))
    all_genes = many_genes()
    targets = [target("ISA", 800, 9), target("ISB", 1200, 0), target("ISC", 2500, 8)]
    build = lambda name: synth.write_outputs(tmp_path / name, "synth", REPLICON, reference, all_genes, targets,
                                             forbidden=[], seed=5)

    build("first")
    build("second")

    written = sorted(p.name for p in (tmp_path / "first").iterdir())
    assert written == ["synth.fasta", "synth_effect_truth.tsv", "synth_insertions.bed", "synth_manifest.tsv"]
    for name in written:
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()


def test_a_gene_ending_where_an_insertion_begins_keeps_its_end_before_the_is():
    """Its last base lies before the insertion, so the gene must not be carried across the IS (a half-open end)."""
    ins = insertion(point=2000, tsd=0, length=100, kind="convergent_pair")
    lift = synth.Liftover([ins])

    assert lift.end(2000) == 2000 == lift.span(ins)[0]


def test_a_flank_that_stops_at_the_insertion_point_is_not_dragged_over_the_is():
    convergent = genes(gene("g1", 1000, 2000, "+"), gene("g2", 2020, 3000, "-"))
    rows = one_insertion_truth(2000, convergent, tsd=0, kind="convergent_pair")

    assert [(r["locus_tag"], r["cds_end"], r["distance_bp"], r["effect"]) for r in rows] == [
        ("g1", 2000, 0, "none"), ("g2", 3100, 20, "none")]
