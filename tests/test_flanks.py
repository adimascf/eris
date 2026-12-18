import pytest
from contig_genes import contig_genes, index_of

from eris.constants import Context, Effect, Orientation, Strand
from eris.flanks import Branch, BudgetRule, FlankSearch, HubBranches, TargetSpan
from eris.graph import AssemblyGraph, Edge, circular_contigs
from eris.locus_ends import Ends
from eris.relation import StartSite

PER_BRANCH, SHARED = BudgetRule.PER_BRANCH, BudgetRule.SHARED
F, R = Strand.FORWARD, Strand.REVERSE


def _search(lengths, edges, genes, budget=1, rule=SHARED, max_distance=None, overlap_gene_fraction=None,
            start_sites=None):
    """
    genes: contig -> [(start, end)] of its genes on '+', or [(start, end, strand)], in start order. Circular contigs
        are found from `edges`.
    start_sites: contig -> each of its genes' start site (see contig_genes).
    """
    graph = AssemblyGraph(edges, lengths, circular_contigs(edges))
    return FlankSearch(graph, contig_genes(genes, start_sites), budget, max_distance, rule, overlap_gene_fraction)


def _ends(*pieces, branches=None):
    """The ends of a target in `pieces`, in path order: a local target is one piece, a stitched one runs on from its
    first piece to its last."""
    return Ends(pieces[0], pieces[-1], pieces, branches)


def _found(candidates):
    """(contig, gene index, gap, hops) of each candidate, in order."""
    return [(c.gene.contig, index_of(c.gene), c.relation.distance_bp, c.hops) for c in candidates]


def _contexts(candidates):
    return [(c.gene.contig, c.relation.context, c.relation.distance_bp) for c in candidates]


def test_a_target_span_needs_a_strand():
    with pytest.raises(ValueError, match="strand"):
        _search({"ctgA": 1000}, [], {}).search(_ends(TargetSpan("ctgA", 100, 200, Strand.UNSTRANDED)))


# The target's own contig (hop 0) -------------------------------------------------------------------------------------
def test_hop_0_flanks_come_nearest_first_up_to_the_budget():
    search = _search({"ctgA": 5000}, [], {"ctgA": [(100, 200), (300, 400), (1500, 1600), (1700, 1800)]}, budget=2)

    flanks = search.search(_ends(TargetSpan("ctgA", 1000, 1200, F)))

    assert _found(flanks.upstream) == [("ctgA", 1, 600, 0), ("ctgA", 0, 800, 0)]
    assert _found(flanks.downstream) == [("ctgA", 2, 300, 0), ("ctgA", 3, 500, 0)]


def test_a_target_read_backwards_has_its_upstream_past_its_end():
    search = _search({"ctgA": 5000}, [], {"ctgA": [(300, 400), (1500, 1600)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 1000, 1200, R)))

    assert _found(flanks.upstream) == [("ctgA", 1, 300, 0)]
    assert _found(flanks.downstream) == [("ctgA", 0, 600, 0)]


@pytest.mark.parametrize("strand", [F, R])
def test_hop_0_flanks_take_their_context_from_interval_relate(strand):
    search = _search({"ctgA": 5000}, [], {"ctgA": [(300, 400), (1500, 1600)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 1000, 1200, strand)))

    assert [c.relation.context for c in flanks.upstream + flanks.downstream] == [Context.UPSTREAM,
                                                                                 Context.DOWNSTREAM]


@pytest.mark.parametrize("strand", [F, R])
def test_a_hop_0_gene_over_the_whole_target_is_a_flank_upstream_only(strand):
    # It sticks out of both ends, so it is reported once (#109); it nests the gene from 200 to 300, which leaves the
    # gene ends unsorted, yet both are found nearest first
    search = _search({"ctgA": 5000}, [], {"ctgA": [(100, 900), (200, 300), (700, 800)]}, budget=2)

    flanks = search.search(_ends(TargetSpan("ctgA", 500, 600, strand)))

    past = (Context.UPSTREAM, 200) if strand == F else (Context.UPSTREAM, 100)
    assert _contexts(flanks.upstream) == [("ctgA", Context.OVERLAPPING, 0), ("ctgA", *past)]
    assert _contexts(flanks.downstream) == [("ctgA", Context.DOWNSTREAM, 100 if strand == F else 200)]


def test_a_hop_0_gene_over_the_whole_target_is_a_flank_downstream_when_the_upstream_budget_is_used_up():
    # The gene from 350 to 450 also crosses the start at 0 bp and lies nearer along the walk, so it takes upstream's
    # one slot; the gene from 300 to 700 is then reported downstream, not lost (#109)
    search = _search({"ctgA": 5000}, [], {"ctgA": [(300, 700), (350, 450)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 400, 600, F)))

    assert [(index_of(c.gene), c.relation.context) for c in flanks.upstream + flanks.downstream] == [
        (1, Context.OVERLAPPING_START), (0, Context.OVERLAPPING)]


@pytest.mark.parametrize("strand, side, context", [(F, "upstream", Context.OVERLAPPING_START),
                                                   (F, "downstream", Context.OVERLAPPING_END),
                                                   (R, "downstream", Context.OVERLAPPING_END),
                                                   (R, "upstream", Context.OVERLAPPING_START)])
def test_a_hop_0_gene_crossing_a_target_end_is_the_nearest_flank_on_the_side_it_sticks_out_of(strand, side, context):
    # The gene from 450 to 550 crosses the start at 500, the gene from 950 to 1050 the end at 1000 (#109)
    search = _search({"ctgA": 5000}, [], {"ctgA": [(100, 200), (450, 550), (950, 1050), (1300, 1400)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 500, 1000, strand)))

    crossing = 1 if (strand == F) == (side == "upstream") else 2
    assert [(index_of(c.gene), c.relation.context, c.relation.distance_bp) for c in getattr(flanks, side)] == [
        (crossing, context, 0)]


@pytest.mark.parametrize("beyond, inside", [(0, False), (40, True)])
def test_a_hop_0_crossing_gene_counts_the_target_run_on_past_the_contig_end_as_inside_it(beyond, inside):
    # The gene from 5 to 60 has 30 of its 55 bp in the span from 30, and 25 more in the 40 bp the target runs on past
    # the contig start, as the passenger sweep counts them (#109): then it is a piece of the target, not a flank
    search = _search({"ctgA": 5000}, [], {"ctgA": [(5, 60)]}, overlap_gene_fraction=0.9)

    flanks = search.search(_ends(TargetSpan("ctgA", 30, 330, F, beyond_upstream=beyond)))

    assert _contexts(flanks.upstream) == ([] if inside else [("ctgA", Context.OVERLAPPING_START, 0)])


@pytest.mark.parametrize("limit, reported", [(499, False), (500, True)])
@pytest.mark.parametrize("gene, side", [((1500, 1800), "downstream"), ((100, 300), "upstream")])
def test_a_flank_on_the_targets_own_contig_is_reported_only_within_the_max_flank_distance(limit, reported, gene, side):
    # The gene is 500 bp from the target on either side
    search = _search({"ctgA": 10000}, [], {"ctgA": [gene]}, max_distance=limit)

    flanks = search.search(_ends(TargetSpan("ctgA", 800, 1000, F)))

    assert _found(getattr(flanks, side)) == ([("ctgA", 0, 500, 0)] if reported else [])


def test_upstream_hop_0_finds_every_gene_nearest_first_when_overlapping_genes_leave_ends_unsorted():
    # Sorted by start, the gene ends run 300, 1100, 400: gene 1 crosses the target start, then gene 2 and gene 0
    # follow by their gap to it (#109)
    search = _search({"ctgA": 5000}, [], {"ctgA": [(100, 300), (200, 1100), (350, 400)]}, budget=3)

    flanks = search.search(_ends(TargetSpan("ctgA", 1000, 1200, F)))

    assert _found(flanks.upstream) == [("ctgA", 1, 0, 0), ("ctgA", 2, 600, 0), ("ctgA", 0, 700, 0)]


def test_quirk_a_hop_0_gap_is_measured_from_the_target_span_not_where_the_target_ends():
    # The target runs 200 bp on past its span's end at 995, onto ctgB, yet the gene at 997 is 2 bp away
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F, overlap=100)],
                     {"ctgA": [(997, 1000)], "ctgB": [(500, 800)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 695, 995, F, beyond_downstream=200)))

    assert _found(flanks.downstream) == [("ctgA", 0, 2, 0)]


@pytest.mark.parametrize("strand, side, junction, context", [
    # The first piece of a stitched target is searched upstream, and runs on into the next piece downstream
    (F, "upstream", "downstream_junction", Context.OVERLAPPING_START),
    # The last piece is searched downstream, and runs on from the previous piece upstream
    (R, "downstream", "upstream_junction", Context.OVERLAPPING_END),
])
def test_a_hop_0_flank_is_not_judged_against_a_stitched_pieces_junction(strand, side, junction, context):
    # The gene from 600 to 980 crosses the outer end and the junction at 950, which is no target end (#101)
    search = _search({"ctgA": 1000}, [], {"ctgA": [(600, 980)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 700, 950, strand, **{junction: True})))

    assert [(c.relation.context, c.relation.effect) for c in getattr(flanks, side)] == [(context, Effect.DISRUPTED)]


# Across the graph ----------------------------------------------------------------------------------------------------
def test_downstream_flank_across_a_link_counts_the_overlap_once():
    # 'ctgA+ -> ctgB+' share 100 bp, so ctgB starts at ctgA's 900 and its gene at 300 sits at 1200 in the joined
    # sequence
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F, overlap=100)], {"ctgB": [(300, 600)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 800, 1000, F)))

    assert _found(flanks.downstream) == [("ctgB", 0, 200, 1)]


def test_upstream_flank_across_a_link_entered_backwards_counts_the_overlap_once():
    # 'ctgB+ -> ctgA+' share 100 bp; walking upstream leaves ctgA by its start and reads ctgB on '-'. ctgA starts at
    # ctgB's 900, so the gene ending at 600 on ctgB is 300 bp before the target at ctgA's start
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgB", F, "ctgA", F, overlap=100)], {"ctgB": [(300, 600)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 0, 200, F)))

    assert _found(flanks.upstream) == [("ctgB", 0, 300, 1)]


@pytest.mark.parametrize("target", [F, R])
@pytest.mark.parametrize("side, entry, orientation", [
    # Downstream the walk reads the target on '+': a '+' gene on ctgB is on its strand when ctgB is entered on '+'
    ("downstream", F, Orientation.SAME),
    ("downstream", R, Orientation.OPPOSITE),
    # Upstream the walk reads the target on '-', so the same gene is on its strand only when ctgB is entered on '-'
    ("upstream", F, Orientation.OPPOSITE),
    ("upstream", R, Orientation.SAME),
])
def test_a_flank_across_a_link_is_oriented_against_the_target_as_the_walk_reads_it(target, side, entry, orientation):
    # The walk leaves ctgA on '+' (by its end) when it runs along ctgA, i.e. downstream of a '+' target or upstream of
    # a '-' one, and on '-' (by its start) otherwise. It does not depend on which strand ctgA's target is on (#129)
    exit_strand = F if (side == "downstream") == (target == F) else R
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", exit_strand, "ctgB", entry)], {"ctgB": [(300, 600)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 400, 600, target)))

    assert [(c.gene.contig, c.hops, c.relation.orientation) for c in getattr(flanks, side)] == [
        ("ctgB", 1, orientation)]


def test_flank_two_links_away_counts_each_overlap_once():
    # 'ctgA+ -> ctgB+ -> ctgC+' share 100 and 50 bp; ctgB carries no gene. ctgB starts at ctgA's 900 and ctgC at
    # 900 + 500 - 50 = 1350, so ctgC's gene at 200 sits at 1550, 550 bp past the target's end
    search = _search({"ctgA": 1000, "ctgB": 500, "ctgC": 1000},
                     [Edge("ctgA", F, "ctgB", F, overlap=100), Edge("ctgB", F, "ctgC", F, overlap=50)],
                     {"ctgC": [(200, 400)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 800, 1000, F)))

    assert _found(flanks.downstream) == [("ctgC", 0, 550, 2)]


@pytest.mark.parametrize("strand, side, context", [
    # A '+' target ends at ctgA's end; downstream is across the link
    (F, "downstream", Context.OVERLAPPING_END),
    # A '-' target reads ctgA backwards, so the link past ctgA's end is upstream of it
    (R, "upstream", Context.OVERLAPPING_START),
])
def test_a_gene_on_the_next_contig_that_runs_back_into_the_target_end_overlaps_it(strand, side, context):
    # 'ctgA+ -> ctgB+' share 100 bp, so ctgB's gene at 30 sits at ctgA's 930, 70 bp inside the target ending at 1000
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F, overlap=100)], {"ctgB": [(30, 600)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 800, 1000, strand)))

    assert _contexts(getattr(flanks, side)) == [("ctgB", context, 0)]


@pytest.mark.parametrize("strand, side, context", [
    (F, "upstream", Context.OVERLAPPING_START),
    (R, "downstream", Context.OVERLAPPING_END),
])
def test_a_gene_on_the_previous_contig_that_runs_into_the_target_start_overlaps_it(strand, side, context):
    # 'ctgB+ -> ctgA+' share 100 bp, so ctgA starts at ctgB's 900 and ctgB's gene ending at 970 runs 70 bp into it
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgB", F, "ctgA", F, overlap=100)], {"ctgB": [(300, 970)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 0, 200, strand)))

    assert _contexts(getattr(flanks, side)) == [("ctgB", context, 0)]


@pytest.mark.parametrize("strand, side, beyond", [(F, "downstream", "beyond_downstream"),
                                                  (R, "upstream", "beyond_upstream")])
def test_a_flank_across_a_link_is_measured_from_where_the_target_ends_past_the_contig_end(strand, side, beyond):
    # ctgB starts at ctgA's 900, so its gene at 500 sits at 1400, 405 bp past the span's end at 995: 205 bp past the
    # target's end 200 bp further on
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F, overlap=100)], {"ctgB": [(500, 800)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 695, 995, strand, **{beyond: 200})))

    assert _found(getattr(flanks, side)) == [("ctgB", 0, 205, 1)]


@pytest.mark.parametrize("strand, side, beyond", [(F, "downstream", "beyond_downstream"),
                                                  (R, "upstream", "beyond_upstream")])
def test_a_gene_wholly_inside_the_target_past_the_contig_end_is_not_a_flank_and_uses_no_budget(strand, side, beyond):
    # ctgB starts at ctgA's 900 and the target ends 200 bp past the span's end at 995, at ctgB's 295: the gene from 50
    # to 250 lies wholly inside it, a piece of the target, so the next gene outward takes the one budget slot (#100)
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F, overlap=100)],
                     {"ctgB": [(50, 250), (500, 800)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 695, 995, strand, **{beyond: 200})))

    assert _found(getattr(flanks, side)) == [("ctgB", 1, 205, 1)]


@pytest.mark.parametrize("strand, side, beyond, context", [
    (F, "downstream", "beyond_downstream", Context.OVERLAPPING_END),
    (R, "upstream", "beyond_upstream", Context.OVERLAPPING_START),
])
def test_a_gene_starting_inside_the_target_past_the_contig_end_and_ending_outside_overlaps_it(strand, side, beyond,
                                                                                               context):
    # The target ends at ctgB's 295, so the gene from 250 to 600 crosses its end
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F, overlap=100)], {"ctgB": [(250, 600)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 695, 995, strand, **{beyond: 200})))

    assert _contexts(getattr(flanks, side)) == [("ctgB", context, 0)]


def test_a_gene_wholly_inside_the_target_is_not_claimed_so_the_other_side_still_reports_it():
    # 'ctgB+ -> ctgA+' and 'ctgA+ -> ctgB+' share 100 bp. Upstream, searched first, ctgA starts at ctgB's 900, so
    # ctgB's gene from 920 to 980 lies wholly in the overlap, inside the target starting at ctgA's 0. Downstream, ctgB
    # starts at ctgA's 900, where the target ends, so the same gene sits 920 bp past it
    edges = [Edge("ctgA", F, "ctgB", F, overlap=100), Edge("ctgB", F, "ctgA", F, overlap=100)]
    search = _search({"ctgA": 1000, "ctgB": 1000}, edges, {"ctgB": [(920, 980)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 0, 900, F)))

    assert _found(flanks.upstream) == []
    assert _found(flanks.downstream) == [("ctgB", 0, 920, 1)]


@pytest.mark.parametrize("rule", [SHARED, PER_BRANCH])
@pytest.mark.parametrize("limit, reported", [(549, False), (550, True)])
def test_a_flank_across_links_is_reported_only_within_the_max_flank_distance(rule, limit, reported):
    # ctgB carries no gene, so the budget alone does not stop the walk; ctgC's gene is 550 bp past the target's end
    search = _search({"ctgA": 1000, "ctgB": 500, "ctgC": 1000},
                     [Edge("ctgA", F, "ctgB", F, overlap=100), Edge("ctgB", F, "ctgC", F, overlap=50)],
                     {"ctgC": [(200, 400)]}, rule=rule, max_distance=limit)

    flanks = search.search(_ends(TargetSpan("ctgA", 800, 1000, F)))

    assert _found(flanks.downstream) == ([("ctgC", 0, 550, 2)] if reported else [])


@pytest.mark.parametrize("limit, reported", [(299, False), (300, True)])
def test_an_upstream_flank_across_a_link_entered_backwards_is_reported_only_within_the_max_flank_distance(
        limit, reported):
    # 'ctgB+ -> ctgA+' share 100 bp, so the gene ending at 600 on ctgB is 300 bp before the target at ctgA's start
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgB", F, "ctgA", F, overlap=100)], {"ctgB": [(300, 600)]},
                     max_distance=limit)

    flanks = search.search(_ends(TargetSpan("ctgA", 0, 200, F)))

    assert _found(flanks.upstream) == ([("ctgB", 0, 300, 1)] if reported else [])


def test_a_gene_beyond_the_max_flank_distance_does_not_use_up_the_flank_budget():
    # Two links leave ctgA: the gene on ctgFar is beyond the limit, so the one on ctgNear still gets reported
    search = _search({"ctgA": 1000, "ctgFar": 5000, "ctgNear": 1000},
                     [Edge("ctgA", F, "ctgFar", F), Edge("ctgA", F, "ctgNear", F)],
                     {"ctgFar": [(4000, 4300)], "ctgNear": [(100, 400)]}, max_distance=1000)

    flanks = search.search(_ends(TargetSpan("ctgA", 800, 1000, F)))

    assert _found(flanks.downstream) == [("ctgNear", 0, 100, 1)]


def test_quirk_a_link_past_the_max_flank_distance_is_not_marked_visited():
    # ctgX is reached first through the long ctgP, past the limit, then through the short ctgQ, within it
    search = _search({"ctgA": 1000, "ctgP": 5000, "ctgQ": 100, "ctgX": 1000},
                     [Edge("ctgA", F, "ctgP", F), Edge("ctgA", F, "ctgQ", F),
                      Edge("ctgP", F, "ctgX", F), Edge("ctgQ", F, "ctgX", F)],
                     {"ctgX": [(100, 400)]}, max_distance=1000)

    flanks = search.search(_ends(TargetSpan("ctgA", 800, 1000, F)))

    assert _found(flanks.downstream) == [("ctgX", 0, 200, 2)]


# The flank budget ----------------------------------------------------------------------------------------------------
def _collapsed_repeat(rule):
    """An IS contig whose two ends each link to three flanking contigs, one per copy, with three genes on each."""
    lengths = {"is": 1000, **{f"{side}{i}": 3000 for side in "ud" for i in range(3)}}
    edges = [Edge(f"u{i}", F, "is", F) for i in range(3)] + [Edge("is", F, f"d{i}", F) for i in range(3)]
    genes = {ctg: [(0, 900), (1000, 1900), (2000, 2900)] for ctg in lengths if ctg != "is"}
    return _search(lengths, edges, genes, rule=rule).search(_ends(TargetSpan("is", 0, 1000, F)))


def test_per_branch_gives_each_copy_of_a_collapsed_repeat_its_own_flank_budget():
    flanks = _collapsed_repeat(PER_BRANCH)

    # Downstream reads each copy's first gene; upstream walks the links backwards, so reads each copy's last gene
    assert [(c.gene.contig, index_of(c.gene)) for c in flanks.downstream] == [("d0", 0), ("d1", 0), ("d2", 0)]
    assert [(c.gene.contig, index_of(c.gene)) for c in flanks.upstream] == [("u0", 2), ("u1", 2), ("u2", 2)]


def test_shared_spends_one_flank_budget_across_branches():
    flanks = _collapsed_repeat(SHARED)

    assert [(c.gene.contig, index_of(c.gene)) for c in flanks.downstream] == [("d0", 0)]
    assert [(c.gene.contig, index_of(c.gene)) for c in flanks.upstream] == [("u0", 2)]


def _siblings_and_a_child(rule):
    """ctgP and ctgQ both leave ctgA, and ctgR leaves ctgP; ctgQ has two genes, the others one."""
    search = _search({c: 1000 for c in ("ctgA", "ctgP", "ctgQ", "ctgR")},
                     [Edge("ctgA", F, "ctgP", F), Edge("ctgA", F, "ctgQ", F), Edge("ctgP", F, "ctgR", F)],
                     {"ctgP": [(100, 200)], "ctgQ": [(100, 200), (300, 400)], "ctgR": [(100, 200)]},
                     budget=2, rule=rule)
    flanks = search.search(_ends(TargetSpan("ctgA", 800, 1000, F)))
    return [(c.gene.contig, index_of(c.gene), c.hops) for c in flanks.downstream]


def test_shared_siblings_draw_down_one_budget_and_children_inherit_what_their_parent_left():
    # ctgP, visited first, takes one slot, so ctgQ gets only the first of its two genes; ctgR, past ctgP, still gets
    # the slot ctgP left when it was visited, as each contig queued carries the budget left at the time
    assert _siblings_and_a_child(SHARED) == [("ctgP", 0, 1), ("ctgQ", 0, 1), ("ctgR", 0, 2)]


def test_per_branch_resets_the_budget_for_every_link():
    assert _siblings_and_a_child(PER_BRANCH) == [("ctgP", 0, 1), ("ctgQ", 0, 1), ("ctgQ", 1, 1), ("ctgR", 0, 2)]


def test_a_gene_left_on_the_targets_own_contig_spends_the_budget_before_the_graph_walk():
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F)],
                     {"ctgA": [(900, 950)], "ctgB": [(100, 200)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 600, 800, F)))

    assert _found(flanks.downstream) == [("ctgA", 0, 100, 0)]


# Claimed genes (#54) -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rule", [SHARED, PER_BRANCH])
def test_a_gene_two_branches_of_one_locus_reach_is_reported_once(rule):
    # 'ctgA+ -> ctgB+' and 'ctgA+ -> ctgB-' enter ctgB on both strands, and both reach its one gene
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F), Edge("ctgA", F, "ctgB", R)],
                     {"ctgB": [(300, 600)]}, rule=rule)

    flanks = search.search(_ends(TargetSpan("ctgA", 800, 1000, F)))

    assert [(c.gene.contig, index_of(c.gene)) for c in flanks.downstream] == [("ctgB", 0)]


def test_two_loci_whose_walks_reach_the_same_gene_both_report_it():
    # 'ctgA+ -> ctgC+' and 'ctgB+ -> ctgC+': each target runs off its contig's end into ctgC
    search = _search({"ctgA": 1000, "ctgB": 1000, "ctgC": 1000},
                     [Edge("ctgA", F, "ctgC", F), Edge("ctgB", F, "ctgC", F)], {"ctgC": [(300, 600)]})

    for contig in ("ctgA", "ctgB", "ctgA"):
        assert _found(search.search(_ends(TargetSpan(contig, 800, 1000, F))).downstream) == [("ctgC", 0, 300, 1)]


def test_quirk_a_claimed_gene_still_takes_a_slot_of_the_flank_budget():
    # ctgB's start links to both ends of ctgA, so both sides' walks enter ctgB on '+'. Upstream, searched first, claims
    # gene 0; downstream cuts ctgB's genes to its budget of 1 before skipping the claimed one, so never reaches gene 1
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F), Edge("ctgB", R, "ctgA", F)],
                     {"ctgB": [(100, 200), (300, 400)]})

    flanks = search.search(_ends(TargetSpan("ctgA", 400, 600, F)))

    assert _found(flanks.upstream) == [("ctgB", 0, 500, 1)]
    assert flanks.downstream == []


# Circular contigs ----------------------------------------------------------------------------------------------------
def _circle(length, genes, overlap=0, **search_args):
    """One circular contig 'chrom', closed by a self-link, carrying genes on '+'."""
    return _search({"chrom": length}, [Edge("chrom", F, "chrom", F, overlap=overlap)], {"chrom": genes}, **search_args)


def test_a_gene_just_past_the_origin_flanks_a_target_at_the_end_of_a_circular_contig():
    flanks = _circle(10000, [(300, 600), (5000, 5500)]).search(_ends(TargetSpan("chrom", 9800, 10000, F)))

    assert _found(flanks.downstream) == [("chrom", 0, 300, 1)]
    assert _found(flanks.upstream) == [("chrom", 1, 4300, 0)]


def test_a_gene_just_before_the_origin_flanks_a_target_at_the_start_of_a_circular_contig():
    flanks = _circle(10000, [(300, 600), (5000, 5500)]).search(_ends(TargetSpan("chrom", 0, 200, F)))

    assert _found(flanks.upstream) == [("chrom", 1, 4500, 1)]
    assert _found(flanks.downstream) == [("chrom", 0, 100, 0)]


@pytest.mark.parametrize("limit, reported", [(299, False), (300, True)])
def test_a_flank_across_the_origin_is_reported_only_within_the_max_flank_distance(limit, reported):
    search = _circle(10000, [(300, 600), (5000, 5500)], max_distance=limit)

    flanks = search.search(_ends(TargetSpan("chrom", 9800, 10000, F)))

    assert _found(flanks.downstream) == ([("chrom", 0, 300, 1)] if reported else [])


def test_a_flank_across_the_origin_counts_the_self_link_overlap_once():
    # The contig's last 100 bp repeat its first 100 bp, so the gene at 300 sits 200 bp past the contig's end
    flanks = _circle(10000, [(300, 600), (5000, 5500)], overlap=100).search(_ends(TargetSpan("chrom", 9800, 10000, F)))

    assert _found(flanks.downstream) == [("chrom", 0, 200, 1)]


def test_a_walk_across_the_origin_stops_before_the_target_it_started_from():
    # The only gene carries the target, so it is a hop-0 flank crossing both its ends, reported upstream only (#109),
    # and going round the circle finds it on neither side again
    flanks = _circle(3000, [(1000, 2000)], budget=3).search(_ends(TargetSpan("chrom", 1200, 1500, F)))

    assert _found(flanks.upstream) == [("chrom", 0, 0, 0)]
    assert flanks.downstream == []


def test_quirk_a_hop_0_gene_is_never_claimed_so_flanks_both_sides_of_a_small_circle():
    flanks = _circle(3000, [(2000, 2500)]).search(_ends(TargetSpan("chrom", 500, 700, F)))

    assert _found(flanks.downstream) == [("chrom", 0, 1300, 0)]
    assert _found(flanks.upstream) == [("chrom", 0, 1000, 1)]


def test_quirk_a_gene_reached_back_across_the_origin_is_claimed_even_when_dropped():
    # The target is on '-', so upstream, searched first, reads chrom forwards: it finds both genes at hop 0, then wraps
    # round and charges gene 0 to its last budget slot before dropping it, as it lies past the target. Downstream,
    # wrapping the other way, then skips gene 0 as claimed
    flanks = _circle(10000, [(1000, 1500), (3000, 3500)], budget=3).search(_ends(TargetSpan("chrom", 500, 700, R)))

    assert _found(flanks.upstream) == [("chrom", 0, 300, 0), ("chrom", 1, 2300, 0)]
    assert _found(flanks.downstream) == [("chrom", 1, 7000, 1)]


def test_a_self_link_beside_other_links_is_not_walked_as_an_origin():
    # 'rep' is a collapsed tandem repeat: its self-link is not a way back to its own start
    search = _search({"rep": 2000, "ctgA": 5000}, [Edge("rep", F, "rep", F), Edge("ctgA", F, "rep", F)],
                     {"rep": [(100, 400)]})

    flanks = search.search(_ends(TargetSpan("rep", 1800, 2000, F)))

    assert flanks.downstream == []


# Repeat hubs (#56) ---------------------------------------------------------------------------------------------------
_HUB_LENGTHS = {"hub": 1000, "a1": 5000, "a2": 5000, "b1": 1000, "b2": 1000, "b3": 1000}
# a1 -> hub -> b1 is the stitched locus; a2 also links into the hub, and b2 (sharing 100 bp) and b3 (entered
# backwards) also leave it
_HUB_EDGES = [Edge("a1", F, "hub", F), Edge("a2", F, "hub", F), Edge("hub", F, "b1", F),
              Edge("hub", F, "b2", F, overlap=100), Edge("hub", F, "b3", R)]
_HUB_GENES = {"a1": [(4000, 4500)], "a2": [(4200, 4600)], "b1": [(500, 800)], "b2": [(300, 600)], "b3": [(600, 750)]}
_FIRST, _LAST = TargetSpan("a1", 4700, 5000, F), TargetSpan("b1", 0, 300, F)


def _branches(carried=0, blocked=frozenset()):
    return HubBranches(upstream=(Branch(Edge("hub", R, "a2", R)),),
                       downstream=(Branch(Edge("hub", F, "b2", F, overlap=100), carried),
                                   Branch(Edge("hub", F, "b3", R))),
                       blocked=blocked)


def test_each_hub_branch_is_walked_from_the_hubs_edge_with_the_full_budget_after_the_locus_own_ends():
    # b2's gene at 300 is 200 bp past the 100 bp it shares with the hub; b3, read backwards, starts with its gene ending
    # at 750, 250 bp in. Upstream, a2's gene ends 400 bp before the hub
    search = _search(_HUB_LENGTHS, _HUB_EDGES, _HUB_GENES, rule=PER_BRANCH)

    flanks = search.search(_ends(_FIRST, _LAST, branches=_branches()))

    assert _found(flanks.downstream) == [("b1", 0, 200, 0), ("b2", 0, 200, 1), ("b3", 0, 250, 1)]
    assert _found(flanks.upstream) == [("a1", 0, 200, 0), ("a2", 0, 400, 1)]


def test_a_hub_branch_is_measured_from_where_the_target_its_copy_carries_onto_it_ends():
    search = _search(_HUB_LENGTHS, _HUB_EDGES, _HUB_GENES, rule=PER_BRANCH)

    flanks = search.search(_ends(_FIRST, _LAST, branches=_branches(carried=100)))

    assert ("b2", 0, 100, 1) in _found(flanks.downstream)


def test_a_gene_wholly_inside_the_target_a_hub_branch_carries_is_not_a_flank_and_uses_no_budget():
    # b2 starts 100 bp back inside the hub and its copy carries the target 300 bp further, so the target ends at b2's
    # 400; b3, read backwards with 200 bp carried, has the target end at its 800. Each branch's first gene lies wholly
    # inside the target, so its next gene outward takes the branch's budget slot (#100)
    genes = {**_HUB_GENES, "b2": [(50, 350), (500, 800)], "b3": [(600, 750), (850, 950)]}
    search = _search(_HUB_LENGTHS, _HUB_EDGES, genes, rule=PER_BRANCH)
    branches = HubBranches(downstream=(Branch(Edge("hub", F, "b2", F, overlap=100), 300),
                                       Branch(Edge("hub", F, "b3", R), 200)))

    flanks = search.search(_ends(_FIRST, _LAST, branches=branches))

    assert _found(flanks.downstream) == [("b1", 0, 200, 0), ("b2", 1, 100, 1), ("b3", 0, 50, 1)]


def test_a_search_never_enters_a_blocked_contig():
    search = _search(_HUB_LENGTHS, _HUB_EDGES, _HUB_GENES, rule=PER_BRANCH)

    flanks = search.search(_ends(_FIRST, _LAST, branches=_branches(blocked=frozenset({"b2", "a2"}))))

    assert _found(flanks.downstream) == [("b1", 0, 200, 0), ("b3", 0, 250, 1)]
    assert _found(flanks.upstream) == [("a1", 0, 200, 0)]


def test_without_a_hub_a_stitched_locus_is_searched_only_from_its_ends():
    search = _search(_HUB_LENGTHS, _HUB_EDGES, _HUB_GENES)

    flanks = search.search(_ends(_FIRST, _LAST))

    assert _found(flanks.downstream) == [("b1", 0, 200, 0)]
    assert _found(flanks.upstream) == [("a1", 0, 200, 0)]


# A middle branch's target-covered first contig (#62) -----------------------------------------------------------------
def _middle_branch_search(stub_genes, targets, stub_strand=F, budget=1):
    """The hub's middle contig 'mid' leaves by a 100 bp overlap into the 1 kb 'stub', which leads on into 'next'."""
    lengths = _HUB_LENGTHS | {"mid": 500, "stub": 1000, "next": 1000}
    edges = _HUB_EDGES + [Edge("mid", F, "stub", stub_strand, overlap=100), Edge("stub", stub_strand, "next", F)]
    search = _search(lengths, edges, {"stub": stub_genes, "next": [(0, 100)]}, budget=budget, rule=PER_BRANCH)
    branch = Branch(Edge("mid", F, "stub", stub_strand, overlap=100), targets=targets)
    return search.search(_ends(_FIRST, _LAST, branches=HubBranches(downstream=(branch,)))).downstream


def _stub_found(candidates):
    return [(c.gene.contig, index_of(c.gene), c.relation.distance_bp) for c in candidates if c.gene.contig != "b1"]


def test_a_gene_inside_a_target_on_a_middle_branchs_first_contig_is_skipped_without_using_the_budget():
    # The gene at 100-300 lies inside the target at 0-500; the one at 450-700 sticks out of it, 50 of 250 bp inside
    flanks = _middle_branch_search([(100, 300), (450, 700)], targets=((0, 500),))

    assert _stub_found(flanks) == [("stub", 1, 350)]


def test_a_gene_half_inside_a_target_on_a_middle_branchs_first_contig_is_skipped():
    # The gene at 400-600 has 100 of its 200 bp inside the target at 0-500
    flanks = _middle_branch_search([(400, 600), (700, 800)], targets=((0, 500),))

    assert _stub_found(flanks) == [("stub", 1, 600)]


def test_without_targets_a_middle_branchs_first_contig_reports_its_nearest_gene():
    flanks = _middle_branch_search([(100, 300), (450, 700)], targets=())

    assert _stub_found(flanks) == [("stub", 0, 0)]


def test_a_middle_branch_entered_backwards_reads_its_targets_along_the_walk():
    # Read from the stub's end, the gene at 700-900 starts 100 bp in, inside the target's first 500 bp
    flanks = _middle_branch_search([(100, 300), (700, 900)], targets=((0, 500),), stub_strand=R)

    assert _stub_found(flanks) == [("stub", 0, 600)]


def test_a_target_is_skipped_only_on_a_middle_branchs_first_contig():
    # 'next' starts 1 kb along the walk: its gene at 0-100 lies within 0-500 only in its own coordinates
    flanks = _middle_branch_search([(450, 700)], targets=((0, 500),), budget=2)

    assert _stub_found(flanks) == [("stub", 0, 350), ("next", 0, 900)]


# --overlap-gene-fraction: a gene mostly inside the target is a piece of it, not a flank (#102) ------------------------
@pytest.mark.parametrize("strand, side", [(F, "downstream"), (R, "upstream")])
def test_a_gene_across_a_link_at_least_the_overlap_gene_fraction_inside_the_target_is_skipped_without_using_the_budget(
        strand, side):
    # ctgB's gene from 30 to 130 sits at ctgA's 930: 70 of its 100 bp lie inside the target ending at ctgA's 1000, so
    # the next gene outward takes the one budget slot
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F, overlap=100)],
                     {"ctgB": [(30, 130), (500, 800)]}, overlap_gene_fraction=0.5)

    flanks = search.search(_ends(TargetSpan("ctgA", 800, 1000, strand)))

    assert _found(getattr(flanks, side)) == [("ctgB", 1, 400, 1)]


def test_a_gene_across_a_link_under_the_overlap_gene_fraction_inside_the_target_is_still_a_crossing_flank():
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F, overlap=100)],
                     {"ctgB": [(30, 600), (700, 800)]}, overlap_gene_fraction=0.5)

    flanks = search.search(_ends(TargetSpan("ctgA", 800, 1000, F)))

    assert _contexts(flanks.downstream) == [("ctgB", Context.OVERLAPPING_END, 0)]


def test_a_gene_at_least_the_overlap_gene_fraction_inside_the_target_a_hub_branch_carries_is_skipped():
    # b2's copy carries the target to b2's 400, so 50 of the 80 bp of the gene from 350 to 430 lie inside it
    search = _search(_HUB_LENGTHS, _HUB_EDGES, {**_HUB_GENES, "b2": [(350, 430), (500, 800)]}, rule=PER_BRANCH,
                     overlap_gene_fraction=0.5)
    branches = HubBranches(downstream=(Branch(Edge("hub", F, "b2", F, overlap=100), 300),))

    flanks = search.search(_ends(_FIRST, _LAST, branches=branches))

    assert [(c, i, gap) for c, i, gap, _ in _found(flanks.downstream) if c == "b2"] == [("b2", 1, 100)]


@pytest.mark.parametrize("strand, side", [(F, "downstream"), (R, "upstream")])
@pytest.mark.parametrize("span, gene, gap", [
    # ctgB's gene from 50 to 150 sits at ctgA's 950: exactly half of it lies inside the target ending at ctgA's 1000
    (TargetSpan("ctgA", 800, 1000, F), (50, 150), 400),
    # The target ends 200 bp past the span's end at 995, at ctgB's 295: exactly half of the gene from 195 to 395
    (TargetSpan("ctgA", 695, 995, F, beyond_downstream=200, beyond_upstream=200), (195, 395), 205),
])
def test_a_gene_across_a_link_exactly_the_overlap_gene_fraction_inside_the_target_is_skipped(strand, side, span, gene,
                                                                                         gap):
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F, overlap=100)],
                     {"ctgB": [gene, (500, 800)]}, overlap_gene_fraction=0.5)

    flanks = search.search(_ends(span._replace(strand=strand)))

    assert _found(getattr(flanks, side)) == [("ctgB", 1, gap, 1)]


def test_a_gene_far_along_a_long_contig_across_a_link_is_not_mistaken_for_one_inside_the_target():
    # Gene calling gives 32-bit coordinates: working out how much lies inside must not overflow on a long contig
    search = _search({"ctgA": 1000, "ctgB": 30_000_000}, [Edge("ctgA", F, "ctgB", F, overlap=100)], {},
                     overlap_gene_fraction=0.5)
    search.genes["ctgB"] = contig_genes({"ctgB": [(25_000_000, 25_000_300)]})["ctgB"]

    flanks = search.search(_ends(TargetSpan("ctgA", 800, 1000, F)))

    assert _found(flanks.downstream) == [("ctgB", 0, 24_999_900, 1)]


def test_a_hop_0_gene_at_least_the_overlap_gene_fraction_inside_the_target_is_skipped_without_using_the_budget():
    # Sorted by start, the gene ends run 150, 900, 350, 450, so the upstream search for the target from 500 to 600
    # takes the gene from 200 to 900 third. Only 100 of its 700 bp lie inside, so at 0.1 it is skipped and the gene
    # beyond it takes the third budget slot
    search = _search({"ctgA": 5000}, [], {"ctgA": [(100, 150), (200, 900), (300, 350), (400, 450)]}, budget=3,
                     overlap_gene_fraction=0.1)

    flanks = search.search(_ends(TargetSpan("ctgA", 500, 600, F)))

    assert _found(flanks.upstream) == [("ctgA", 3, 50, 0), ("ctgA", 2, 150, 0), ("ctgA", 0, 350, 0)]


def test_a_gene_skipped_at_the_overlap_gene_fraction_is_not_claimed_so_the_far_side_of_a_small_cycle_still_reports_it():
    # As for a gene wholly inside the target (#100): read backwards, the target's upstream side runs into ctgB, where
    # 70 of the 100 bp of the gene from 30 to 130 lie inside it; round the cycle, downstream, it sits 1670 bp away
    edges = [Edge("ctgA", F, "ctgB", F, overlap=100), Edge("ctgB", F, "ctgA", F)]
    search = _search({"ctgA": 1000, "ctgB": 1000}, edges, {"ctgB": [(30, 130)]}, overlap_gene_fraction=0.5)

    flanks = search.search(_ends(TargetSpan("ctgA", 800, 1000, R)))

    assert _found(flanks.upstream) == []
    assert _contexts(flanks.downstream) == [("ctgB", Context.DOWNSTREAM, 1670)]


def test_a_negative_flank_budget_finds_no_flanks_on_the_targets_own_contig():
    search = _search({"ctgA": 5000}, [], {"ctgA": [(100, 200), (300, 400), (1500, 1600)]}, budget=-1)

    flanks = search.search(_ends(TargetSpan("ctgA", 1000, 1200, F)))

    assert (flanks.upstream, flanks.downstream) == ([], [])


# Open-frame pieces: DISRUPTED at any hop (#126, #131, ADR 0010) ------------------------------------------------------
def _across_link_flank(side, entry, strand, start_site):
    """
    The one flank on `side` of a '+' target that runs on 50 bp past ctgA's end (or, upstream, its start), so the walk
    enters ctgB, on `entry`, at -50: ctgB's gene, on `strand`, lies 60 bp along it in the walk's direction, 10 bp past
    the target's end.
    """
    exit_strand, span, beyond = ((F, (800, 1000), "beyond_downstream") if side == "downstream"
                                 else (R, (0, 200), "beyond_upstream"))
    gene = (60, 400) if entry == F else (600, 940)
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", exit_strand, "ctgB", entry)],
                     {"ctgB": [(*gene, strand)]}, start_sites={"ctgB": [start_site]})
    [flank] = getattr(search.search(_ends(TargetSpan("ctgA", *span, F, **{beyond: 50}))), side)
    return flank


@pytest.mark.parametrize("side, entry", [("downstream", F), ("downstream", R), ("upstream", F), ("upstream", R)])
@pytest.mark.parametrize("open_reach, faces, effect", [
    # Its start faces the IS, 10 bp away, and its frame runs open back to it: the 3' piece of a split gene
    (60, True, Effect.DISRUPTED),
    (10, True, Effect.DISRUPTED),  # a gap of exactly its open reach
    # An in-frame stop lies between its start and the IS
    (9, True, Effect.NONE),
    # Its stop, not its start, faces the IS
    (60, False, Effect.NONE),
])
def test_a_flank_across_a_link_whose_frame_runs_open_from_its_start_back_to_the_target_end_is_disrupted(
        side, entry, open_reach, faces, effect):
    # Read along the walk the gene is on '+' when its start faces the IS, both downstream (target on '+') and upstream
    # (target on '-'), so on ctgB it is on the strand ctgB is entered on
    strand = entry if faces else (R if entry == F else F)

    flank = _across_link_flank(side, entry, strand, StartSite(open_reach, False))

    assert (flank.hops, flank.relation.distance_bp, flank.relation.effect) == (1, 10, effect)


@pytest.mark.parametrize("side, entry", [("downstream", F), ("upstream", R)])
def test_a_flank_across_a_link_whose_start_has_a_shine_dalgarno_motif_is_not_disrupted(side, entry):
    assert _across_link_flank(side, entry, entry, StartSite(60, True)).relation.effect == Effect.NONE


@pytest.mark.parametrize("open_reach, effect", [(30, Effect.DISRUPTED), (29, Effect.NONE)])
def test_a_flank_across_a_link_from_where_the_target_ends_at_the_contig_end_is_disrupted_if_open_to_its_edge(
        open_reach, effect):
    # The target ends exactly at ctgA's end, so the gene 30 bp into ctgB lies 30 bp past it: the rule fires only if
    # its frame runs open the whole way back to ctgB's edge, where the target's end lies
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F)], {"ctgB": [(30, 300)]},
                     start_sites={"ctgB": [StartSite(open_reach, False)]})

    [flank] = search.search(_ends(TargetSpan("ctgA", 800, 1000, F))).downstream

    assert (flank.hops, flank.relation.distance_bp, flank.relation.effect) == (1, 30, effect)


@pytest.mark.parametrize("open_reach, effect", [(60, Effect.DISRUPTED), (9, Effect.NONE)])
def test_a_flank_along_a_hub_branch_whose_frame_runs_open_back_to_the_carried_target_end_is_disrupted(
        open_reach, effect):
    # The copy along the branch carries 50 bp of target onto b past the link, so b's gene at 60 lies 10 bp past where
    # that target ends
    search = _search({"ctgA": 1000, "hub": 1000, "b": 1000}, [Edge("hub", F, "b", F)], {"b": [(60, 400)]},
                     start_sites={"b": [StartSite(open_reach, False)]})
    branches = HubBranches(downstream=(Branch(Edge("hub", F, "b", F), carried=50),))

    [flank] = search.search(_ends(TargetSpan("ctgA", 800, 1000, F), branches=branches)).downstream

    assert (flank.gene.contig, flank.relation.distance_bp, flank.relation.effect) == ("b", 10, effect)


# The genomic context: each gene call reported once, as a passenger or a flank (#109, #140) --------------------------
def _summary(related):
    """(gene index, context, gap, effect) of each related gene, in order."""
    return [(index_of(g.gene), g.relation.context.name, g.relation.distance_bp, g.relation.effect.name)
            for g in related]


def _placed(related):
    """(contig, gene index, context, gap, effect) of each related gene, in order."""
    return [(g.gene.contig, *summary) for g, summary in zip(related, _summary(related), strict=True)]


@pytest.mark.parametrize("strand, gene, side, context", [
    (F, (300, 450), "upstream", "OVERLAPPING_START"),
    (F, (550, 800), "downstream", "OVERLAPPING_END"),
    (R, (550, 800), "upstream", "OVERLAPPING_START"),
    (R, (300, 450), "downstream", "OVERLAPPING_END"),
])
def test_a_gene_crossing_a_local_target_end_is_a_flank_on_the_side_it_sticks_out_of_not_a_passenger(strand, gene, side,
                                                                                                    context):
    search = _search({"ctgA": 10000}, [], {"ctgA": [gene]})

    found = search.search(_ends(TargetSpan("ctgA", 400, 600, strand)))

    assert found.passengers == []
    assert _summary(getattr(found, side)) == [(0, context, 0, "DISRUPTED")]


@pytest.mark.parametrize("pieces, outer", [
    # The IS starts on ctgA and runs on into ctgB, its pieces stopping 2 bp short of the junction on either side
    ((TargetSpan("ctgA", 500, 998, F, downstream_junction=True), TargetSpan("ctgB", 2, 504, F, upstream_junction=True)),
     ("OVERLAPPING_START", "OVERLAPPING_END")),
    # Read backwards, it starts on ctgB and runs back into ctgA
    ((TargetSpan("ctgB", 2, 504, R, downstream_junction=True), TargetSpan("ctgA", 500, 998, R, upstream_junction=True)),
     ("OVERLAPPING_END", "OVERLAPPING_START")),
])
def test_only_the_outer_ends_of_a_stitched_target_are_target_ends_for_its_passengers(pieces, outer):
    # gene_ctgA_2 and gene_ctgB_1 cross the junction between the pieces, where the IS just continues, so they are
    # passengers; gene_ctgA_1 and gene_ctgB_2 cross the target's outer ends, so they are flanks (#101, #109)
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F)],
                     {"ctgA": [(400, 600), (900, 1000)], "ctgB": [(0, 100), (400, 600)]})

    found = search.search(_ends(*pieces))

    assert sorted(_placed(found.passengers)) == [
        ("ctgA", 1, "INSIDE", 0, "NONE"), ("ctgB", 0, "INSIDE", 0, "NONE")]
    assert sorted(_placed(found.upstream + found.downstream)) == [
        ("ctgA", 0, outer[0], 0, "DISRUPTED"), ("ctgB", 1, outer[1], 0, "DISRUPTED")]


@pytest.mark.parametrize("strand", [F, R])
@pytest.mark.parametrize("gene, context, effect", [
    ((300, 450), "OVERLAPPING", "DISRUPTED"),  # 50 of its 150 bp lie inside the IS: under half
    ((450, 650), "INSIDE", "NONE"),  # 150 of 200 bp
])
def test_a_local_crossing_gene_at_least_the_overlap_gene_fraction_inside_the_target_is_a_passenger(strand, gene,
                                                                                                    context, effect):
    # Otherwise it is a flank (#102, #109)
    search = _search({"ctgA": 10000}, [], {"ctgA": [gene]}, overlap_gene_fraction=0.5)

    found = search.search(_ends(TargetSpan("ctgA", 400, 600, strand)))

    [(_, found_context, gap, found_effect)] = _summary(found.passengers + found.upstream + found.downstream)
    assert (found_context.split("_")[0], gap, found_effect) == (context, 0, effect)
    assert (found.passengers != []) == (context == "INSIDE")


def test_a_passenger_crossing_a_stitched_targets_outer_end_is_measured_against_that_end_alone():
    # The IS runs from ctgA's 500 on into ctgB up to its 504. gene_ctgA_1 has 100 of its 200 bp inside the IS, and
    # gene_ctgB_1 54 of 200; gene_ctgA_2 crosses only the junction, where the IS runs on, so it is inside (#101)
    search = _search({"ctgA": 1000, "ctgB": 1000}, [Edge("ctgA", F, "ctgB", F)],
                     {"ctgA": [(400, 600), (900, 1000)], "ctgB": [(450, 650)]}, overlap_gene_fraction=0.5)

    found = search.search(_ends(TargetSpan("ctgA", 500, 998, F, downstream_junction=True),
                                TargetSpan("ctgB", 2, 504, F, upstream_junction=True)))

    assert _summary(found.passengers) == [(0, "INSIDE", 0, "NONE"), (1, "INSIDE", 0, "NONE")]
    assert _summary(found.downstream) == [(0, "OVERLAPPING_END", 0, "DISRUPTED")]


@pytest.mark.parametrize("strand, beyond", [(F, "beyond_downstream"), (R, "beyond_upstream")])
def test_a_passenger_is_measured_against_where_the_target_ends_past_the_contig_end(strand, beyond):
    # The target runs on 200 bp past the span's end at 995, 5 bp short of the contig end, so the gene from 960 to the
    # contig end lies wholly inside it, not 35 of its 40 bp
    search = _search({"ctgA": 1000}, [], {"ctgA": [(960, 1000)]}, overlap_gene_fraction=0.9)

    found = search.search(_ends(TargetSpan("ctgA", 695, 995, strand, **{beyond: 200})))

    assert _summary(found.passengers) == [(0, "INSIDE", 0, "NONE")]


@pytest.mark.parametrize("lengths, pieces, gene", [
    # '+': the IS runs from ctgA's 500 on into ctgB, and 205 bp on past ctgB's end, 1 bp after its last piece
    ({"ctgA": 1000, "ctgB": 800},
     (TargetSpan("ctgA", 500, 998, F, downstream_junction=True),
      TargetSpan("ctgB", 2, 799, F, beyond_downstream=205, upstream_junction=True)), ("ctgB", (760, 800))),
    # '+': it runs 205 bp back past ctgA's start, 1 bp before its first piece
    ({"ctgA": 800, "ctgB": 1000},
     (TargetSpan("ctgA", 1, 798, F, beyond_upstream=205, downstream_junction=True),
      TargetSpan("ctgB", 0, 498, F, upstream_junction=True)), ("ctgA", (0, 40))),
    # '-': read backwards it starts on ctgB and ends on ctgA, running 205 bp on past ctgA's start
    ({"ctgA": 500, "ctgB": 1000},
     (TargetSpan("ctgB", 2, 504, R, downstream_junction=True),
      TargetSpan("ctgA", 1, 499, R, beyond_downstream=205, upstream_junction=True)), ("ctgA", (0, 40))),
])
def test_a_passenger_at_a_stitched_targets_outer_end_is_measured_against_where_it_ends_past_the_contig_end(
        lengths, pieces, gene):
    # The gene lies wholly inside the target, not all but 1 bp of it
    search = _search(lengths, [Edge("ctgA", F, "ctgB", F)], {gene[0]: [gene[1]]}, overlap_gene_fraction=0.99)

    found = search.search(_ends(*pieces))

    assert _placed(found.passengers) == [(gene[0], 0, "INSIDE", 0, "NONE")]


@pytest.mark.parametrize("fraction, passengers, upstream", [
    (None, [], [(0, "OVERLAPPING_START", "DISRUPTED"), (1, "UPSTREAM", "NONE")]),
    # Both count the 200 bp the IS runs on past ctgA's start, so all 55 bp of g0 lie inside
    (0.9, [(0, "INSIDE", "NONE")], [(1, "UPSTREAM", "NONE")]),
])
def test_a_crossing_gene_nesting_another_is_reported_once_with_one_verdict(fraction, passengers, upstream):
    # #109: the IS lies at ctgA's 30-330 and runs on 200 bp past ctgA's start. g0 from 5 to 60 crosses the IS start and
    # nests g1 from 10 to 20, which leaves the gene ends unsorted
    search = _search({"ctgA": 10000}, [], {"ctgA": [(5, 60), (10, 20)]}, budget=2, overlap_gene_fraction=fraction)

    found = search.search(_ends(TargetSpan("ctgA", 30, 330, F, beyond_upstream=200)))

    assert [(i, context, effect) for i, context, _, effect in _summary(found.passengers)] == passengers
    assert [(i, context, effect) for i, context, _, effect in _summary(found.upstream)] == upstream
