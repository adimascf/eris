from types import SimpleNamespace

import pytest
import numpy as np
from Bio.Seq import Seq

from eris.alignment import AlignmentBatch
from eris.constants import Effect, FeatureType, Strand
from eris.graph import AssemblyGraph, Edge, TopologyEngine
from eris.interval import IntervalBatch
from eris.io import GenomeAssembly, format_contig_path
from eris.pipeline import LocusBuilder, Locus, GenomicFeature, LocationSegment


def _batch(rows, strands=None):
    """rows: (q_name, q_length, q_start, q_end, t_name, t_length, t_start, t_end, length, match); all '+' by default"""
    qn, ql, qs, qe, tn, tl, ts, te, bl, ml = zip(*rows)
    return AlignmentBatch(
        q_names=np.array(qn, dtype=object), q_lengths=np.array(ql, dtype=np.int32),
        q_starts=np.array(qs, dtype=np.int32), q_ends=np.array(qe, dtype=np.int32),
        t_names=np.array(tn, dtype=object), t_lengths=np.array(tl, dtype=np.int32),
        t_starts=np.array(ts, dtype=np.int32), t_ends=np.array(te, dtype=np.int32),
        strands=np.array(strands or [Strand.FORWARD] * len(rows), dtype=np.int8),
        lengths=np.array(bl, dtype=np.int32), matches=np.array(ml, dtype=np.int32),
        mismatches=np.array([b - m for b, m in zip(bl, ml)], dtype=np.int32),
        qualities=np.array([60] * len(rows), dtype=np.int32),
        cigars=np.array([f"{b}M" for b in bl], dtype=object)
    )


def _builder(lengths, edges=(), mode='variant', depths=None, intervals=None, flank_budget=0, circular=frozenset(),
             **builder_args):
    depths = depths if depths is not None else {c: 10.0 for c in lengths}
    genome = GenomeAssembly("test", {c: Seq("A" * n) for c, n in lengths.items()}, list(edges), depths, lengths,
                            frozenset(circular))
    engine = TopologyEngine(AssemblyGraph.from_genome(genome), depths, mode=mode)
    return LocusBuilder(engine, genome, flank_budget=flank_budget, gene_intervals=intervals, **builder_args)


def test_assemble_drops_local_alignments_below_min_identity():
    builder = _builder({"ctgA": 10000})
    alignments = {"ctgA": _batch([
        ("IS1", 1000, 0, 1000, "ctgA", 10000, 1000, 2000, 1000, 990),
        ("IS1", 1000, 0, 1000, "ctgA", 10000, 6000, 7000, 1000, 800),
    ])}

    loci = list(builder.assemble(alignments, min_coverage=0.30, min_identity=0.90))

    assert [(locus.start, [t.identity for t in locus.targets]) for locus in loci] == [(1000, [pytest.approx(0.99)])]


def test_assemble_pools_identity_of_a_stitched_locus_over_its_real_fragments():
    # IS1 runs off the end of ctgA, across the unaligned ctgB, and into the start of ctgC
    edges = [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.FORWARD, overlap=0),
             Edge("ctgB", Strand.FORWARD, "ctgC", Strand.FORWARD, overlap=0)]
    builder = _builder({"ctgA": 1000, "ctgB": 500, "ctgC": 1000}, edges)
    alignments = {
        "ctgA": _batch([("IS1", 2000, 0, 1000, "ctgA", 1000, 0, 1000, 1000, 950)]),
        "ctgC": _batch([("IS1", 2000, 1500, 2000, "ctgC", 1000, 0, 500, 500, 400)]),
    }

    # (950 + 400) / (1000 + 500) = 0.90; counting ctgB's 500 bp would give 0.675
    kept = list(builder.assemble(alignments, min_coverage=0.30, min_identity=0.85))
    assert [t.identity for locus in kept for t in locus.targets] == [pytest.approx(0.90)]

    assert list(builder.assemble(alignments, min_coverage=0.30, min_identity=0.95)) == []


# Adjacent IS copies (#57) ------------------------------------------------------------------------------------------
def test_two_abutting_copies_of_different_iss_are_two_loci_each_with_its_own_strand_and_sides():
    # ISEc9 on '+' at 1000-2000 and IS5 on '-' at 1998-3200 share 2 bp, as in EC958. Each is the other's flank on
    # the shared side: ISEc9's downstream and IS5's downstream (IS5 is read backwards, so its downstream is leftwards)
    genes = [(100, 900), (1100, 1900), (2100, 3100), (3300, 4000)]  # left flank, ISEc9 tnp, IS5 tnp, right flank
    intervals = {"ctgA": IntervalBatch(np.array([s for s, _ in genes]), np.array([e for _, e in genes]),
                                       np.array([Strand.FORWARD] * len(genes), dtype=np.int8))}
    features = {"ctgA": [GenomicFeature(f"g{s}", FeatureType.CDS, [LocationSegment("ctgA", s, e, Strand.FORWARD)])
                         for s, e in genes]}
    no_indels = {"ctgA": [SimpleNamespace(insertions=[], deletions=[]) for _ in genes]}
    builder = _builder({"ctgA": 5000}, intervals=intervals, flank_budget=1, features=features, genes=no_indels)
    alignments = {"ctgA": _batch([("ISEc9", 1000, 0, 1000, "ctgA", 5000, 1000, 2000, 1000, 1000),
                                  ("IS5", 1202, 0, 1202, "ctgA", 5000, 1998, 3200, 1202, 1202)],
                                 strands=[Strand.FORWARD, Strand.REVERSE])}

    loci = sorted(builder.assemble(alignments), key=lambda locus: locus.start)

    def sides(locus):
        return ([f.feature.id for f in locus.upstream_flanks], [f.feature.id for f in locus.downstream_flanks])
    assert [([t.id for t in locus.targets], locus.start, locus.end) for locus in loci] == [
        (["ISEc9"], 1000, 2000), (["IS5"], 1998, 3200)]
    assert [locus.targets[0].bounding_strand for locus in loci] == [Strand.FORWARD, Strand.REVERSE]
    assert [sides(locus) for locus in loci] == [(["g100"], ["g2100"]), (["g3300"], ["g1100"])]
    assert [[p.feature.id for p in locus.passengers] for locus in loci] == [["g1100"], ["g2100"]]


def test_two_near_identical_targets_on_one_copy_are_one_locus():
    # IS1A and IS1R align to the same 768 bp copy, a few bases apart at the ends
    builder = _builder({"ctgA": 5000})
    alignments = {"ctgA": _batch([("IS1A", 768, 0, 768, "ctgA", 5000, 1000, 1768, 768, 760),
                                  ("IS1R", 768, 0, 766, "ctgA", 5000, 1002, 1768, 766, 750)])}

    [locus] = builder.assemble(alignments)

    assert (sorted(t.id for t in locus.targets), locus.start, locus.end) == (["IS1A", "IS1R"], 1000, 1768)


def test_two_abutting_copies_of_the_same_is_are_two_loci():
    builder = _builder({"ctgA": 5000})
    alignments = {"ctgA": _batch([("IS26", 820, 0, 820, "ctgA", 5000, 1000, 1820, 820, 820),
                                  ("IS26", 820, 0, 820, "ctgA", 5000, 1820, 2640, 820, 820)])}

    loci = builder.assemble(alignments)

    assert sorted((locus.start, locus.end) for locus in loci) == [(1000, 1820), (1820, 2640)]


@pytest.mark.parametrize("strand, query_ranges", [(Strand.FORWARD, [(0, 500), (520, 1000)]),
                                                  (Strand.REVERSE, [(520, 1000), (0, 500)])])
def test_one_copy_split_into_two_touching_alignments_of_its_target_is_one_locus(strand, query_ranges):
    # A deletion in the contig splits IS1's alignment in two: the pieces touch on the contig and follow on in IS1
    builder = _builder({"ctgA": 5000})
    (q1s, q1e), (q2s, q2e) = query_ranges
    alignments = {"ctgA": _batch([("IS1", 1000, q1s, q1e, "ctgA", 5000, 1000, 1500, 500, 500),
                                  ("IS1", 1000, q2s, q2e, "ctgA", 5000, 1500, 1980, 480, 480)], strands=[strand] * 2)}

    [locus] = builder.assemble(alignments)

    assert (locus.start, locus.end) == (1000, 1980)


@pytest.mark.parametrize("second_start, expected_loci", [(1500, 1), (1501, 2)])
def test_alignments_share_a_locus_only_when_they_share_at_least_half_the_shorter_one(second_start, expected_loci):
    # The shorter alignment is 1000 bp: sharing 500 of its bases is one locus, 499 is two
    builder = _builder({"ctgA": 5000})
    alignments = {"ctgA": _batch([("ISa", 1000, 0, 1000, "ctgA", 5000, 1000, 2000, 1000, 1000),
                                  ("ISb", 1200, 0, 1200, "ctgA", 5000, second_start, second_start + 1200, 1200, 1200)])}

    assert len(list(builder.assemble(alignments))) == expected_loci


def test_stitched_locus_reports_the_strand_each_contig_is_read_on():
    # IS1 runs off ctgA, through the unaligned ctgB read backwards ('ctgA+ -> ctgB-'), and into ctgC
    edges = [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.REVERSE, overlap=0),
             Edge("ctgB", Strand.REVERSE, "ctgC", Strand.FORWARD, overlap=0)]
    builder = _builder({"ctgA": 1000, "ctgB": 500, "ctgC": 1000}, edges)
    alignments = {
        "ctgA": _batch([("IS1", 2000, 0, 1000, "ctgA", 1000, 0, 1000, 1000, 1000)]),
        "ctgC": _batch([("IS1", 2000, 1500, 2000, "ctgC", 1000, 0, 500, 500, 500)]),
    }

    loci = list(builder.assemble(alignments, min_coverage=0.30, min_identity=0.0))

    assert [format_contig_path(locus) for locus in loci] == ["ctgA+,ctgB-,ctgC+"]


def _two_targets_through_one_hub(mode):
    """
    IS1A and IS1B are near-identical: each runs off its own anchor, across the unaligned 1 kb hub, and into another
    anchor. IS1A aligns 600 bp on its anchors, IS1B only 200 bp.
    """
    hub, anchors = {"hub": 1000}, {c: 5000 for c in ("a1", "b1", "a2", "b2")}
    edges = [Edge("a1", Strand.FORWARD, "hub", Strand.FORWARD), Edge("hub", Strand.FORWARD, "b1", Strand.FORWARD),
             Edge("a2", Strand.FORWARD, "hub", Strand.FORWARD), Edge("hub", Strand.FORWARD, "b2", Strand.FORWARD)]
    builder = _builder(hub | anchors, edges, mode=mode, depths={"hub": 20.0} | {c: 10.0 for c in anchors})
    alignments = {
        "a1": _batch([("IS1A", 1600, 0, 300, "a1", 5000, 4700, 5000, 300, 300)]),
        "b1": _batch([("IS1A", 1600, 1300, 1600, "b1", 5000, 0, 300, 300, 300)]),
        "a2": _batch([("IS1B", 1400, 0, 100, "a2", 5000, 4900, 5000, 100, 100)]),
        "b2": _batch([("IS1B", 1400, 1300, 1400, "b2", 5000, 0, 100, 100, 100)]),
    }
    return list(builder.assemble(alignments, min_coverage=0.30, min_identity=0.0))


def test_collapse_mode_reports_a_hub_once_when_near_identical_targets_both_stitch_through_it():
    # The hub is reported once, named for IS1A, which aligns more of itself
    loci = _two_targets_through_one_hub('collapse')

    assert [(t.id, [s.contig for s in t.segments]) for locus in loci for t in locus.targets] == [
        ("IS1A_stitched", ["a1", "hub", "b1"])]


def test_variant_mode_keeps_every_stitched_path_through_a_hub():
    loci = _two_targets_through_one_hub('variant')

    assert sorted(t.id for locus in loci for t in locus.targets) == ["IS1A_stitched", "IS1B_stitched"]


def _path_locus(*segments):
    """A locus whose one target runs along segments of (contig, start, end, strand), in the target's direction."""
    target = GenomicFeature("IS1", FeatureType.CDS, [LocationSegment(*s) for s in segments])
    contig = "|".join(s[0] for s in segments)
    return Locus("locus_1", contig, segments[0][1], segments[-1][2], [target], [], [], [])


def _genome(contigs, edges):
    return GenomeAssembly("test", {c: Seq(s) for c, s in contigs.items()}, edges, {}, {c: len(s) for c, s in contigs.items()})


# ctgB read backwards (TTTACGTGGG reversed: GGGTTTACGT) starts with the last 3 bp of ctgA, the edge overlap
_A, _B = "AAAACCCGGG", "ACGTAAACCC"


def test_stitched_sequence_joins_contigs_on_their_path_strands_counting_each_overlap_once():
    genome = _genome({"ctgA": _A, "ctgB": _B}, [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.REVERSE, overlap=3)])
    locus = _path_locus(("ctgA", 0, 10, Strand.FORWARD), ("ctgB", 0, 10, Strand.REVERSE))

    assert locus.extract_sequence(genome, AssemblyGraph.from_genome(genome)) == "AAAACCCGGG" + "TTTACGT"


def test_stitched_sequence_is_cut_to_the_target_ends_on_the_first_and_last_contigs():
    # The target starts 4 bp into ctgA and ends 7 bp into ctgB as it is read (ctgB 3..10 on its forward strand)
    genome = _genome({"ctgA": _A, "ctgB": _B}, [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.REVERSE, overlap=3)])
    locus = _path_locus(("ctgA", 4, 10, Strand.FORWARD), ("ctgB", 3, 10, Strand.REVERSE))

    assert locus.extract_sequence(genome, AssemblyGraph.from_genome(genome)) == "CCCGGG" + "TTTA"


def test_stitched_sequence_finds_the_overlap_of_a_link_written_on_the_other_strands():
    # 'ctgB+ -> ctgA-' is the same link as 'ctgA+ -> ctgB-'
    genome = _genome({"ctgA": _A, "ctgB": _B}, [Edge("ctgB", Strand.FORWARD, "ctgA", Strand.REVERSE, overlap=3)])
    locus = _path_locus(("ctgA", 0, 10, Strand.FORWARD), ("ctgB", 0, 10, Strand.REVERSE))

    assert locus.extract_sequence(genome, AssemblyGraph.from_genome(genome)) == "AAAACCCGGG" + "TTTACGT"


def test_stitched_sequence_read_backwards_starts_from_the_target_start_on_the_reverse_strand():
    # The same target walked the other way, 'ctgB+ -> ctgA-'
    genome = _genome({"ctgA": _A, "ctgB": _B}, [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.REVERSE, overlap=3)])
    locus = _path_locus(("ctgB", 3, 10, Strand.FORWARD), ("ctgA", 4, 10, Strand.REVERSE))

    assert locus.extract_sequence(genome, AssemblyGraph.from_genome(genome)) == str(Seq("CCCGGG" + "TTTA").reverse_complement())


def test_stitched_sequence_keeps_an_unaligned_intermediate_contig_whole_but_for_its_overlap():
    # 'ctgA+ -> ctgB- -> ctgC+', each link overlapping by 2 bp; the target claims all of the unaligned ctgB
    edges = [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.REVERSE, overlap=2),
             Edge("ctgB", Strand.REVERSE, "ctgC", Strand.FORWARD, overlap=2)]
    genome = _genome({"ctgA": "GGGGAC", "ctgB": "TTTGTC", "ctgC": "AAACCCC"}, edges)
    locus = _path_locus(("ctgA", 3, 6, Strand.FORWARD), ("ctgB", 0, 6, Strand.REVERSE), ("ctgC", 0, 4, Strand.FORWARD))

    assert locus.extract_sequence(genome, AssemblyGraph.from_genome(genome)) == "GAC" + "CAAA" + "AC"


def test_local_sequence_is_its_slice_of_the_contig():
    genome = _genome({"ctgA": _A}, [])
    locus = _path_locus(("ctgA", 2, 8, Strand.REVERSE))

    assert locus.extract_sequence(genome, AssemblyGraph.from_genome(genome)) == "AACCCG"


def _flank_builder(lengths, edges, gene_spans, mode='variant', **builder_args):
    """
    gene_spans: contig -> (start, end) of its one gene, named gene_<contig>, or a list of them in start order, named
    gene_<contig>_<n> from 1; all read on '+'. Flanks are searched one gene deep.
    """
    named = {c: [(f"gene_{c}", *spans)] if isinstance(spans, tuple) else
             [(f"gene_{c}_{n}", s, e) for n, (s, e) in enumerate(spans, 1)] for c, spans in gene_spans.items()}
    intervals = {c: IntervalBatch(np.array([s for _, s, _ in genes]), np.array([e for _, _, e in genes]),
                                  np.array([Strand.FORWARD] * len(genes), dtype=np.int8))
                 for c, genes in named.items()}
    features = {c: [GenomicFeature(name, FeatureType.CDS, [LocationSegment(c, s, e, Strand.FORWARD)])
                    for name, s, e in genes] for c, genes in named.items()}
    no_indels = {c: [SimpleNamespace(insertions=[], deletions=[]) for _ in genes] for c, genes in named.items()}
    return _builder(lengths, edges, mode=mode, intervals=intervals, flank_budget=1, features=features,
                    genes=no_indels, **builder_args)


def _relation_summary(relations):
    return [(r.feature.id, r.spatial.name, r.distance_bp, r.effect.name) for r in relations]


def test_a_gene_on_the_next_contig_that_runs_back_into_the_is_end_is_disrupted():
    # 'ctgA+ -> ctgB+' share 100 bp, so ctgB's gene at 30 sits at ctgA's 930, 70 bp inside the IS ending at 1000
    builder = _flank_builder({"ctgA": 1000, "ctgB": 1000},
                             [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.FORWARD, overlap=100)],
                             {"ctgB": (30, 600)})
    alignments = {"ctgA": _batch([("IS1", 200, 0, 200, "ctgA", 1000, 800, 1000, 200, 200)])}

    [locus] = builder.assemble(alignments)

    assert _relation_summary(locus.downstream_flanks) == [("gene_ctgB", "OVERLAPPING_END", 0, "DISRUPTED")]


@pytest.mark.parametrize("mode", ["variant", "collapse"])
@pytest.mark.parametrize("strand, aln, side", [
    # A '+' IS aligns its first 300 of 500 bp up to 5 bp short of ctgA's end, so its last 200 bp run on into ctgB
    (Strand.FORWARD, (0, 300), "downstream"),
    # Read backwards, its last 300 bp end there, so its first 200 bp run on into ctgB, upstream of it
    (Strand.REVERSE, (200, 500), "upstream"),
])
def test_a_flank_across_a_link_is_measured_from_where_the_target_ends_when_its_alignment_runs_off_the_contig(
        mode, strand, aln, side):
    # ctgB starts at ctgA's 900, so its gene at 500 sits at 1400, 405 bp past the alignment's end at 995: 205 bp past
    # the target's end 200 bp further on
    builder = _flank_builder({"ctgA": 1000, "ctgB": 1000},
                             [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.FORWARD, overlap=100)],
                             {"ctgB": (500, 800)}, mode=mode)
    alignments = {"ctgA": _batch([("IS1", 500, *aln, "ctgA", 1000, 695, 995, 300, 300)], [strand])}

    [locus] = builder.assemble(alignments)

    assert [f.distance_bp for f in getattr(locus, f"{side}_flanks")] == [205]


def test_a_gene_across_a_link_is_not_truncated_by_a_frameshift_at_the_is_coordinates_on_its_own_contig():
    # ctgB's gene has a frameshift at 805, which is near the IS start, 800, but on ctgA, not ctgB
    builder = _flank_builder({"ctgA": 1000, "ctgB": 1000},
                             [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.FORWARD, overlap=100)],
                             {"ctgB": (300, 900)})
    builder.genes["ctgB"] = [SimpleNamespace(insertions=[805], deletions=[],
                                             mutations=lambda seq: [SimpleNamespace(pos=805)])]
    alignments = {"ctgA": _batch([("IS1", 200, 0, 200, "ctgA", 1000, 800, 1000, 200, 200)])}

    [locus] = builder.assemble(alignments)

    assert _relation_summary(locus.downstream_flanks) == [("gene_ctgB", "DOWNSTREAM", 200, "NONE")]


@pytest.mark.parametrize("strand, gene, context", [
    (Strand.FORWARD, (300, 450), "OVERLAPPING_START"),
    (Strand.FORWARD, (550, 800), "OVERLAPPING_END"),
    (Strand.REVERSE, (550, 800), "OVERLAPPING_START"),
    (Strand.REVERSE, (300, 450), "OVERLAPPING_END"),
])
def test_a_local_gene_overlapping_the_is_upstream_end_overlaps_its_start_and_downstream_end_its_end(strand, gene, context):
    # The graph walk follows the same convention: START is the upstream end in the IS's own direction
    builder = _flank_builder({"ctgA": 10000}, [], {"ctgA": gene})
    alignments = {"ctgA": _batch([("IS1", 200, 0, 200, "ctgA", 10000, 400, 600, 200, 200)], [strand])}

    [locus] = builder.assemble(alignments)

    assert _relation_summary(locus.passengers) == [("gene_ctgA", context, 0, "DISRUPTED")]


def _hub_locus(mode, extra_alignments=None):
    """
    IS1 runs off the end of a1, across the unaligned 1 kb 'hub', and into the start of b1. The hub is a collapsed
    repeat: a2 also links into it, and b2 (sharing 100 bp) and b3 (entered backwards) also leave it.
    """
    lengths = {"hub": 1000} | {c: 5000 for c in ("a1", "a2")} | {c: 1000 for c in ("b1", "b2", "b3")}
    edges = [Edge("a1", Strand.FORWARD, "hub", Strand.FORWARD), Edge("a2", Strand.FORWARD, "hub", Strand.FORWARD),
             Edge("hub", Strand.FORWARD, "b1", Strand.FORWARD),
             Edge("hub", Strand.FORWARD, "b2", Strand.FORWARD, overlap=100),
             Edge("hub", Strand.FORWARD, "b3", Strand.REVERSE)]
    genes = {"a1": (4000, 4500), "a2": (4200, 4600), "b1": (500, 800), "b2": (300, 600), "b3": (600, 750)}
    builder = _flank_builder(lengths, edges, genes, mode=mode,
                             depths={"hub": 30.0} | {c: 10.0 for c in lengths if c != "hub"})
    alignments = {
        "a1": _batch([("IS1", 1600, 0, 300, "a1", 5000, 4700, 5000, 300, 300)]),
        "b1": _batch([("IS1", 1600, 1300, 1600, "b1", 1000, 0, 300, 300, 300)]),
    } | (extra_alignments or {})
    [locus] = builder.assemble(alignments, min_coverage=0.30, min_identity=0.0)
    return locus


def _flank_relations(flanks):
    return sorted((f.feature.id, f.distance_bp, f.topological_dist) for f in flanks)


def test_collapse_mode_walks_a_hubs_flanks_from_every_link_leaving_it():
    # b1 carries the IS's end, so its gene is 200 bp from the IS on the contig itself. The other branches are measured
    # from the hub's edge: b2's gene at 300 is 200 bp past the 100 bp it shares with the hub, and b3, read backwards,
    # starts with its gene ending at 750, 250 bp in. Upstream, a2's gene ends 400 bp before the hub
    locus = _hub_locus('collapse')

    assert _flank_relations(locus.downstream_flanks) == [
        ("gene_b1", 200, 0), ("gene_b2", 200, 1), ("gene_b3", 250, 1)]
    assert _flank_relations(locus.upstream_flanks) == [("gene_a1", 200, 0), ("gene_a2", 400, 1)]


def test_a_hub_branch_is_measured_from_where_its_own_copys_target_ends():
    # IS1B, near-identical to IS1, is another copy's target, aligned on one contig each so it stitches no path of its
    # own. It runs past the hub onto b2 and b3: on b2 to 200, 100 bp past the overlap, so its gene at
    # 300 is 100 bp away; on b3, read backwards, its last 150 bp, so the gene starting 250 bp in is 100 bp away.
    # Upstream, a2 ends with its copy's first 200 bp, 200 bp short of the gene's end at 4600
    alignments = {
        "b2": _batch([("IS1B", 1600, 1400, 1600, "b2", 1000, 0, 200, 200, 200)]),
        "b3": _batch([("IS1B", 1600, 1450, 1600, "b3", 1000, 850, 1000, 150, 150)], [Strand.REVERSE]),
        "a2": _batch([("IS1B", 1600, 0, 200, "a2", 5000, 4800, 5000, 200, 200)]),
    }
    locus = _hub_locus('collapse', extra_alignments=alignments)

    assert _flank_relations(locus.downstream_flanks) == [
        ("gene_b1", 200, 0), ("gene_b2", 100, 1), ("gene_b3", 100, 1)]
    assert _flank_relations(locus.upstream_flanks) == [("gene_a1", 200, 0), ("gene_a2", 200, 1)]


def test_variant_mode_walks_flanks_only_from_the_ends_of_the_stitched_path():
    locus = _hub_locus('variant')

    assert _flank_relations(locus.downstream_flanks) == [("gene_b1", 200, 0)]
    assert _flank_relations(locus.upstream_flanks) == [("gene_a1", 200, 0)]


def _middle_hub_locus(mode, stub_genes, stub_length=1000, stub_alignments=()):
    """
    IS1 runs off the end of a1, across the unaligned hub h1 -> h2 -> h3, and into the start of b1. Another copy leaves
    the hub's middle, h2, into 'stub', sharing 100 bp with it; `stub_alignments` are (start, end) of IS1B on the stub.
    """
    hub = ("h1", "h2", "h3")
    lengths = {"a1": 5000, "h1": 400, "h2": 400, "h3": 200, "b1": 1000, "stub": stub_length}
    edges = [Edge(u, Strand.FORWARD, v, Strand.FORWARD) for u, v in zip(("a1",) + hub, hub + ("b1",))]
    edges.append(Edge("h2", Strand.FORWARD, "stub", Strand.FORWARD, overlap=100))
    builder = _flank_builder(lengths, edges, {"a1": (4000, 4500), "b1": (500, 800), "stub": stub_genes}, mode=mode,
                             depths={c: 30.0 if c in hub else 10.0 for c in lengths})
    alignments = {
        "a1": _batch([("IS1", 1600, 0, 300, "a1", 5000, 4700, 5000, 300, 300)]),
        "b1": _batch([("IS1", 1600, 1300, 1600, "b1", 1000, 0, 300, 300, 300)]),
    }
    if stub_alignments:
        alignments["stub"] = _batch([("IS1B", 1600, 1600 - (e - s), 1600, "stub", stub_length, s, e, e - s, e - s)
                                     for s, e in stub_alignments])
    [locus] = builder.assemble(alignments, min_coverage=0.30, min_identity=0.0)
    return locus


def test_collapse_mode_walks_flanks_from_a_link_leaving_the_middle_of_a_hub():
    # The stub's gene at 300 is 200 bp past the 100 bp it shares with h2
    locus = _middle_hub_locus('collapse', (300, 600))

    assert [s.contig for s in locus.targets[0].segments] == ["a1", "h1", "h2", "h3", "b1"]
    assert _flank_relations(locus.downstream_flanks) == [("gene_b1", 200, 0), ("gene_stub", 200, 1)]
    assert _flank_relations(locus.upstream_flanks) == [("gene_a1", 200, 0)]


def test_a_middle_branch_is_measured_from_where_its_own_copys_target_ends():
    # IS1B runs on from h2 onto the stub to 200, 100 bp past the overlap, so the gene at 300 is 100 bp away
    locus = _middle_hub_locus('collapse', (300, 600), stub_alignments=[(0, 200)])

    assert ("gene_stub", 100, 1) in _flank_relations(locus.downstream_flanks)


def test_a_gene_inside_the_target_covering_a_middle_branchs_first_contig_is_skipped_without_using_the_budget():
    # IS1B covers the 400 bp stub to within 100 bp of its end: the gene at 50-250 lies inside it, a piece of the IS,
    # and the one at 290-400 sticks out of its end at 300, so it overlaps it. The budget is one gene
    locus = _middle_hub_locus('collapse', [(50, 250), (290, 400)], stub_length=400, stub_alignments=[(0, 300)])

    assert _relation_summary(locus.downstream_flanks) == [
        ("gene_b1", "DOWNSTREAM", 200, "NONE"), ("gene_stub_2", "OVERLAPPING_END", 0, "DISRUPTED")]


def test_variant_mode_walks_no_flanks_from_a_link_leaving_the_middle_of_a_hub():
    locus = _middle_hub_locus('variant', (300, 600))

    assert _flank_relations(locus.downstream_flanks) == [("gene_b1", 200, 0)]


@pytest.mark.parametrize("depths, expected", [(None, 1.0), ({}, None)])
def test_fractional_depth_is_none_when_the_assembly_has_no_depth(depths, expected):
    edges = [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.FORWARD, overlap=0)]
    builder = _builder({"ctgA": 1000, "ctgB": 1000, "ctgC": 5000}, edges, depths=depths)
    alignments = {
        "ctgA": _batch([("IS1", 1000, 0, 500, "ctgA", 1000, 500, 1000, 500, 500)]),
        "ctgB": _batch([("IS1", 1000, 500, 1000, "ctgB", 1000, 0, 500, 500, 500)]),
        "ctgC": _batch([("IS2", 1000, 0, 1000, "ctgC", 5000, 1000, 2000, 1000, 1000)]),
    }

    loci = list(builder.assemble(alignments, min_coverage=0.30))

    assert len(loci) == 2 and {locus.fractional_depth for locus in loci} == {expected}


def test_a_stitched_paths_walk_may_reenter_the_path_when_its_hub_has_no_branches():
    # Nothing else leaves the hub, so no contig is blocked: the walk off b1 loops back to a1's start
    lengths = {"a1": 5000, "hub": 1000, "b1": 1000}
    edges = [Edge("a1", Strand.FORWARD, "hub", Strand.FORWARD), Edge("hub", Strand.FORWARD, "b1", Strand.FORWARD),
             Edge("b1", Strand.FORWARD, "a1", Strand.FORWARD)]
    builder = _flank_builder(lengths, edges, {"a1": (4000, 4500)}, mode='collapse',
                             depths={"hub": 30.0, "a1": 10.0, "b1": 10.0}, max_flank_distance=None)
    alignments = {
        "a1": _batch([("IS1", 1600, 0, 300, "a1", 5000, 4700, 5000, 300, 300)]),
        "b1": _batch([("IS1", 1600, 1300, 1600, "b1", 1000, 0, 300, 300, 300)]),
    }

    [locus] = builder.assemble(alignments, min_coverage=0.30, min_identity=0.0)

    assert [s.contig for s in locus.targets[0].segments] == ["a1", "hub", "b1"]
    assert [(f.feature.id, f.distance_bp, f.topological_dist) for f in locus.downstream_flanks] == [
        ("gene_a1", 4700, 1)]


# Passengers of a stitched target (#101) ----------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["variant", "collapse"])
@pytest.mark.parametrize("strand, aln_a, aln_b, contexts", [
    # The IS starts on ctgA and runs on into ctgB, its pieces stopping 2 bp short of the junction on either side
    (Strand.FORWARD, (0, 498), (498, 1000), ("OVERLAPPING_START", "OVERLAPPING_END")),
    # Read backwards, it starts on ctgB and runs back into ctgA
    (Strand.REVERSE, (502, 1000), (0, 502), ("OVERLAPPING_END", "OVERLAPPING_START")),
])
def test_only_the_outer_ends_of_a_stitched_target_are_target_ends_for_its_passengers(
        mode, strand, aln_a, aln_b, contexts):
    # gene_ctgA_2 and gene_ctgB_1 cross the junction between the pieces, where the IS just continues; gene_ctgA_1
    # and gene_ctgB_2 cross the target's outer ends
    builder = _flank_builder({"ctgA": 1000, "ctgB": 1000},
                             [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.FORWARD, overlap=0)],
                             {"ctgA": [(400, 600), (900, 1000)], "ctgB": [(0, 100), (400, 600)]}, mode=mode)
    alignments = {
        "ctgA": _batch([("IS1", 1000, *aln_a, "ctgA", 1000, 500, 998, 498, 498)], [strand]),
        "ctgB": _batch([("IS1", 1000, *aln_b, "ctgB", 1000, 2, 504, 502, 502)], [strand]),
    }

    [locus] = builder.assemble(alignments, min_coverage=0.30, min_identity=0.0)

    outer_a, outer_b = contexts
    assert sorted(_relation_summary(locus.passengers)) == [
        ("gene_ctgA_1", outer_a, 0, "DISRUPTED"), ("gene_ctgA_2", "INSIDE", 0, "NONE"),
        ("gene_ctgB_1", "INSIDE", 0, "NONE"), ("gene_ctgB_2", outer_b, 0, "DISRUPTED")]


def test_a_frameshift_at_the_junction_between_pieces_of_a_stitched_target_does_not_truncate_its_passenger():
    # gene_ctgA's frameshift at 997 is 1 bp from where ctgA's piece stops, but the IS runs on into ctgB there
    builder = _flank_builder({"ctgA": 1000, "ctgB": 1000},
                             [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.FORWARD, overlap=0)],
                             {"ctgA": (900, 1000)})
    builder.genes["ctgA"] = [SimpleNamespace(insertions=[997], deletions=[],
                                             mutations=lambda seq: [SimpleNamespace(pos=997)])]
    alignments = {
        "ctgA": _batch([("IS1", 1000, 0, 498, "ctgA", 1000, 500, 998, 498, 498)]),
        "ctgB": _batch([("IS1", 1000, 498, 1000, "ctgB", 1000, 2, 504, 502, 502)]),
    }

    [locus] = builder.assemble(alignments, min_coverage=0.30, min_identity=0.0)

    assert _relation_summary(locus.passengers) == [("gene_ctgA", "INSIDE", 0, "NONE")]


# --overlap-gene-fraction: a crossing gene mostly inside the target is the target's own gene (#102) --------------------
_LOCAL_IS = ("IS1", 200, 0, 200, "ctgA", 10000, 400, 600, 200, 200)  # the IS from 400 to 600


@pytest.mark.parametrize("strand", [Strand.FORWARD, Strand.REVERSE])
@pytest.mark.parametrize("gene, expected", [
    ((300, 450), ("OVERLAPPING", "DISRUPTED")),  # 50 of its 150 bp lie inside the IS: under half
    ((450, 650), ("INSIDE", "NONE")),  # 150 of 200 bp
    ((500, 700), ("INSIDE", "NONE")),  # exactly half: at least half is enough
    ((350, 650), ("INSIDE", "NONE")),  # over the whole IS, which is 200 of its 300 bp
    ((300, 800), ("OVERLAPPING", "DISRUPTED")),  # over the whole IS, which is 200 of its 500 bp
])
def test_a_local_passenger_at_least_the_overlap_gene_fraction_inside_the_target_is_inside_it(strand, gene, expected):
    builder = _flank_builder({"ctgA": 10000}, [], {"ctgA": gene}, overlap_gene_fraction=0.5)

    [locus] = builder.assemble({"ctgA": _batch([_LOCAL_IS], [strand])})

    [(_, context, dist, effect)] = _relation_summary(locus.passengers)
    assert (context.split("_")[0], effect, dist) == (*expected, 0)


def test_without_an_overlap_gene_fraction_a_gene_almost_wholly_inside_the_target_still_crosses_it():
    builder = _flank_builder({"ctgA": 10000}, [], {"ctgA": (401, 650)})

    [locus] = builder.assemble({"ctgA": _batch([_LOCAL_IS])})

    assert _relation_summary(locus.passengers) == [("gene_ctgA", "OVERLAPPING_END", 0, "DISRUPTED")]


def test_a_flank_across_a_link_at_least_the_overlap_gene_fraction_inside_the_target_is_not_reported():
    # ctgB's gene at 30 sits at ctgA's 930: 70 of its 100 bp lie inside the IS ending at 1000, so it is a piece of the
    # IS, like a gene wholly inside it, and the next gene outward is the flank
    builder = _flank_builder({"ctgA": 1000, "ctgB": 1000},
                             [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.FORWARD, overlap=100)],
                             {"ctgB": [(30, 130), (500, 800)]}, overlap_gene_fraction=0.5)
    alignments = {"ctgA": _batch([("IS1", 200, 0, 200, "ctgA", 1000, 800, 1000, 200, 200)])}

    [locus] = builder.assemble(alignments)

    assert _relation_summary(locus.downstream_flanks) == [("gene_ctgB_2", "DOWNSTREAM", 400, "NONE")]


def test_a_passenger_crossing_a_stitched_targets_outer_end_is_measured_against_that_end_alone():
    # The IS runs from ctgA's 500 on into ctgB up to its 504. gene_ctgA_1 has 100 of its 200 bp inside the IS, and
    # gene_ctgB_1 54 of 200; gene_ctgA_2 crosses only the junction, where the IS runs on, so it is inside (#101)
    builder = _flank_builder({"ctgA": 1000, "ctgB": 1000},
                             [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.FORWARD, overlap=0)],
                             {"ctgA": [(400, 600), (900, 1000)], "ctgB": [(450, 650)]}, overlap_gene_fraction=0.5)
    alignments = {
        "ctgA": _batch([("IS1", 1000, 0, 498, "ctgA", 1000, 500, 998, 498, 498)]),
        "ctgB": _batch([("IS1", 1000, 498, 1000, "ctgB", 1000, 2, 504, 502, 502)]),
    }

    [locus] = builder.assemble(alignments, min_coverage=0.30, min_identity=0.0)

    assert sorted(_relation_summary(locus.passengers)) == [
        ("gene_ctgA_1", "INSIDE", 0, "NONE"), ("gene_ctgA_2", "INSIDE", 0, "NONE"),
        ("gene_ctgB_1", "OVERLAPPING_END", 0, "DISRUPTED")]


def test_a_passenger_exactly_the_overlap_gene_fraction_inside_the_target_is_inside_despite_float_rounding():
    # 99 of its 180 bp lie inside the IS ending at 600: exactly 0.55, though 0.55 * 180 is 99.00000000000001
    builder = _flank_builder({"ctgA": 10000}, [], {"ctgA": (501, 681)}, overlap_gene_fraction=0.55)

    [locus] = builder.assemble({"ctgA": _batch([_LOCAL_IS])})

    assert _relation_summary(locus.passengers) == [("gene_ctgA", "INSIDE", 0, "NONE")]


@pytest.mark.parametrize("strand, aln", [
    # A '+' IS aligns its first 300 of 500 bp up to 5 bp short of ctgA's end, so its last 200 bp run on past it
    (Strand.FORWARD, (0, 300)),
    # Read backwards, its last 300 bp end there, so its first 200 bp run on past it, upstream of it
    (Strand.REVERSE, (200, 500)),
])
def test_a_passenger_is_measured_against_where_the_target_ends_past_the_contig_end(strand, aln):
    # The gene from 960 to the contig end lies wholly inside the IS, which ends 200 bp past the alignment's end at
    # 995, not 35 of its 40 bp
    builder = _flank_builder({"ctgA": 1000}, [], {"ctgA": (960, 1000)}, overlap_gene_fraction=0.9)

    [locus] = builder.assemble({"ctgA": _batch([("IS1", 500, *aln, "ctgA", 1000, 695, 995, 300, 300)], [strand])})

    assert _relation_summary(locus.passengers) == [("gene_ctgA", "INSIDE", 0, "NONE")]


@pytest.mark.parametrize("lengths, strand, q_length, aln_a, aln_b, gene", [
    # '+': the IS runs from ctgA's 500 on into ctgB, where it aligns up to 1 bp short of ctgB's end with 205 bp left,
    # so the gene from 760 to ctgB's end lies wholly inside it, not 39 of its 40 bp
    ({"ctgA": 1000, "ctgB": 800}, Strand.FORWARD, 1500,
     (0, 498, 1000, 500, 998), (498, 1295, 800, 2, 799), ("ctgB", (760, 800))),
    # '+': its first 205 bp run back past ctgA's start, which is 1 bp before the first piece's alignment, so the
    # gene from ctgA's start to 40 lies wholly inside it
    ({"ctgA": 800, "ctgB": 1000}, Strand.FORWARD, 1500,
     (205, 1002, 800, 1, 798), (1002, 1500, 1000, 0, 498), ("ctgA", (0, 40))),
    # '-': read backwards it starts on ctgB and ends on ctgA, its last 205 bp running past ctgA's start
    ({"ctgA": 500, "ctgB": 1000}, Strand.REVERSE, 1205,
     (502, 1000, 500, 1, 499), (0, 502, 1000, 2, 504), ("ctgA", (0, 40))),
])
def test_a_passenger_at_a_stitched_targets_outer_end_is_measured_against_where_it_ends_past_the_contig_end(
        lengths, strand, q_length, aln_a, aln_b, gene):
    builder = _flank_builder(lengths, [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.FORWARD, overlap=0)],
                             {gene[0]: gene[1]}, overlap_gene_fraction=0.99)
    alignments = {
        c: _batch([("IS1", q_length, qs, qe, c, length, ts, te, te - ts, te - ts)], [strand])
        for c, (qs, qe, length, ts, te) in (("ctgA", aln_a), ("ctgB", aln_b))
    }

    [locus] = builder.assemble(alignments, min_coverage=0.30, min_identity=0.0)

    assert _relation_summary(locus.passengers) == [(f"gene_{gene[0]}", "INSIDE", 0, "NONE")]


# Pins of today's relations, ahead of moving their rules into one module (#108) ----------------------------------------
def _gene_builder(lengths, edges, genes, flank_budget=1, **builder_args):
    """
    genes: contig -> [(start, end, strand, frameshifts)] in start order, named gene_<contig>_<n> from 1. A gene's
    frameshifts are the positions pyfgs would give its mutations.
    """
    intervals = {c: IntervalBatch(np.array([g[0] for g in gs]), np.array([g[1] for g in gs]),
                                  np.array([g[2] for g in gs], dtype=np.int8)) for c, gs in genes.items()}
    features = {c: [GenomicFeature(f"gene_{c}_{n}", FeatureType.CDS, [LocationSegment(c, s, e, strand)])
                    for n, (s, e, strand, _) in enumerate(gs, 1)] for c, gs in genes.items()}
    pyfgs = {c: [SimpleNamespace(insertions=list(shifts), deletions=[],
                                 mutations=lambda seq, shifts=shifts: [SimpleNamespace(pos=p) for p in shifts])
                 for *_, shifts in gs] for c, gs in genes.items()}
    return _builder(lengths, edges, intervals=intervals, flank_budget=flank_budget, features=features, genes=pyfgs,
                    **builder_args)


def _full_summary(relations):
    return [(r.feature.id, r.spatial.name, r.distance_bp, r.topological_dist, r.orientation.name, r.effect)
            for r in relations]


@pytest.mark.parametrize("strand", [Strand.FORWARD, Strand.REVERSE])
def test_a_frameshift_within_5_bp_of_a_target_end_truncates_a_passenger_and_a_hop_0_flank(strand):
    # The IS runs from 400 to 600. The passenger's frameshift is 3 bp from 600 and the flank's 5 bp from it, each on
    # its own; a frameshift 6 bp from it truncates nothing
    builder = _gene_builder({"ctgA": 10000}, [], {"ctgA": [
        (450, 550, Strand.FORWARD, [597]), (605, 700, Strand.FORWARD, [605]), (800, 900, Strand.FORWARD, [606])]},
        flank_budget=2)

    [locus] = builder.assemble({"ctgA": _batch([_LOCAL_IS], [strand])})

    side = locus.downstream_flanks if strand == Strand.FORWARD else locus.upstream_flanks
    assert [(r.feature.id, r.spatial.name, r.effect) for r in locus.passengers + side] == [
        ("gene_ctgA_1", "INSIDE", Effect.TRUNCATED),
        ("gene_ctgA_2", "DOWNSTREAM" if strand == Strand.FORWARD else "UPSTREAM", Effect.TRUNCATED),
        ("gene_ctgA_3", "DOWNSTREAM" if strand == Strand.FORWARD else "UPSTREAM", Effect.NONE)]


def test_a_crossing_passenger_with_a_frameshift_at_the_target_end_is_both_disrupted_and_truncated():
    builder = _gene_builder({"ctgA": 10000}, [], {"ctgA": [(550, 800, Strand.FORWARD, [602])]})

    [locus] = builder.assemble({"ctgA": _batch([_LOCAL_IS])})

    assert _full_summary(locus.passengers) == [
        ("gene_ctgA_1", "OVERLAPPING_END", 0, 0, "SAME", Effect.DISRUPTED | Effect.TRUNCATED)]


def test_a_passenger_inside_the_target_at_the_overlap_gene_fraction_is_still_truncated_by_a_frameshift_at_its_end():
    builder = _gene_builder({"ctgA": 10000}, [], {"ctgA": [(500, 650, Strand.FORWARD, [601])]},
                            overlap_gene_fraction=0.5)

    [locus] = builder.assemble({"ctgA": _batch([_LOCAL_IS])})

    assert _full_summary(locus.passengers) == [("gene_ctgA_1", "INSIDE", 0, 0, "SAME", Effect.TRUNCATED)]


@pytest.mark.parametrize("is_strand, gene_strand, orientation", [
    (Strand.FORWARD, Strand.FORWARD, "SAME"),
    (Strand.FORWARD, Strand.REVERSE, "OPPOSITE"),
    (Strand.REVERSE, Strand.REVERSE, "SAME"),
    (Strand.REVERSE, Strand.FORWARD, "OPPOSITE"),
    (Strand.FORWARD, Strand.UNSTRANDED, "NONE"),
    (Strand.REVERSE, Strand.UNSTRANDED, "NONE"),
])
def test_a_relation_is_oriented_by_the_strands_of_its_gene_and_target(is_strand, gene_strand, orientation):
    # A passenger, a hop-0 flank and a flank on ctgB, which is entered on its own strand
    builder = _gene_builder({"ctgA": 1000, "ctgB": 1000},
                            [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.FORWARD, overlap=0),
                             Edge("ctgB", Strand.REVERSE, "ctgA", Strand.REVERSE, overlap=0)],
                            {"ctgA": [(100, 200, gene_strand, []), (450, 550, gene_strand, [])],
                             "ctgB": [(100, 200, gene_strand, [])]}, flank_budget=2)

    [locus] = builder.assemble({"ctgA": _batch([("IS1", 200, 0, 200, "ctgA", 1000, 400, 600, 200, 200)],
                                               [is_strand])})

    relations = locus.passengers + locus.upstream_flanks + locus.downstream_flanks
    assert sorted((r.feature.id, r.orientation.name) for r in relations) == [
        ("gene_ctgA_1", orientation), ("gene_ctgA_2", orientation), ("gene_ctgB_1", orientation)]


@pytest.mark.parametrize("is_strand, orientation", [(Strand.FORWARD, "OPPOSITE"), (Strand.REVERSE, "SAME")])
def test_a_flank_on_a_contig_entered_backwards_is_oriented_by_the_strand_it_is_read_on(is_strand, orientation):
    # ctgB is entered on its '-' strand, so its '+' gene is read on '-'
    builder = _gene_builder({"ctgA": 1000, "ctgB": 1000},
                            [Edge("ctgA", Strand.FORWARD, "ctgB", Strand.REVERSE, overlap=0),
                             Edge("ctgB", Strand.FORWARD, "ctgA", Strand.REVERSE, overlap=0)],
                            {"ctgB": [(700, 800, Strand.FORWARD, [])]})

    [locus] = builder.assemble({"ctgA": _batch([("IS1", 200, 0, 200, "ctgA", 1000, 400, 600, 200, 200)],
                                               [is_strand])})

    flanks = locus.downstream_flanks if is_strand == Strand.FORWARD else locus.upstream_flanks
    assert _full_summary(flanks) == [("gene_ctgB_1", "DOWNSTREAM" if is_strand == Strand.FORWARD else "UPSTREAM",
                                      600, 1, orientation, Effect.NONE)]


@pytest.mark.parametrize("fraction, passenger", [
    (None, ("OVERLAPPING_START", Effect.DISRUPTED)),
    # The passenger counts the 200 bp the IS runs on past ctgA's start, so all 55 bp of g0 lie inside; the flank
    # does not, so only 30 do
    (0.9, ("INSIDE", Effect.NONE)),
])
def test_quirk_a_crossing_gene_nesting_another_is_both_a_passenger_and_a_hop_0_flank(fraction, passenger):
    # #109: IS1's last 300 bp align at ctgA's 30-330, so its first 200 run on past ctgA's start. g0 from 5 to 60
    # crosses the IS start and nests g1 from 10 to 20, which leaves the gene ends unsorted, so the upstream search
    # reaches g0 too
    builder = _gene_builder({"ctgA": 10000}, [], {"ctgA": [(5, 60, Strand.FORWARD, []), (10, 20, Strand.FORWARD, [])]},
                            flank_budget=2, overlap_gene_fraction=fraction)

    [locus] = builder.assemble({"ctgA": _batch([("IS1", 500, 200, 500, "ctgA", 10000, 30, 330, 300, 300)])})

    assert [(r.feature.id, r.spatial.name, r.effect) for r in locus.passengers] == [("gene_ctgA_1", *passenger)]
    assert ("gene_ctgA_1", "OVERLAPPING_START", Effect.DISRUPTED) in [
        (r.feature.id, r.spatial.name, r.effect) for r in locus.upstream_flanks]
