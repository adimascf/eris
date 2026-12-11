import importlib.util
from pathlib import Path

import pytest

# The builder is a script, not part of the eris package
_SCRIPT = Path(__file__).parent.parent / "scripts" / "build_relation_truth.py"
_spec = importlib.util.spec_from_file_location("build_relation_truth", _SCRIPT)
truth_builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(truth_builder)

CURATED = (
    '"##Chr=""Chromosome"""\t\t\t\t\t\t\t\t\n'
    '#Chr\tStart\tEnd\tIS_name\tDownstream\tUpstream\tInside\tEffect\t\n'
    # + strand IS; the downstream tag is missing its leading 'E', as in the real table
    'NZ_chr\t1000\t2000\t"ISA;+"\t"C958_RS00002(geneB;+;partial;5bp)"\t"EC958_RS00001 (geneA;-;no partial;100bp)"'
    '\t*\tDisrupts\t\n'
    # - strand IS: downstream is to the left; the 'upstream' gene is curated on the wrong side
    'NZ_chr\t5000\t6000\t"ISB;-"\t"EC958_RS00003(geneC;+;no partial;50bp)"\t"EC958_RS00005(geneE;+;no partial;210bp)"'
    '\t*\tUpregulates\tBring new promoter activity\n'
    # Its upstream gene is ISB's transposase, next door
    'NZ_chr\t6000\t7000\t"ISC;+"\t*\t"EC958_RS00006(tnp;-;no partial;100bp)"\t*\ttranscriptional readthrough?\t\n'
)
GFF = "\n".join("\t".join(f) for f in [
    ("##gff-version 3",),
    ("NZ_chr", "RefSeq", "gene", "801", "900", ".", "-", ".", "locus_tag=EC958_RS00001;gene=geneA"),
    ("NZ_chr", "RefSeq", "CDS", "801", "900", ".", "-", "0", "locus_tag=EC958_RS00001;product=protein A"),
    ("NZ_chr", "RefSeq", "gene", "2006", "2500", ".", "+", ".", "locus_tag=EC958_RS00002;gene=geneB;partial=true;start_range=.,2006"),
    ("NZ_chr", "RefSeq", "gene", "4801", "4950", ".", "+", ".", "locus_tag=EC958_RS00003"),
    ("NZ_chr", "RefSeq", "gene", "4701", "4790", ".", "+", ".", "locus_tag=EC958_RS00005"),
    ("NZ_chr", "RefSeq", "gene", "5101", "5900", ".", "-", ".", "locus_tag=EC958_RS00006"),
]) + "\n"
BED = "chr\t1000\t2000\tISA_1\t0\t+\nchr\t5000\t6000\tISB_1\t0\t-\nchr\t6000\t7000\tISC_1\t0\t+\n"


@pytest.fixture
def built(tmp_path):
    (tmp_path / "curated.txt").write_text(CURATED)
    (tmp_path / "genes.gff").write_text(GFF)
    (tmp_path / "is.bed").write_text(BED)
    truth, review = truth_builder.build(truth_builder.read_curated(tmp_path / "curated.txt"), truth_builder.read_gff(tmp_path / "genes.gff"),
                              truth_builder.read_bed(tmp_path / "is.bed"))
    return {(r["is_id"], r["side"], r["locus_tag"]): r for r in truth}, review


def test_flank_sides_are_read_in_the_is_direction(built):
    truth, _ = built
    assert set(truth) == {
        ("ISA_1", "upstream", "EC958_RS00001"),
        ("ISA_1", "downstream", "EC958_RS00002"),  # tag repaired from 'C958_RS00002'
        ("ISB_1", "inside", "EC958_RS00006"),
        ("ISB_1", "downstream", "EC958_RS00003"),  # left of a - strand IS
        ("ISB_1", "downstream", "EC958_RS00005"),  # curated as upstream; the coordinates win
        ("ISC_1", "upstream", "EC958_RS00006"),
    }
    assert truth[("ISA_1", "downstream", "EC958_RS00002")]["distance_bp"] == 5
    assert truth[("ISB_1", "downstream", "EC958_RS00003")]["distance_bp"] == 50


def test_a_facing_partial_flank_is_disrupted(built):
    truth, _ = built
    assert truth[("ISA_1", "downstream", "EC958_RS00002")]["effect"] == "disrupted"
    assert truth[("ISA_1", "upstream", "EC958_RS00001")]["effect"] == "none"


def test_curated_effect_is_kept_but_does_not_decide_the_effect(built):
    truth, _ = built
    isb = truth[("ISB_1", "downstream", "EC958_RS00003")]
    assert (isb["curated_effect"], isb["effect"], isb["note"]) == ("Upregulates", "none", "Bring new promoter activity")
    isc = truth[("ISC_1", "upstream", "EC958_RS00006")]
    assert (isc["curated_effect"], isc["effect"]) == ("transcriptional readthrough?", "none")


def test_flank_overlapping_another_target_is_marked(built):
    truth, _ = built
    assert truth[("ISC_1", "upstream", "EC958_RS00006")]["overlaps_target"] == "ISB_1"
    assert truth[("ISA_1", "upstream", "EC958_RS00001")]["overlaps_target"] == ""


# The split-gene rule, on one + strand IS at [1000, 2000) ----------------------------------------------------------------
IS_START, IS_END = 1000, 2000
OTHER_TARGET = {("chr", 3000, 3500): ("ISX_1", "+")}


def cds(start, end, strand="+", partial=False, pseudo=False, open_start=False, open_end=False):
    return truth_builder.Cds("chr", start, end, strand, partial=partial, pseudo=pseudo or partial,
                             open_start=open_start, open_end=open_end)


def effect(gene, window=60):
    return truth_builder.split_effect(IS_START, IS_END, gene, window)


def test_a_cds_crossing_either_is_end_is_disrupted():
    assert effect(cds(900, 1100)) == "disrupted"
    assert effect(cds(1900, 2300, strand="-")) == "disrupted"


@pytest.mark.parametrize("gap", [0, 60])
def test_a_partial_facing_the_is_within_the_window_is_disrupted(gap):
    assert effect(cds(500, IS_START - gap, partial=True, open_end=True)) == "disrupted"
    assert effect(cds(IS_END + gap, 2500, partial=True, open_start=True)) == "disrupted"


def test_a_facing_partial_beyond_the_window_is_none():
    assert effect(cds(500, IS_START - 61, partial=True, open_end=True)) == "none"
    assert effect(cds(IS_END + 61, 2500, partial=True, open_start=True)) == "none"


def test_the_window_is_a_parameter():
    assert effect(cds(500, IS_START - 100, partial=True, open_end=True), window=120) == "disrupted"
    assert effect(cds(500, IS_START - 40, partial=True, open_end=True), window=30) == "none"


def test_a_partial_whose_open_end_faces_away_is_none():
    assert effect(cds(500, IS_START - 10, partial=True, open_start=True)) == "none"
    assert effect(cds(IS_END + 10, 2500, partial=True, open_end=True)) == "none"


def test_a_pseudo_cds_that_does_not_cross_an_end_is_none():
    # a frameshift or internal stop: pseudo, but complete at both ends
    assert effect(cds(500, IS_START - 5, pseudo=True)) == "none"


def test_the_rule_ignores_the_cds_strand():
    assert effect(cds(500, IS_START - 5, strand="-", partial=True, open_end=True)) == "disrupted"
    assert effect(cds(IS_END + 5, 2500, strand="-", partial=True, open_start=True)) == "disrupted"


def test_a_cds_overlapping_another_target_is_found_by_coordinates():
    this = ("chr", IS_START, IS_END)
    bed = {this: ("ISA_1", "+"), **OTHER_TARGET}
    assert truth_builder.overlapping_target(cds(2010, 3100), bed, exclude=this) == "ISX_1"
    assert truth_builder.overlapping_target(cds(1900, 2500), bed, exclude=this) == ""  # only this IS
    assert truth_builder.overlapping_target(cds(2010, 3000), bed, exclude=this) == ""  # touching is not overlapping


# Split-gene pieces the curator did not list ----------------------------------------------------------------------------
SPLIT_CURATED = (
    '#Chr\tStart\tEnd\tIS_name\tDownstream\tUpstream\tInside\tEffect\t\n'
    'NZ_chr\t1000\t2000\t"ISA;+"\t*\t"EC958_RS00001 (geneA;+;no partial;100bp)"\t*\tNo effect\t\n'
)
SPLIT_GFF = "\n".join("\t".join(f) for f in [
    ("NZ_chr", "RefSeq", "gene", "801", "900", ".", "+", ".", "locus_tag=EC958_RS00001"),
    ("NZ_chr", "RefSeq", "CDS", "801", "900", ".", "+", "0", "locus_tag=EC958_RS00001;product=protein A"),
    # The two pieces of a gene the IS split, on the strand opposite to the IS
    ("NZ_chr", "RefSeq", "pseudogene", "901", "998", ".", "-", ".",
     "locus_tag=EC958_RS00002;partial=true;pseudo=true;end_range=998,."),
    ("NZ_chr", "RefSeq", "CDS", "901", "998", ".", "-", "0",
     "locus_tag=EC958_RS00002;partial=true;pseudo=true;end_range=998,.;product=geneB piece"),
    ("NZ_chr", "RefSeq", "pseudogene", "1991", "2040", ".", "-", ".",
     "locus_tag=EC958_RS00003;partial=true;pseudo=true;start_range=.,1991"),
    ("NZ_chr", "RefSeq", "CDS", "1991", "2040", ".", "-", "0",
     "locus_tag=EC958_RS00003;partial=true;pseudo=true;start_range=.,1991;product=geneB piece"),
    # A CDS crossing the IS end that also overlaps the next target: listed, but not scored
    ("NZ_chr", "RefSeq", "gene", "1981", "2060", ".", "+", ".", "locus_tag=EC958_RS00004"),
    ("NZ_chr", "RefSeq", "CDS", "1981", "2060", ".", "+", "0", "locus_tag=EC958_RS00004;product=protein D"),
    # A tRNA gene crossing the IS end is not a CDS
    ("NZ_chr", "RefSeq", "gene", "1950", "2050", ".", "+", ".", "locus_tag=EC958_RS00005"),
    ("NZ_chr", "RefSeq", "tRNA", "1950", "2050", ".", "+", ".", "locus_tag=EC958_RS00005"),
]) + "\n"
SPLIT_BED = "chr\t1000\t2000\tISA_1\t0\t+\nchr\t2050\t3000\tISB_1\t0\t+\n"


def test_split_gene_pieces_the_curator_missed_are_added(tmp_path):
    (tmp_path / "curated.txt").write_text(SPLIT_CURATED)
    (tmp_path / "genes.gff").write_text(SPLIT_GFF)
    (tmp_path / "is.bed").write_text(SPLIT_BED)
    truth, _ = truth_builder.build(truth_builder.read_curated(tmp_path / "curated.txt"),
                                   truth_builder.read_gff(tmp_path / "genes.gff"),
                                   truth_builder.read_bed(tmp_path / "is.bed"))
    flanks = {(r["side"], r["locus_tag"]): (r["effect"], r["distance_bp"], r["overlaps_target"])
              for r in truth if r["is_id"] == "ISA_1" and r["side"] != "inside"}
    assert flanks == {
        ("upstream", "EC958_RS00001"): ("none", 100, ""),
        ("upstream", "EC958_RS00002"): ("disrupted", 2, ""),
        ("downstream", "EC958_RS00003"): ("disrupted", -10, ""),
        ("downstream", "EC958_RS00004"): ("disrupted", -20, "ISB_1"),
    }


def test_review_lists_side_swaps_and_unusual_effects_but_not_upregulates(built):
    _, review = built
    assert sorted((r["is_id"], r["reason"]) for r in review) == [
        ("ISB_1", "curated as upstream, coordinates say downstream"),
        ("ISC_1", 'curated effect is "transcriptional readthrough?"'),
    ]
