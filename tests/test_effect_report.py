import importlib.util
import sys
from pathlib import Path

from eris.constants import Context, Effect
from relation_scoring import ISCopy, score_relations
from test_relation_scoring import locus, placed, relation, truth

# The report is an assessment script, not part of the eris package
_SCRIPT = Path(__file__).parent.parent / "assess" / "effect_report.py"
_spec = importlib.util.spec_from_file_location("effect_report", _SCRIPT)
effect_report = importlib.util.module_from_spec(_spec)
sys.modules["effect_report"] = effect_report
_spec.loader.exec_module(effect_report)
Cds = effect_report.Cds

GROUPS = {"ISA": "grpA"}


def cds(start, end, strand="+", partial=False, open_start=False, open_end=False, replicon="chr", coding=True):
    return Cds(replicon, start, end, strand, partial=partial, pseudo=partial, open_start=open_start,
               open_end=open_end, coding=coding)


# Named literature loci ----------------------------------------------------------------------------------------------
NAMED = {"geneX": ("IS_grpA", ("T1", "T2"))}


def named(truths, loci, place):
    score = score_relations(truths, loci, GROUPS, place)
    return effect_report.named_calls(NAMED, truths, loci, GROUPS, place, score.effect)


def test_a_named_disruption_eris_calls_is_shown_with_no_cause():
    truths = [truth("upstream", "T1", 1000, 2000, effect="disrupted")]
    loci = [locus("ISA", up=[relation("g1", Context.UPSTREAM, effect=Effect.DISRUPTED)])]

    rows = named(truths, loci, placed(g1=(1000, 2000)))

    assert rows == [effect_report.NamedCall("geneX", "IS_grpA", "upstream", "T1", "DISRUPTED", "disrupted", "")]


def test_a_named_disruption_eris_misses_shows_its_call_and_the_cause_of_the_miss():
    truths = [truth("downstream", "T2", 5000, 6000, effect="disrupted")]
    loci = [locus("ISA", down=[relation("g2", Context.DOWNSTREAM, effect=Effect.NONE)])]

    rows = named(truths, loci, placed(g2=(5000, 6000)))

    assert rows == [effect_report.NamedCall("geneX", "IS_grpA", "downstream", "T2", "NONE", "disrupted", "rule")]


def test_a_named_relation_eris_does_not_report_says_so():
    truths = [truth("upstream", "T1", 1000, 2000, effect="disrupted")]

    rows = named(truths, [locus("ISA")], placed())

    assert rows == [effect_report.NamedCall("geneX", "IS_grpA", "upstream", "T1", "not reported", "disrupted",
                                            "no-gene")]


def test_a_named_locus_missing_from_the_truth_is_left_out():
    # e.g. the chromosome-only assembly has no plasmid IS
    truths = [truth("upstream", "OTHER", 1000, 2000, effect="disrupted")]
    assert named(truths, [locus("ISA")], placed()) == []


# Submitter cross-check ----------------------------------------------------------------------------------------------
def test_the_submitter_agreement_counts_rows_by_status_and_reason(tmp_path):
    path = tmp_path / "cross_check.tsv"
    path.write_text("status\treason\tis_id\n"
                    "agree\t\tIS1\n"
                    "agree\t\tIS2\n"
                    "truth_only\tsubmitter CDS is not pseudo\tIS3\n")

    agreement = effect_report.submitter_agreement(path)

    assert agreement == {("agree", ""): 2, ("truth_only", "submitter CDS is not pseudo"): 1}


# Split window -------------------------------------------------------------------------------------------------------
def test_a_wider_window_takes_in_a_facing_partial_piece_further_from_the_is():
    curated = [{"Chr": "chr", "Start": "1000", "End": "2000", "IS_name": "ISA", "Downstream": "*", "Upstream": "*",
                "Effect": "Disrupts"}]
    genes = {"T1": cds(2045, 2500, partial=True, open_start=True),  # 45 bp downstream, open end facing the IS
             "T2": cds(500, 910, partial=True, open_end=True)}  # 90 bp upstream
    bed = {("chr", 1000, 2000): ("ISA_1", "+")}

    assert effect_report.disrupted_by_window(curated, genes, bed, (30, 60, 120)) == {30: 0, 60: 1, 120: 2}


# Partial CDS next to IS (descriptive) -------------------------------------------------------------------------------
def test_the_closest_downstream_cds_on_the_is_strand_is_counted():
    copies = [ISCopy("ISA_1", "ISA", "chr", 1000, 2000, "+"), ISCopy("ISA_2", "ISA", "chr", 5000, 6000, "-")]
    genes = {
        "near_plus": cds(2100, 2500, partial=True),  # closest downstream of ISA_1
        "far_plus": cds(2600, 2900),
        "other_strand": cds(2010, 2090, strand="-", partial=True),  # skipped: wrong strand
        "near_minus": cds(4000, 4900, strand="-"),  # closest downstream of ISA_2, to its left
        "upstream_minus": cds(6100, 6500, strand="-", partial=True),  # upstream of ISA_2
    }

    enrichment = effect_report.partial_enrichment(genes, copies)

    assert (enrichment.adjacent_partial, enrichment.adjacent) == (1, 2)
    assert (enrichment.genome_partial, enrichment.genome) == (3, 5)


def test_a_cds_overlapping_the_is_end_by_a_few_bases_is_the_closest_but_one_inside_is_not():
    copies = [ISCopy("ISA_1", "ISA", "chr", 1000, 2000, "+")]
    genes = {"inside": cds(1500, 1900), "tail": cds(1990, 2400, partial=True), "next": cds(2500, 2900),
             "trna": cds(2000, 2050, coding=False)}

    enrichment = effect_report.partial_enrichment(genes, copies)

    assert (enrichment.adjacent_partial, enrichment.adjacent) == (1, 1)
    assert enrichment.genome == 3  # a gene with no CDS line is not a CDS


def test_a_cds_crossing_the_is_end_by_more_than_the_tolerance_is_skipped():
    copies = [ISCopy("ISA_1", "ISA", "chr", 1000, 2000, "+")]
    genes = {"crossing": cds(1900, 2400, partial=True), "next": cds(2500, 2900)}

    enrichment = effect_report.partial_enrichment(genes, copies)

    assert (enrichment.adjacent_partial, enrichment.adjacent) == (0, 1)


# Datasets -----------------------------------------------------------------------------------------------------------
def test_a_dataset_lists_the_files_it_is_missing(tmp_path):
    (tmp_path / "genome.fasta").write_text(">chr\nACGT\n")
    dataset = effect_report.Dataset("toy", "genome.fasta", "truth.tsv", "copies.bed", "genome.fasta")

    assert dataset.missing(tmp_path) == ["truth.tsv", "copies.bed"]
