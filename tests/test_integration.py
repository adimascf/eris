import pytest
from types import SimpleNamespace
from pathlib import Path
from typing import NamedTuple

from eris.cli import describe_input
from eris.io import GenomeAssembly, TargetDatabase
from eris.pipeline import Pipeline
from eris.constants import FeatureType
from eris.copy_number import CopyNumber
from isoforms import read_isoform_groups
from relation_scoring import (GenePlacer, GeneSequences, assignment_report, effect_report, is_cover, locus_group,
                              read_is_copies, read_truth, report, score_assignment, score_relations, tier_table)

DATA_DIR = Path("data")

# The benchmark data is large and kept out of git; skip these tests when it is absent
REQUIRED_FILES = [
    "IS.mmi",
    "EC958_complete_genome.fasta", "complete_ec958_IS.reanotated.sorted.bed",
    "contigs_shovill_simulated.gfa", "ec958_IS.reannotated.sorted.bed",
]
needs_data = pytest.mark.skipif(
    not all((DATA_DIR / f).exists() for f in REQUIRED_FILES),
    reason=f"integration data not found in {DATA_DIR}/",
)

def compute_metrics(truth_file: Path, eris_loci: list, groups: dict[str, str] | None = None, count: str = 'max',
                    column: str = 'copy_number'):
    """
    Evaluates the IS element copy counts against the ground truth. See `count_copies` for the arguments.
    """
    gt_counts, eris_counts = count_copies(truth_file, eris_loci, groups, count, column)

    # Calculate TP, FP, FN
    all_is = set(gt_counts.keys()).union(set(eris_counts.keys()))
    tp = fp = fn = 0

    for is_name in sorted(all_is):
        gt_c = gt_counts.get(is_name, 0)
        er_c = eris_counts.get(is_name, 0)

        # Copy-number-aware metric logic
        c_tp = min(gt_c, er_c)
        c_fp = max(0, er_c - gt_c)
        c_fn = max(0, gt_c - er_c)
        tp += c_tp
        fp += c_fp
        fn += c_fn

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1


def count_copies(truth_file: Path, eris_loci: list, groups: dict[str, str] | None = None,
                 count: str = 'max', column: str = 'copy_number') -> tuple[dict[str, int], dict[str, int]]:
    """
    Returns the (truth, eris) IS copy counts, keyed by IS name.

    If `groups` maps IS names to groups, counts are compared per group, and a name it does not list is its own group.
    With isoform groups (`read_isoform_groups`), a naming swap such as IS600 called where the truth has ISSd1 is not
    scored as an error; with IS families, unrelated members of one family also offset each other's errors.

    `count` sets how an IS's loci become a copy count: 'max' takes max(#loci, max copy number), which
    forgives a locus reported twice; 'sum' adds up every locus's copy number, as a user summing the report would;
    'hub' is 'sum' with each repeat hub counted once per group, a guard against near-identical names each
    reporting the same hub with the hub's copy number (#14). 'hub' needs `groups`.

    `column` picks the report column a locus's copy number is read from: 'copy_number' (anchor depth) or
    'copy_number_edges' (anchor link count).
    """
    # Parse Ground Truth
    gt_counts = {}
    with open(truth_file, 'r') as f:
        for line in f:
            if not line.strip(): continue
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                # Extract base name: 'ISEc23_1' -> 'ISEc23'
                is_name = parts[3].split('_')[0]
                gt_counts[is_name] = gt_counts.get(is_name, 0) + 1

    # Parse Eris Output
    eris_loci_dict = {}
    eris_depth = {}
    eris_sum = {}
    counted_hubs = set()

    for locus in eris_loci:
        if not locus.targets: continue
        
        # Extract base names from every target feature ID, e.g. 'IS30_1_stitched' -> 'IS30'.
        # A locus can hold several adjacent IS (IS26 then ISEc9 on pEC958); each one is a copy.
        is_names = {target.id.split(',')[0].split('_')[0] for target in locus.targets}

        for is_name in is_names:
            if is_name not in eris_loci_dict:
                eris_loci_dict[is_name] = set()
            eris_loci_dict[is_name].add(locus.id)

            copies = int(locus.fractional_depth) if column == 'copy_number' else locus.copy_number.edges
            # Track the max copy number estimate seen for this IS
            eris_depth[is_name] = max(eris_depth.get(is_name, 0), copies)
            if count == 'hub' and (hub := locus.copy_number.hub):
                if (groups.get(is_name, is_name), hub) in counted_hubs:
                    continue
                counted_hubs.add((groups.get(is_name, is_name), hub))
            eris_sum[is_name] = eris_sum.get(is_name, 0) + copies

    # Resolve Final Copy Counts for Eris
    eris_counts = {}
    for is_name in eris_loci_dict:
        # Eris copy count = max of the depth estimate OR the distinct physical loci anchored
        eris_counts[is_name] = max(len(eris_loci_dict[is_name]), eris_depth[is_name]) if count == 'max' else eris_sum.get(is_name, 0)

    # Sum the per-name counts within each group, after the per-name copy estimate above
    if groups:
        gt_counts, eris_counts = _sum_by_group(gt_counts, groups), _sum_by_group(eris_counts, groups)

    return gt_counts, eris_counts


def print_isoform_scores(truth_file: Path, eris_loci: list, groups: dict[str, str]) -> None:
    """
    Prints isoform-group P/R/F1 under each count for both copy-number columns. The benchmarks assert on copy_number
    (anchor depth); copy_number_edges (anchor link count) is printed beside it to compare the two (#47).
    """
    for column in ('copy_number', 'copy_number_edges'):
        for count in ('max', 'sum', 'hub'):
            print(f"isoform {count} {column:<17} P=%.3f R=%.3f F1=%.3f"
                  % compute_metrics(truth_file, eris_loci, groups, count, column))


def find_overlapping_claims(eris_loci: list, groups: dict[str, str]) -> list[tuple[str, str, str]]:
    """
    Returns (locus_a, locus_b, contig) for every two loci of the same group (see `count_copies`) whose targets claim overlapping
    sequence on a contig. Each region of the genome holds at most one copy of an IS, so one should never be reported twice.
    """
    claims = {}  # (group, contig) -> [(start, end, locus_id)]
    for locus in eris_loci:
        if not locus.targets: continue
        for target in locus.targets:
            name = target.id.split('_')[0]
            for seg in target.segments:
                claims.setdefault((groups.get(name, name), seg.contig), []).append((seg.start, seg.end, locus.id))

    overlaps = set()
    for (_, contig), spans in claims.items():
        spans.sort()
        for i, (_, end_a, id_a) in enumerate(spans):
            for start_b, _, id_b in spans[i + 1:]:
                if start_b >= end_a: break
                if id_a != id_b:
                    overlaps.add((*sorted((id_a, id_b)), contig))
    return sorted(overlaps)


def _sum_by_group(counts: dict[str, int], groups: dict[str, str]) -> dict[str, int]:
    summed = {}
    for name, n in counts.items():
        group = groups.get(name, name)
        summed[group] = summed.get(group, 0) + n
    return summed


@pytest.fixture(scope="module")
def target_db():
    # Only initialize the Minimap2 database once for the entire module to save time
    if not (DATA_DIR / "IS.mmi").exists():
        pytest.skip(f"target database not found in {DATA_DIR}/")
    return TargetDatabase(DATA_DIR / "IS.mmi", FeatureType.CDS, indexing_threads=1)


@pytest.fixture(scope="module")
def families(target_db):
    # Target names are '<name>_<family>_<group>', e.g. 'IS600_IS3_IS3'
    return {n.rsplit('_', 2)[0]: n.rsplit('_', 2)[1] for n in target_db.aligner.seq_names if n.count('_') >= 2}


@pytest.fixture(scope="module")
def isoform_groups():
    # The benchmarks score per isoform group, built by scripts/build_isoform_groups.py (docs/adr/0004)
    return read_isoform_groups()


# User mentioned EC958.fasta but that file only contains the chromosome.
# The actual complete genome (chromosome + plasmids) is EC958_complete_genome.fasta.
# The complete genome is FASTA, so it has no read depth: its copy numbers stand because every locus on it is in
# unique sequence (one copy), and no repeat hub needs depth to be counted.
BENCHMARKS = {
    "complete": ("EC958_complete_genome.fasta", "complete_ec958_IS.reanotated.sorted.bed"),
    # Fragmented graphs are incredibly messy, but eris should still achieve >85% recovery
    "fragmented": ("contigs_shovill_simulated.gfa", "ec958_IS.reannotated.sorted.bed"),
}

# Isoform groups whose summed copy count is still wrong, as {group: (truth, eris)}. Every other group must match the
# truth exactly. A group may get closer to its truth but never further away; update this table when one improves.
KNOWN_COUNT_ERRORS = {
    "complete": {"ISEc49": (0, 2), "ISSen1": (1, 0), "ISSen10": (1, 0)},
    "fragmented": {"IS1A": (3, 4), "ISEc49": (0, 2), "ISEc8": (1, 2), "ISSen1": (1, 0), "ISSen10": (1, 0)},
}


@pytest.fixture(scope="module", params=BENCHMARKS)
def benchmark(request, target_db):
    genome_file, truth_file = BENCHMARKS[request.param]
    # flank_budget=0 reports no flanks; it does not skip gene calling
    with Pipeline(target_db, flank_budget=0, mode='collapse', min_coverage=0.30) as pipeline:
        loci = list(pipeline(GenomeAssembly.from_file(DATA_DIR / genome_file)))
    return request.param, DATA_DIR / truth_file, loci


@needs_data
def test_benchmark_precision_recall(benchmark, families, isoform_groups):
    _, truth_file, loci = benchmark

    # Isoforms (e.g., IS1A vs IS1R) cross-map heavily in nucleotide space, so exact name matches are impossible;
    # score per isoform group, and report exact names and IS families for reference.
    print("exact-name P=%.3f R=%.3f F1=%.3f" % compute_metrics(truth_file, loci))
    print("family hub P=%.3f R=%.3f F1=%.3f" % compute_metrics(truth_file, loci, families, count='hub'))
    print_isoform_scores(truth_file, loci, isoform_groups)
    precision, recall, f1 = compute_metrics(truth_file, loci, isoform_groups, count='hub')

    # Score summed copy numbers, each hub once: the max-based count cannot see an IS reported twice
    assert f1 >= 0.94, f"Isoform F1 on summed copy numbers must be >= 0.94, got {f1:.3f}"


@needs_data
def test_benchmark_isoform_copy_counts_do_not_regress(benchmark, isoform_groups):
    # The F1 threshold hides a single double-counted IS (issue #1 scored 0.857); compare each isoform group instead
    name, truth_file, loci = benchmark
    gt_counts, eris_counts = count_copies(truth_file, loci, isoform_groups, count='sum')
    known = KNOWN_COUNT_ERRORS[name]

    worse = {}
    for group in sorted(set(gt_counts) | set(eris_counts)):
        truth, eris = gt_counts.get(group, 0), eris_counts.get(group, 0)
        allowed = abs(known[group][1] - known[group][0]) if group in known else 0
        if abs(eris - truth) > allowed:
            worse[group] = (truth, eris)
    assert worse == {}, f"(truth, eris) copy counts got worse; known errors are {known}"


@needs_data
def test_benchmark_reports_each_copy_once(benchmark, isoform_groups):
    _, _, loci = benchmark
    assert find_overlapping_claims(loci, isoform_groups) == []


# The simulated assembly's contigs as FASTA, without the graph: no F1 threshold, as recall drops without stitching
FRAGMENTED_FASTA = DATA_DIR / "contigs_shovill_simulated.fasta"


@needs_data
@pytest.mark.skipif(not FRAGMENTED_FASTA.exists(), reason=f"{FRAGMENTED_FASTA} not found")
def test_fragmented_fasta_warns_and_reports_no_stitched_loci_and_no_double_claims(target_db, isoform_groups):
    genome = GenomeAssembly.from_file(FRAGMENTED_FASTA)
    with Pipeline(target_db, flank_budget=0, mode='collapse', min_coverage=0.30) as pipeline:
        loci = list(pipeline(genome))

    _, warnings = describe_input(genome)
    assert any("stitching and cross-contig flank search are off" in w for w in warnings)
    assert any("reported as NA" in w for w in warnings)
    assert loci and [locus.id for locus in loci if any(len(t.segments) > 1 for t in locus.targets)] == []
    assert find_overlapping_claims(loci, isoform_groups) == []


# The real-read assembly collapses repeats that the simulated one keeps apart, including copies on the plasmids
REAL_READS = ("contigs_shovill_realfastq.gfa", "complete_ec958_IS.reanotated.sorted.bed")
needs_real_reads = pytest.mark.skipif(not (DATA_DIR / REAL_READS[0]).exists(),
                                      reason=f"real-read assembly not found in {DATA_DIR}/")


@pytest.fixture(scope="module")
def real_reads(target_db):
    with Pipeline(target_db, flank_budget=0, mode='collapse', min_coverage=0.30) as pipeline:
        return list(pipeline(GenomeAssembly.from_file(DATA_DIR / REAL_READS[0])))


@needs_data
@needs_real_reads
def test_real_reads_count_each_replicon_once(real_reads, families, isoform_groups):
    truth_file = DATA_DIR / REAL_READS[1]
    print("exact-name P=%.3f R=%.3f F1=%.3f" % compute_metrics(truth_file, real_reads))
    print("family hub P=%.3f R=%.3f F1=%.3f" % compute_metrics(truth_file, real_reads, families, count='hub'))
    print_isoform_scores(truth_file, real_reads, isoform_groups)
    precision, recall, f1 = compute_metrics(truth_file, real_reads, isoform_groups, count='hub')
    # Lower than the other assemblies: an IS629 copy offset a missed ISSen1 at family level (0.953) but not here
    assert f1 >= 0.93, f"Isoform F1 with each hub counted once must be >= 0.93, got {f1:.3f}"


@needs_data
@needs_real_reads
def test_real_reads_report_each_hub_once(real_reads, families, isoform_groups):
    # Near-identical names (IS26, IS15, IS15DI, IS15DIV) each stitched a path through the IS26 hub (#14)
    assert find_overlapping_claims(real_reads, isoform_groups) == []
    # ... and the hub is still reported, once per family, so no other IS6 or IS1 name claims it either:
    # IS6 through the IS26 hub, IS1 through the 200-270x IS1 contigs
    hubs = {"IS6": {"2421250", "2408206", "2421022"}, "IS1": {"2420366", "2060500", "2421094", "2421096", "2420860"}}
    claiming = {family: [locus.id for locus in real_reads
                         if any(families.get(t.id.split('_')[0]) == family and {s.contig for s in t.segments} & hub
                                for t in locus.targets)]
                for family, hub in hubs.items()}
    assert {family: len(ids) for family, ids in claiming.items()} == {"IS6": 1, "IS1": 1}


@needs_data
@needs_real_reads
def test_real_read_hubs_split_their_copies_by_depth_tier(real_reads):
    # Copies per depth tier, chromosome first, from the complete EC958 genome's annotation; none from the fallback
    expected = {"IS1A": (5, (3, 2)), "ISEc23": (4, (3, 1)), "ISEc9": (2, (1, 1)), "ISEc12": (4, (4,))}
    found = {}
    for locus in real_reads:
        for target in locus.targets:
            name = target.id.split('_')[0]
            if name in expected and (copies := locus.copy_number).hub and not copies.fallback:
                found.setdefault(name, set()).add((copies.estimate, tuple(n for n, _ in copies.tiers)))
    assert found == {name: {copies} for name, copies in expected.items()}


def test_compute_metrics_isoform_level_merges_only_naming_swaps(tmp_path):
    # Truth has one IS600 and one ISSd1, isoforms of each other; eris calls the shared node IS600 with 2 copies
    truth = tmp_path / "truth.bed"
    truth.write_text("chr\t0\t1266\tISSd1\t0\t+\nchr\t5000\t6265\tIS600\t0\t-\n")
    stitched = SimpleNamespace(id="locus_1", fractional_depth=2.0,
                               targets=[SimpleNamespace(id="IS600_IS3_IS3_stitched")])
    groups = read_isoform_groups()

    assert compute_metrics(truth, [stitched]) == (0.5, 0.5, 0.5)
    assert compute_metrics(truth, [stitched], groups=groups) == (1.0, 1.0, 1.0)

    # IS629 and ISSen1 share the IS3 family but not an isoform group: an extra IS629 must not offset a missed ISSen1
    truth.write_text("chr\t0\t1310\tISSen1\t0\t+\nchr\t5000\t6309\tIS629\t0\t-\n")
    extra = SimpleNamespace(id="locus_1", fractional_depth=2.0, targets=[SimpleNamespace(id="IS629_IS3_IS3")])
    assert compute_metrics(truth, [extra], groups=groups) == (0.5, 0.5, 0.5)


def test_count_copies_scores_the_edge_count_when_asked(tmp_path):
    # Anchor depth gives the hub 3 copies; the links reaching anchors give 2
    truth = tmp_path / "truth.bed"
    truth.write_text("".join(f"chr\t{i}000\t{i}768\tIS1A\t0\t+\n" for i in range(3)))
    hub = SimpleNamespace(id="locus_1", fractional_depth=3.0, copy_number=CopyNumber(3, 2, hub=frozenset({"h"})),
                          targets=[SimpleNamespace(id="IS1A_IS1_IS1")])

    assert count_copies(truth, [hub], count='sum') == ({"IS1A": 3}, {"IS1A": 3})
    assert count_copies(truth, [hub], count='sum', column='copy_number_edges') == ({"IS1A": 3}, {"IS1A": 2})
    assert compute_metrics(truth, [hub], column='copy_number_edges') == (1.0, 2 / 3, 0.8)


def test_find_overlapping_claims_flags_leftover_half_of_stitched_locus():
    # Issue #1: the first half of ISEc23 on ctgA was reported both inside the stitch and as a local locus
    def locus(id_, *segments):
        return SimpleNamespace(id=id_, targets=[SimpleNamespace(
            id="ISEc23_IS66_unknown", segments=[SimpleNamespace(contig=c, start=a, end=b) for c, a, b in segments])])

    stitched = locus("locus_stitched", ("ctgA", 0, 1326), ("ctgB", 0, 1135))
    leftover = locus("locus_local", ("ctgA", 0, 1326))
    elsewhere = locus("locus_other", ("ctgA", 2000, 3000))
    families = {"ISEc23": "IS66"}

    assert find_overlapping_claims([stitched, leftover, elsewhere], families) == [("locus_local", "locus_stitched", "ctgA")]
    assert find_overlapping_claims([stitched, elsewhere], families) == []


# Relation benchmark -------------------------------------------------------------------------------------------------
# Scores how eris relates each IS to its flanks against the EC958 truth, built by scripts/build_relation_truth.py.
# See docs/adr/0002-relation-benchmark-truth.md, docs/adr/0009-effect-truth-from-split-genes.md and
# tests/relation_scoring.py.
RELATION_TRUTH = DATA_DIR / "ec958_IS_cds_relations.tsv"
REFERENCE = DATA_DIR / "EC958_complete_genome.fasta"
RELATION_IS_COPIES = DATA_DIR / "complete_ec958_IS.reanotated.sorted.bed"  # a flank on any of them has no known effect
needs_relation_data = pytest.mark.skipif(
    not all(f.exists() for f in (DATA_DIR / "IS.mmi", RELATION_TRUTH, REFERENCE, RELATION_IS_COPIES,
                                 DATA_DIR / "contigs_shovill_simulated.gfa")),
    reason=f"relation benchmark data not found in {DATA_DIR}/",
)
RELATION_BENCHMARKS = {
    # assembly, the replicons its truth relations lie on
    "complete": ("EC958_complete_genome.fasta", None),
    "fragmented": ("contigs_shovill_simulated.gfa", {"HG941718.1"}),  # simulated from the chromosome only
}
RELATION_HOPS = 3  # eris's default
# A miss found with REACH_HOPS is put down to the budget, not to a wrong gene. Both runs use eris's default
# --max-flank-distance, so a gene beyond it is a 'gene' miss (FN_unreported), not a budget one
REACH_HOPS = 20

# Truth relations eris misses, as {(isoform group, side, locus tag): cause}. The cause is "budget" when a run with
# REACH_HOPS finds the relation, else "gene". A new miss fails, and so does a fixed one or one whose cause changes,
# until this table is updated, so the benchmark can only get better.
KNOWN_RELATION_MISSES = {
    "complete": {
        ("IS1A", "upstream", "EC958_RS30185"): "gene",
        ("IS1X1", "downstream", "EC958_RS30560"): "gene",
        ("IS1X1", "upstream", "EC958_RS30140"): "gene",
        ("IS2", "downstream", "EC958_RS30340"): "gene",
        ("IS26", "downstream", "EC958_RS26485"): "gene",
        ("IS26", "downstream", "EC958_RS29660"): "gene",
        # The IS's own transposase piece crossing its end, 217 of its 282 bp inside, is now the nearest flank (#109)
        ("IS3411", "downstream", "EC958_RS20830"): "budget",
        ("IS3411", "upstream", "EC958_RS29355"): "gene",
        ("IS600", "downstream", "EC958_RS28175"): "gene",
        ("IS609", "downstream", "EC958_RS10865"): "gene",
        ("IS609", "upstream", "EC958_RS10860"): "gene",
        # A split-gene piece the curated table did not list (#112); it crosses the BED end by 6 bp
        ("IS609", "upstream", "EC958_RS27125"): "gene",
        ("IS6100", "upstream", "EC958_RS29565"): "gene",
        ("ISEc22", "downstream", "EC958_RS29550"): "gene",
        ("ISEc23", "downstream", "EC958_RS01090"): "gene",
        ("ISEc23", "downstream", "EC958_RS11750"): "gene",
        ("ISEc52", "downstream", "EC958_RS28255"): "gene",
        ("ISEc53", "downstream", "EC958_RS25065"): "gene",
        # pEC958's IS at 37108-38748 is ISEc9 in the BED, no longer IS26_2
        ("ISEc9", "upstream", "EC958_RS29475"): "gene",
        ("ISSen1", "downstream", "EC958_RS24890"): "gene",
        ("ISSen1", "upstream", "EC958_RS29720"): "gene",
        ("ISSen10", "downstream", "EC958_RS20820"): "gene",
        ("ISSen10", "upstream", "EC958_RS20825"): "gene",  # split-gene piece (#112)
        ("ISSen10", "upstream", "EC958_RS20830"): "gene",
    },
    "fragmented": {
        ("IS100", "upstream", "EC958_RS30525"): "gene",
        ("IS1X1", "downstream", "EC958_RS29430"): "gene",
        ("IS1X1", "downstream", "EC958_RS30560"): "gene",
        ("IS1X1", "upstream", "EC958_RS30140"): "gene",
        ("IS2", "downstream", "EC958_RS30340"): "gene",
        ("IS3411", "downstream", "EC958_RS20830"): "gene",
        ("IS600", "upstream", "EC958_RS16650"): "gene",
        ("IS609", "downstream", "EC958_RS10865"): "gene",
        ("IS609", "upstream", "EC958_RS10860"): "gene",
        ("IS609", "upstream", "EC958_RS27125"): "gene",  # split-gene piece (#112)
        ("IS682", "upstream", "EC958_RS30005"): "gene",
        ("ISEc22", "downstream", "EC958_RS29550"): "gene",
        ("ISEc52", "downstream", "EC958_RS28255"): "gene",
        ("ISEc53", "downstream", "EC958_RS25065"): "gene",
        ("ISSen1", "downstream", "EC958_RS24890"): "gene",
        ("ISSen1", "upstream", "EC958_RS29720"): "gene",
        ("ISSen10", "downstream", "EC958_RS20820"): "gene",
        ("ISSen10", "upstream", "EC958_RS20825"): "gene",  # split-gene piece (#112)
        ("ISSen10", "upstream", "EC958_RS20830"): "gene",
    },
}
# Found relations whose eris gene does not have the RefSeq CDS's sequence; checked on the complete genome only.
# EC958_RS24680 is IS600's transposase, one CDS read through a programmed frameshift; eris calls one of its two ORFs,
# which covers too little of it. ISEc52 finds it as its upstream flank since adjacent IS copies are separate loci (#57).
KNOWN_NUCLEOTIDE_MISMATCHES = {("ISEc52", "upstream", "EC958_RS24680")}


def assert_unchanged(found, known, table: str):
    """A ratchet: what was found must equal the known table, so fixes get noticed as well as regressions."""
    assert found == known, f"eris changed; if it got better, update {table}"


@pytest.fixture(scope="module")
def placer():
    return GenePlacer(REFERENCE)


_ERIS_RUNS = {}


def run_eris_with_genes(genome_file: str, target_db, placer, mode: str = 'collapse'):
    """
    eris's loci at RELATION_HOPS and REACH_HOPS in one resolution mode, every gene it called, and a cached `place` for
    them; computed once per assembly and mode for the relation and assignment benchmarks. Gene calls depend on neither
    the hops budget nor the mode, so both modes share the genes and their placements.
    """
    if genome_file not in _ERIS_RUNS:
        genes, placements = GeneSequences(), {}

        def place(gene_id):
            if gene_id not in placements:
                placements[gene_id] = placer.place(genes.by_id[gene_id])
            return placements[gene_id]

        _ERIS_RUNS[genome_file] = GenomeAssembly.from_file(DATA_DIR / genome_file), {}, genes, place
    genome, runs_by_mode, genes, place = _ERIS_RUNS[genome_file]
    if mode not in runs_by_mode:
        runs = runs_by_mode[mode] = {}
        for budget in (RELATION_HOPS, REACH_HOPS):
            with Pipeline(target_db, flank_budget=budget, mode=mode, min_coverage=0.30) as pipeline:
                runs[budget] = list(pipeline(genome, genes))
    return genome, runs_by_mode[mode], genes, place


@pytest.fixture(scope="module", params=RELATION_BENCHMARKS)
def relation_benchmark(request, target_db, families, isoform_groups, placer):
    genome_file, replicons = RELATION_BENCHMARKS[request.param]
    genome, runs, genes, place = run_eris_with_genes(genome_file, target_db, placer)

    truths = read_truth(RELATION_TRUTH, isoform_groups, replicons)
    score = score_relations(truths, runs[RELATION_HOPS], isoform_groups, place, reach_loci=runs[REACH_HOPS],
                            genes=genes.by_id, cover=is_cover(genome, placer, isoform_groups),
                            copies=read_is_copies(RELATION_IS_COPIES, isoform_groups, replicons))
    by_family = score_relations(read_truth(RELATION_TRUTH, families, replicons), runs[RELATION_HOPS], families, place)
    print(f"\n{request.param}:\n{report(score, by_family)}")
    return request.param, score


@pytest.mark.slow
@needs_relation_data
def test_relation_misses_do_not_change(relation_benchmark):
    name, score = relation_benchmark
    assert_unchanged(score.miss_causes, KNOWN_RELATION_MISSES[name], "KNOWN_RELATION_MISSES")


@pytest.mark.slow
@needs_relation_data
def test_matched_flank_sequences_do_not_change(relation_benchmark):
    name, score = relation_benchmark
    if name != "complete":
        pytest.skip("the nucleotide check is ratcheted on the complete genome only")
    assert_unchanged(score.nucleotide_mismatches, KNOWN_NUCLEOTIDE_MISMATCHES, "KNOWN_NUCLEOTIDE_MISMATCHES")


# Effect benchmark (#117) -------------------------------------------------------------------------------------------
# Scores eris's DISRUPTED calls against the truth's `disrupted`, as assess/effect_report.py does (#116), on every
# reported flank (#115). See docs/adr/0009-effect-truth-from-split-genes.md.
class EffectBenchmark(NamedTuple):
    assembly: str  # paths are relative to DATA_DIR
    truth: str
    copies: str  # the truth IS copies, a BED
    reference: str  # what eris's genes are placed on
    replicons: set[str] | None = None  # the replicons the assembly covers; None for all
    synthetic: bool = False  # score only the loci of the inserted IS: those already in EC958 have no truth there


_EC958 = ("ec958_IS_cds_relations.tsv", "complete_ec958_IS.reanotated.sorted.bed", "EC958_complete_genome.fasta")
_SYNTHETIC = "synthetic/ec958_synthetic"
EFFECT_BENCHMARKS = {
    "complete": EffectBenchmark("EC958_complete_genome.fasta", *_EC958),
    "fragmented": EffectBenchmark("contigs_shovill_simulated.gfa", *_EC958, replicons={"HG941718.1"}),
    "real": EffectBenchmark("contigs_shovill_realfastq.gfa", *_EC958),
    "synthetic": EffectBenchmark(f"{_SYNTHETIC}.fasta", f"{_SYNTHETIC}_effect_truth.tsv",
                                 f"{_SYNTHETIC}_insertions.bed", f"{_SYNTHETIC}.fasta", synthetic=True),
}
# Floors for (precision, recall), at their values when #131 landed; raise them as eris improves. Precision is over
# reported flanks, recall over truth disrupted relations (EffectScore). The open-frame rule (#126, ADR 0010) traded
# precision for recall: F1 rose from 0.587 to 0.659 on the complete genome, 0.562 to 0.575 fragmented and 0.598 to
# 0.609 on the real reads, and fell from 0.899 to 0.896 on the synthetic set. Applying it across links too (#131)
# raised F1 from 0.575 to 0.664 fragmented and 0.609 to 0.640 on the real reads, whose precision dipped from 0.596 to
# 0.582; the complete genome and synthetic set have no links, so did not move.
MIN_EFFECT = {
    "complete": (30 / 46, 30 / 45),
    "fragmented": (27 / 42, 24 / 35),
    "real": (32 / 55, 32 / 45),
    # Recall is per disrupted gene (#122), found when eris disrupts either of its two pieces: a piece a few bp long,
    # left where scripts/build_synthetic_insertions.py puts the IS near a gene's end, is too short for a gene call.
    # Per piece it is 98 / 156. In all 5 missed genes pyfgs calls no gene on the longer piece, the one a miss is
    # tagged from. Of the 15 false calls, 3 are gene-model and 12 are open-frame calls on intact genes 1-37 bp
    # from the IS, whose start has no strong Shine-Dalgarno motif (rule).
    "synthetic": (91 / 106, 73 / 78),
}
# Every false call ('FP', (isoform group, side, eris gene id)) and miss ('FN', (isoform group, side, locus tag)) with
# its cause, one of EFFECT_CAUSES. A new error fails, and so does a fixed one or one whose cause changes, until this
# table is updated.
# The literature loci: fimB (Totsika et al. 2011) at ISEc53 is a hit on every assembly since #126. pyfgs starts its
# 3' piece, EC958_RS25080, 48 bp past the IS, and the open-frame rule disrupts it; it calls no gene for the 198 bp 5'
# piece, EC958_RS25065 (no-gene), though on the real reads it does find the 5' piece. catB4 (same paper) at IS26_7,
# EC958_RS26485, is a no-gene miss on the complete genome and a gene-model miss on the real reads; the simulated reads
# cover the chromosome only.
# tssM (Cummins et al. 2023) at ISEc12_3, EC958_RS15715 and EC958_RS15730, is a hit everywhere: it must stay out.
KNOWN_EFFECT_ERRORS = {
    "complete": {
        ("FN", ("IS1A", "upstream", "EC958_RS30185"), "no-gene"),
        ("FN", ("IS26", "downstream", "EC958_RS26485"), "no-gene"),
        ("FN", ("IS26", "downstream", "EC958_RS29660"), "no-gene"),
        ("FN", ("IS609", "downstream", "EC958_RS10865"), "is-strand"),
        ("FN", ("IS609", "upstream", "EC958_RS10860"), "is-strand"),
        ("FN", ("IS609", "upstream", "EC958_RS27125"), "no-gene"),
        ("FN", ("IS682", "upstream", "EC958_RS30005"), "rule"),
        ("FN", ("ISEc22", "downstream", "EC958_RS29550"), "no-gene"),
        ("FN", ("ISEc23", "downstream", "EC958_RS01090"), "no-gene"),
        ("FN", ("ISEc23", "downstream", "EC958_RS11750"), "no-gene"),
        ("FN", ("ISEc38", "downstream", "EC958_RS27210"), "rule"),
        ("FN", ("ISEc53", "downstream", "EC958_RS25065"), "no-gene"),
        ("FN", ("ISEc9", "upstream", "EC958_RS29475"), "no-gene"),
        ("FN", ("ISSen10", "downstream", "EC958_RS20820"), "gene-model"),
        ("FN", ("ISSen10", "upstream", "EC958_RS20825"), "rule"),
        ("FP", ("IS1A", "downstream", "HG941719.1_121154_121318"), "rule"),
        ("FP", ("IS1A", "downstream", "HG941719.1_67687_68160"), "rule"),
        ("FP", ("IS200", "downstream", "HG941718.1_2140034_2142442"), "gene-model"),
        ("FP", ("IS21", "downstream", "HG941718.1_4174702_4175097"), "rule"),
        ("FP", ("IS26", "downstream", "HG941719.1_104810_105502"), "gene-model"),
        ("FP", ("ISEc12", "downstream", "HG941718.1_4974434_4974547"), "rule"),
        ("FP", ("ISEc12", "upstream", "HG941718.1_4971627_4971881"), "is-end"),
        ("FP", ("ISEc20", "downstream", "HG941718.1_2250432_2250710"), "rule"),
        ("FP", ("ISEc20", "upstream", "HG941718.1_2248647_2248880"), "rule"),
        ("FP", ("ISEc23", "upstream", "HG941719.1_133863_134918"), "rule"),
        ("FP", ("ISEc49", "downstream", "HG941718.1_4160353_4160985"), "no-copy"),
        ("FP", ("ISEc49", "downstream", "HG941718.1_4161807_4162394"), "no-copy"),
        ("FP", ("ISEc49", "upstream", "HG941718.1_4161108_4161491"), "no-copy"),
        ("FP", ("ISEc49", "upstream", "HG941718.1_4163445_4164032"), "no-copy"),
        ("FP", ("ISEc52", "downstream", "HG941718.1_4944364_4944777"), "gene-model"),
        ("FP", ("ISEc9", "upstream", "HG941719.1_38750_38980"), "rule"),
    },
    "fragmented": {
        ("FN", ("IS100", "upstream", "EC958_RS30525"), "no-gene"),
        ("FN", ("IS609", "downstream", "EC958_RS10865"), "is-strand"),
        ("FN", ("IS609", "upstream", "EC958_RS10860"), "is-strand"),
        ("FN", ("IS609", "upstream", "EC958_RS27125"), "is-strand"),
        ("FN", ("IS682", "upstream", "EC958_RS30005"), "no-gene"),
        ("FN", ("ISEc22", "downstream", "EC958_RS29550"), "no-gene"),
        ("FN", ("ISEc23", "downstream", "EC958_RS11750"), "gene-model"),
        ("FN", ("ISEc38", "downstream", "EC958_RS27210"), "rule"),
        ("FN", ("ISEc53", "downstream", "EC958_RS25065"), "no-gene"),
        ("FN", ("ISSen10", "downstream", "EC958_RS20820"), "gene-model"),
        ("FN", ("ISSen10", "upstream", "EC958_RS20825"), "rule"),
        ("FP", ("IS200", "downstream", "1244018_138_395"), "is-end"),
        ("FP", ("IS21", "downstream", "1244656_15410_15805"), "rule"),
        ("FP", ("IS3411", "downstream", "1245106_3433_3738"), "rule"),
        ("FP", ("IS600", "upstream", "1243600_194_367"), "rule"),
        ("FP", ("ISEc12", "downstream", "1244454_398_511"), "rule"),
        ("FP", ("ISEc12", "upstream", "1233030_2_316"), "is-end"),
        ("FP", ("ISEc20", "downstream", "1244402_15234_15512"), "rule"),
        ("FP", ("ISEc20", "upstream", "1244402_17064_17297"), "rule"),
        ("FP", ("ISEc22", "upstream", "1242486_1_270"), "rule"),
        ("FP", ("ISEc49", "downstream", "1244656_1061_1693"), "no-copy"),
        ("FP", ("ISEc49", "downstream", "1244656_2515_3102"), "no-copy"),
        ("FP", ("ISEc49", "upstream", "1244656_1816_2199"), "no-copy"),
        ("FP", ("ISEc49", "upstream", "1244656_4153_4740"), "no-copy"),
        ("FP", ("ISEc52", "downstream", "1244890_87_500"), "gene-model"),
        ("FP", ("ISEc8", "upstream", "1242486_1_270"), "rule"),
    },
    "real": {
        ("FN", ("IS100", "upstream", "EC958_RS30525"), "no-gene"),
        ("FN", ("IS1A", "upstream", "EC958_RS30185"), "no-gene"),
        ("FN", ("IS26", "downstream", "EC958_RS26485"), "gene-model"),
        ("FN", ("IS609", "downstream", "EC958_RS10865"), "is-strand"),
        ("FN", ("IS609", "upstream", "EC958_RS10860"), "is-strand"),
        ("FN", ("IS609", "upstream", "EC958_RS27125"), "no-gene"),
        ("FN", ("IS682", "upstream", "EC958_RS30005"), "no-gene"),
        ("FN", ("ISEc12", "downstream", "EC958_RS07600"), "rule"),
        ("FN", ("ISEc22", "downstream", "EC958_RS29550"), "no-gene"),
        ("FN", ("ISEc23", "downstream", "EC958_RS11750"), "gene-model"),
        ("FN", ("ISEc38", "downstream", "EC958_RS27210"), "rule"),
        ("FN", ("ISSen10", "downstream", "EC958_RS20820"), "rule"),
        ("FN", ("ISSen10", "upstream", "EC958_RS20825"), "rule"),
        ("FP", ("IS1A", "downstream", "2420362_89_253"), "rule"),
        ("FP", ("IS1A", "downstream", "2421014_88_561"), "rule"),
        ("FP", ("IS200", "downstream", "2420946_98_316"), "gene-model"),
        ("FP", ("IS21", "downstream", "2419960_4558_4953"), "rule"),
        ("FP", ("IS26", "downstream", "2418527_1611_2303"), "gene-model"),
        ("FP", ("IS3411", "downstream", "2420468_1_114"), "rule"),
        ("FP", ("IS600", "upstream", "2419478_18524_18697"), "rule"),
        ("FP", ("ISEc12", "downstream", "2314170_92_205"), "rule"),
        ("FP", ("ISEc12", "downstream", "2339717_2_106"), "is-end"),
        ("FP", ("ISEc12", "upstream", "2420380_1_165"), "is-end"),
        ("FP", ("ISEc20", "downstream", "2419762_12570_12848"), "rule"),
        ("FP", ("ISEc20", "upstream", "2419762_14400_14633"), "rule"),
        ("FP", ("ISEc22", "upstream", "2418702_582_809"), "rule"),
        ("FP", ("ISEc23", "downstream", "2419876_9211_9843"), "rule"),
        ("FP", ("ISEc23", "upstream", "2421212_6881_8077"), "gene-model"),
        ("FP", ("ISEc49", "downstream", "2419876_7802_8389"), "no-copy"),
        ("FP", ("ISEc49", "downstream", "2419876_9211_9843"), "no-copy"),
        ("FP", ("ISEc49", "upstream", "2419876_6209_6751"), "no-copy"),
        ("FP", ("ISEc49", "upstream", "2419876_8705_9088"), "no-copy"),
        ("FP", ("ISEc52", "downstream", "2416193_8410_8823"), "is-end"),
        ("FP", ("ISEc52", "downstream", "2420282_1_237"), "gene-model"),
        ("FP", ("ISEc8", "upstream", "2418702_582_809"), "rule"),
        ("FP", ("ISEc9", "downstream", "2420354_947_2092"), "rule"),
    },
    "synthetic": {
        # Each miss is a gene, keyed by its longer piece
        ("FN", ("IS10R", "downstream", "EC958_RS05155"), "no-gene"),
        ("FN", ("IS481", "downstream", "EC958_RS14460"), "no-gene"),
        ("FN", ("IS911", "downstream", "EC958_RS06440"), "no-gene"),
        ("FN", ("IS911", "downstream", "EC958_RS22570"), "no-gene"),
        ("FN", ("ISL3", "upstream", "EC958_RS04775"), "no-gene"),
        ("FP", ("IS10R", "downstream", "HG941718.1_synthetic_626609_627394"), "rule"),
        ("FP", ("IS256", "downstream", "HG941718.1_synthetic_2632546_2633088"), "rule"),
        ("FP", ("IS257R1", "downstream", "HG941718.1_synthetic_4343072_4345486"), "rule"),
        ("FP", ("IS257R1", "upstream", "HG941718.1_synthetic_4812731_4814509"), "gene-model"),
        ("FP", ("IS679", "downstream", "HG941718.1_synthetic_3135773_3138007"), "rule"),
        ("FP", ("IS679", "upstream", "HG941718.1_synthetic_2975549_2976301"), "gene-model"),
        ("FP", ("IS903", "upstream", "HG941718.1_synthetic_1834887_1835327"), "rule"),
        ("FP", ("IS903", "upstream", "HG941718.1_synthetic_3871786_3872145"), "rule"),
        ("FP", ("IS903", "upstream", "HG941718.1_synthetic_4690452_4691222"), "rule"),
        ("FP", ("IS91", "downstream", "HG941718.1_synthetic_1785779_1786144"), "rule"),
        ("FP", ("IS91", "downstream", "HG941718.1_synthetic_468399_469526"), "rule"),
        ("FP", ("IS91", "downstream", "HG941718.1_synthetic_4922136_4922291"), "gene-model"),
        ("FP", ("IS91", "downstream", "HG941718.1_synthetic_818215_819006"), "rule"),
        ("FP", ("IS911", "downstream", "HG941718.1_synthetic_4909709_4909786"), "rule"),
        ("FP", ("IS911", "upstream", "HG941718.1_synthetic_1318615_1320216"), "rule"),
    },
}
_PLACERS: dict[str, GenePlacer] = {}


@pytest.fixture(scope="module", params=EFFECT_BENCHMARKS)
def effect_benchmark(request, target_db, isoform_groups, placer):
    b = EFFECT_BENCHMARKS[request.param]
    missing = [f for f in ("IS.mmi", b.assembly, b.truth, b.copies, b.reference) if not (DATA_DIR / f).exists()]
    if missing:
        pytest.skip(f"effect benchmark data not found in {DATA_DIR}/: {missing}")
    if DATA_DIR / b.reference == REFERENCE:
        reference_placer = placer
    else:
        if b.reference not in _PLACERS:
            _PLACERS[b.reference] = GenePlacer(DATA_DIR / b.reference)
        reference_placer = _PLACERS[b.reference]
    genome, runs, genes, place = run_eris_with_genes(b.assembly, target_db, reference_placer)

    loci = runs[RELATION_HOPS]
    copies = read_is_copies(DATA_DIR / b.copies, isoform_groups, b.replicons)
    if b.synthetic:
        inserted = {c.group for c in copies}
        loci = [locus for locus in loci if locus_group(locus, isoform_groups) in inserted]
    score = score_relations(read_truth(DATA_DIR / b.truth, isoform_groups, b.replicons), loci, isoform_groups, place,
                            genes=genes.by_id, cover=is_cover(genome, reference_placer, isoform_groups), copies=copies)
    print(f"\n{request.param}:\n" + "\n".join(effect_report(score.effect)))
    return request.param, score.effect


@pytest.mark.slow
def test_effect_precision_and_recall_do_not_regress(effect_benchmark):
    name, effect = effect_benchmark
    min_precision, min_recall = MIN_EFFECT[name]
    assert effect.precision >= min_precision, f"effect precision {effect.precision:.3f} fell below {min_precision:.3f}"
    assert effect.recall >= min_recall, f"effect recall {effect.recall:.3f} fell below {min_recall:.3f}"


@pytest.mark.slow
def test_effect_errors_do_not_change(effect_benchmark):
    name, effect = effect_benchmark
    assert_unchanged(set(effect.errors), KNOWN_EFFECT_ERRORS[name], "KNOWN_EFFECT_ERRORS")


# Assignment benchmark (#52) -----------------------------------------------------------------------------------------
# Scores how eris assigns its own gene calls to IS sides, leaving gene calling out: the expected flank on each side of
# each truth IS copy (from the BED) is the nearest eris gene on the reference. See score_assignment.
ASSIGNMENT_BENCHMARKS = {
    # assembly, truth IS copies, the replicons they lie on
    "complete": ("EC958_complete_genome.fasta", "complete_ec958_IS.reanotated.sorted.bed", None),
    "fragmented": ("contigs_shovill_simulated.gfa", "ec958_IS.reannotated.sorted.bed", {"HG941718.1"}),
    "real": ("contigs_shovill_realfastq.gfa", "complete_ec958_IS.reanotated.sorted.bed", None),
}
# Every assignment error per (assembly, resolution mode), as {((isoform group, side, eris gene), cause)}, scored with
# the own_copy universe (ADR 0005). A new error fails, and so does a fixed one or one whose cause changes, until this
# table is updated. On the complete genome every error is eris's: IS609_1 read on the wrong strand (FP/FN_side);
# ISSen1 and ISSen10 not found, and ISEc49 called where the BED has no IS;
# ISCfr4's alignment stops 119 bp short, so a piece of its own transposase is reported as a flank (FP_not_nearest).
# In collapse mode an ISEc8 hub's middle branch (#62) reaches the IS682 gene on a loop carrying it inside one copy,
# which the truth counts as ISEc22's flank, not ISEc8's (FP_group).
# On the fragmented assembly the truth's nearest gene downstream of ISEc52_2, 1236636_1_156, is a partial call of the
# gene the IS end disrupts, cut short by its contig's end where 1236636 overlaps the IS's last piece, 1245052. It
# crosses only the junction between those two stitched pieces, so it is a passenger (#101); eris reports the same gene
# as its call on 1245052, 1245052_108_566, which crosses the IS's outer end (FN_unreported, FP_not_nearest).
KNOWN_ASSIGNMENT_ERRORS = {
    ("complete", "collapse"): {
        (("IS609", "downstream", "HG941718.1_2104066_2104614"), "FN_side"),
        (("IS609", "upstream", "HG941718.1_2103359_2103856"), "FN_side"),
        (("ISSen1", "downstream", "HG941718.1_4977172_4977423"), "FN_undetected"),
        (("ISSen1", "upstream", "HG941718.1_4976210_4976368"), "FN_undetected"),
        (("ISSen10", "downstream", "HG941718.1_4155982_4156059"), "FN_undetected"),
        (("ISSen10", "upstream", "HG941718.1_4156672_4158180"), "FN_undetected"),
        (("ISCfr4", "downstream", "HG941718.1_1365823_1366380"), "FP_not_nearest"),
        (("ISEc49", "downstream", "HG941718.1_4160353_4160985"), "FP_overcall"),
        (("ISEc49", "downstream", "HG941718.1_4161807_4162394"), "FP_overcall"),
        (("ISEc49", "upstream", "HG941718.1_4161108_4161491"), "FP_overcall"),
        (("ISEc49", "upstream", "HG941718.1_4163445_4164032"), "FP_overcall"),
        (("IS609", "downstream", "HG941718.1_2103359_2103856"), "FP_side"),
        (("IS609", "upstream", "HG941718.1_2104066_2104614"), "FP_side"),
    },
    ("fragmented", "collapse"): {
        (("IS600", "upstream", "1242602_126_1277"), "FN_group"),
        (("ISEc52", "upstream", "1206755_158_400"), "FN_group"),
        (("IS609", "downstream", "1244458_193_717"), "FN_side"),
        (("IS609", "upstream", "1244578_149_646"), "FN_side"),
        (("IS3411", "downstream", "1245106_115_594"), "FN_undetected"),
        (("ISSen1", "downstream", "1245024_2279_2530"), "FN_undetected"),
        (("ISSen1", "upstream", "1245024_1317_1475"), "FN_undetected"),
        (("ISSen10", "downstream", "1245106_3322_3399"), "FN_undetected"),
        (("ISSen10", "upstream", "1245106_1201_2709"), "FN_undetected"),
        (("ISEc52", "downstream", "1236636_1_156"), "FN_unreported"),
        (("IS3411", "downstream", "1245106_3322_3399"), "FP_group"),
        (("IS3411", "upstream", "1245106_1201_2709"), "FP_group"),
        (("ISEc8", "upstream", "1244674_144_1244"), "FP_group"),
        (("IS30", "downstream", "1242602_3_80"), "FP_not_nearest"),
        (("IS600", "upstream", "1243600_194_367"), "FP_not_nearest"),
        (("ISCfr4", "downstream", "1245002_71591_72175"), "FP_not_nearest"),
        (("ISEc8", "upstream", "1242486_1_270"), "FP_not_nearest"),
        (("ISEc52", "downstream", "1245052_108_566"), "FP_not_nearest"),
        (("ISEc49", "downstream", "1244656_1061_1693"), "FP_overcall"),
        (("ISEc49", "downstream", "1244656_2515_3102"), "FP_overcall"),
        (("ISEc49", "upstream", "1244656_1816_2199"), "FP_overcall"),
        (("ISEc49", "upstream", "1244656_4153_4740"), "FP_overcall"),
        (("IS609", "upstream", "1244458_193_717"), "FP_side"),
        (("IS30", "upstream", "1242602_1299_1439"), "FP_unplaced"),
    },
    ("fragmented", "variant"): {
        (("IS1397", "upstream", "1244964_169_1179"), "FN_budget"),
        (("IS1A", "downstream", "1245038_98887_99339"), "FN_budget"),
        (("IS1A", "upstream", "1245046_511492_512118"), "FN_budget"),
        (("IS1X1", "upstream", "1245106_18250_18561"), "FN_budget"),
        (("ISEc8", "upstream", "1245098_660_788"), "FN_budget"),
        (("ISEc52", "upstream", "1206755_158_400"), "FN_group"),
        (("IS609", "downstream", "1244458_193_717"), "FN_side"),
        (("IS3411", "downstream", "1245106_115_594"), "FN_undetected"),
        (("IS3411", "upstream", "1244656_358_903"), "FN_undetected"),
        (("ISSen1", "downstream", "1245024_2279_2530"), "FN_undetected"),
        (("ISSen1", "upstream", "1245024_1317_1475"), "FN_undetected"),
        (("ISSen10", "downstream", "1245106_3322_3399"), "FN_undetected"),
        (("ISSen10", "upstream", "1245106_1201_2709"), "FN_undetected"),
        (("IS609", "upstream", "1244578_149_646"), "FN_unreported"),
        (("IS609", "upstream", "1244764_135242_135442"), "FN_unreported"),
        (("ISEc12", "upstream", "1244912_33_491"), "FN_unreported"),
        (("ISEc23", "upstream", "1245118_80_268"), "FN_unreported"),
        (("ISEc52", "downstream", "1236636_1_156"), "FN_unreported"),
        (("IS3411", "downstream", "1245106_3322_3399"), "FP_group"),
        (("IS3411", "upstream", "1245106_1201_2709"), "FP_group"),
        (("ISEc8", "downstream", "1243212_2_112"), "FP_group"),
        (("IS30", "downstream", "1242602_3_80"), "FP_not_nearest"),
        (("IS600", "upstream", "1243600_194_367"), "FP_not_nearest"),
        (("ISCfr4", "downstream", "1245002_71591_72175"), "FP_not_nearest"),
        (("ISEc8", "upstream", "1242486_1_270"), "FP_not_nearest"),
        (("ISEc52", "downstream", "1245052_108_566"), "FP_not_nearest"),
        (("ISEc49", "downstream", "1244656_1061_1693"), "FP_overcall"),
        (("ISEc49", "downstream", "1244656_2515_3102"), "FP_overcall"),
        (("ISEc49", "upstream", "1244656_1816_2199"), "FP_overcall"),
        (("ISEc49", "upstream", "1244656_4153_4740"), "FP_overcall"),
        (("IS609", "upstream", "1244458_193_717"), "FP_side"),
        (("IS30", "upstream", "1242602_1299_1439"), "FP_unplaced"),
        (("ISEc52", "downstream", "1245024_32451_32558"), "FP_unplaced"),
    },
    ("real", "collapse"): {
        (("ISEc52", "upstream", "2416971_22_225"), "FN_group"),
        (("ISEc9", "downstream", "2418768_217_1197"), "FN_group"),
        (("IS609", "downstream", "2419940_30823_31236"), "FN_side"),
        (("IS609", "upstream", "2419948_17153_17650"), "FN_side"),
        (("ISSen1", "downstream", "2420282_29992_30243"), "FN_undetected"),
        (("ISSen1", "upstream", "2420282_31047_31205"), "FN_undetected"),
        (("ISSen10", "downstream", "2419496_1_495"), "FN_undetected"),
        (("ISSen10", "upstream", "2402724_449_1957"), "FN_undetected"),
        (("IS26", "upstream", "2421282_2_82"), "FN_unreported"),
        (("IS600", "upstream", "2418794_86_1237"), "FN_unreported"),
        (("IS3411", "downstream", "2419496_1_495"), "FP_group"),
        (("IS3411", "downstream", "2420468_1_114"), "FP_group"),
        (("ISEc8", "upstream", "2420294_104_1204"), "FP_group"),
        (("IS600", "upstream", "2419478_18524_18697"), "FP_not_nearest"),
        (("ISCfr4", "downstream", "2418565_61184_61768"), "FP_not_nearest"),
        (("ISEc8", "downstream", "2416727_262_477"), "FP_not_nearest"),
        (("ISEc8", "upstream", "2418702_582_809"), "FP_not_nearest"),
        (("ISEc49", "downstream", "2419876_7802_8389"), "FP_overcall"),
        (("ISEc49", "downstream", "2419876_9211_9843"), "FP_overcall"),
        (("ISEc49", "upstream", "2419876_6209_6751"), "FP_overcall"),
        (("ISEc49", "upstream", "2419876_8705_9088"), "FP_overcall"),
        (("IS609", "upstream", "2419940_30823_31236"), "FP_side"),
        (("IS1A", "upstream", "2060500_3_74"), "FP_unplaced"),
        (("IS30", "upstream", "2418794_1259_1360"), "FP_unplaced"),
        (("ISEc22", "downstream", "2416987_1003_1071"), "FP_unplaced"),
    },
    ("real", "variant"): {
        (("IS1397", "upstream", "2420246_11_181"), "FN_budget"),
        (("IS26", "upstream", "2412009_2_505"), "FN_budget"),
        (("IS26", "upstream", "2421014_5513_7786"), "FN_budget"),
        (("IS26", "upstream", "2421078_21711_22349"), "FN_budget"),
        (("ISEc12", "upstream", "2420380_1_165"), "FN_budget"),
        (("ISEc22", "downstream", "2421266_62_445"), "FN_budget"),
        (("ISEc23", "downstream", "2420376_8630_9643"), "FN_budget"),
        (("ISEc23", "upstream", "2420074_39_434"), "FN_budget"),
        (("ISEc23", "upstream", "2421212_6881_8077"), "FN_budget"),
        (("ISEc52", "upstream", "2416971_22_225"), "FN_group"),
        (("IS26", "upstream", "2418902_4830_5795"), "FN_side"),
        (("IS609", "downstream", "2419940_30823_31236"), "FN_side"),
        (("ISSen1", "downstream", "2420282_29992_30243"), "FN_undetected"),
        (("ISSen1", "upstream", "2420282_31047_31205"), "FN_undetected"),
        (("ISSen10", "downstream", "2419496_1_495"), "FN_undetected"),
        (("ISSen10", "upstream", "2402724_449_1957"), "FN_undetected"),
        (("IS26", "downstream", "2419936_10176_11081"), "FN_unreported"),
        (("IS26", "downstream", "2420268_803_1522"), "FN_unreported"),
        (("IS609", "upstream", "2419948_17153_17650"), "FN_unreported"),
        (("ISEc23", "downstream", "2419792_2510_2785"), "FN_unreported"),
        (("IS609", "upstream", "2421278_133398_135122"), "FN_unreported"),
        (("ISEc23", "downstream", "2420362_10091_10168"), "FN_unreported"),
        (("IS3411", "downstream", "2419496_1_495"), "FP_group"),
        (("IS3411", "downstream", "2420468_1_114"), "FP_group"),
        (("IS3411", "upstream", "2402724_449_1957"), "FP_group"),
        (("IS3411", "upstream", "2264833_1_132"), "FP_not_nearest"),
        (("IS600", "upstream", "2419478_18524_18697"), "FP_not_nearest"),
        (("ISCfr4", "downstream", "2418565_61184_61768"), "FP_not_nearest"),
        (("ISEc23", "downstream", "2419876_9211_9843"), "FP_not_nearest"),
        (("ISEc8", "downstream", "2394944_2_682"), "FP_not_nearest"),
        (("ISEc8", "downstream", "2416727_262_477"), "FP_not_nearest"),
        (("ISEc8", "upstream", "2418702_582_809"), "FP_not_nearest"),
        (("ISEc9", "downstream", "2420354_947_2092"), "FP_not_nearest"),
        (("ISEc49", "downstream", "2419876_7802_8389"), "FP_overcall"),
        (("ISEc49", "downstream", "2419876_9211_9843"), "FP_overcall"),
        (("ISEc49", "upstream", "2419876_6209_6751"), "FP_overcall"),
        (("ISEc49", "upstream", "2419876_8705_9088"), "FP_overcall"),
        (("IS609", "upstream", "2419940_30823_31236"), "FP_side"),
        (("IS200", "upstream", "2421038_99231_99353"), "FP_unplaced"),
        (("IS26", "downstream", "2418902_5828_5998"), "FP_unplaced"),
        (("IS26", "upstream", "12233_3_71"), "FP_unplaced"),
        (("IS26", "upstream", "74865_2_70"), "FP_unplaced"),
        (("IS26", "upstream", "74869_2_70"), "FP_unplaced"),
        (("IS30", "upstream", "2418794_1259_1360"), "FP_unplaced"),
        (("ISEc22", "downstream", "2416987_1003_1071"), "FP_unplaced"),
    },
}
# A complete genome has no graph, so variant mode reports the same loci as collapse mode
KNOWN_ASSIGNMENT_ERRORS["complete", "variant"] = KNOWN_ASSIGNMENT_ERRORS["complete", "collapse"]

# Every distance band disagreement per (assembly, resolution mode), as {(isoform group, side, eris gene)}, over the
# found relations scored with the own_copy universe; each one's distance is read off a locus covering its copy. A new
# disagreement fails, and so does one that now agrees, until this table is updated. Some stay for good: the BED's IS
# ends do not match where the database IS aligns for ISEc12 (60-72 bp inside), ISCfr4 (30 and 119 bp) and ISEc22
# (47 bp), the complete genome's every disagreement.
KNOWN_DISTANCE_BAND_ERRORS = {
    ("complete", "collapse"): {
        ("ISCfr4", "downstream", "HG941718.1_1366518_1369175"),
        ("ISEc12", "downstream", "HG941718.1_1482655_1482765"),
        ("ISEc12", "upstream", "HG941718.1_3110278_3111900"),
        ("ISEc12", "upstream", "HG941718.1_4971627_4971881"),
        ("ISEc22", "upstream", "HG941718.1_3335446_3336546"),
    },
    ("fragmented", "collapse"): {
        ("IS1A", "downstream", "1236016_212_325"),
        ("ISCfr4", "downstream", "1245002_72313_74970"),
        ("ISEc12", "downstream", "1242518_223_333"),
        ("ISEc12", "upstream", "1233030_2_316"),
        ("ISEc12", "upstream", "1243278_59_1681"),
    },
    ("fragmented", "variant"): {
        ("IS1A", "downstream", "1236016_212_325"),
        ("ISCfr4", "downstream", "1245002_72313_74970"),
        ("ISEc12", "downstream", "1242518_223_333"),
        ("ISEc12", "upstream", "1233030_2_316"),
        ("ISEc12", "upstream", "1243278_59_1681"),
    },
    ("real", "collapse"): {
        ("IS26", "downstream", "2418527_3_512"),
        ("ISCfr4", "downstream", "2418565_61906_64563"),
        ("ISEc12", "downstream", "2339717_2_106"),
        ("ISEc12", "upstream", "2418533_19_1641"),
        ("ISEc12", "upstream", "2419806_290_739"),
        ("ISEc12", "upstream", "2420380_1_165"),
    },
    ("real", "variant"): {
        ("IS26", "downstream", "2418527_3_512"),
        ("ISCfr4", "downstream", "2418565_61906_64563"),
        ("ISEc12", "downstream", "2339717_2_106"),
        ("ISEc12", "upstream", "2418533_19_1641"),
        ("ISEc12", "upstream", "2419806_290_739"),
    },
}
# As for KNOWN_ASSIGNMENT_ERRORS, variant mode reports the same loci on a complete genome
KNOWN_DISTANCE_BAND_ERRORS["complete", "variant"] = KNOWN_DISTANCE_BAND_ERRORS["complete", "collapse"]


ASSIGNMENT_RUNS = [(name, mode) for name in ASSIGNMENT_BENCHMARKS for mode in ('collapse', 'variant')]


@pytest.fixture(scope="module", params=ASSIGNMENT_RUNS, ids=[f"{n}-{m}" for n, m in ASSIGNMENT_RUNS])
def assignment_benchmark(request, target_db, isoform_groups, placer):
    name, mode = request.param
    genome_file, bed, replicons = ASSIGNMENT_BENCHMARKS[name]
    # Only the BED is needed, not the curated relation table, so real reads can be scored too
    missing = [f for f in (DATA_DIR / "IS.mmi", REFERENCE, DATA_DIR / genome_file, DATA_DIR / bed) if not f.exists()]
    if missing:
        pytest.skip(f"assignment benchmark data not found: {missing}")
    genome, runs, genes, place = run_eris_with_genes(genome_file, target_db, placer, mode)

    cover = is_cover(genome, placer, isoform_groups)
    copies = read_is_copies(DATA_DIR / bed, isoform_groups, replicons)
    args = (copies, genes.by_id, runs[RELATION_HOPS], isoform_groups, place, cover)
    kwargs = dict(reach_loci=runs[REACH_HOPS], lengths=placer.lengths)
    score = score_assignment(*args, **kwargs)
    # The any_copy universe is printed beside the headline, for comparison with other scorers, but not ratcheted
    other = score_assignment(*args, **kwargs, universe='any_copy')
    print(f"\n{name}, {mode} mode:\n{assignment_report(score)}\n  any_copy universe:")
    print("\n".join(tier_table(other)))
    return (name, mode), score


@pytest.mark.slow
def test_assignment_errors_do_not_change(assignment_benchmark):
    run, score = assignment_benchmark
    assert_unchanged(score.errors, KNOWN_ASSIGNMENT_ERRORS[run], "KNOWN_ASSIGNMENT_ERRORS")


@pytest.mark.slow
def test_assignment_distance_bands_do_not_change(assignment_benchmark):
    run, score = assignment_benchmark
    assert_unchanged(score.band_errors, KNOWN_DISTANCE_BAND_ERRORS[run], "KNOWN_DISTANCE_BAND_ERRORS")


# A target across a circular origin (docs/adr/0001, #86) -----------------------------------------------------------
ROTATION = 235_000  # inside ISEc23 at 233,727-236,259 on '+' on the EC958 chromosome, so the copy straddles the origin


@needs_data
def test_an_is_across_the_origin_of_a_circular_chromosome_is_reported_as_it_is_away_from_it(target_db, tmp_path):
    # The same chromosome, tagged circular, as given and rotated to start inside ISEc23: the copy across the origin is
    # one locus with the same sequence and flanks
    chromosome = GenomeAssembly.from_file(DATA_DIR / "EC958.fasta")
    [(name, seq)] = list(chromosome)
    loci, sequences = {}, {}
    for label, rotated in (("as given", seq), ("rotated", seq[ROTATION:] + seq[:ROTATION])):
        fasta = tmp_path / f"{label.replace(' ', '_')}.fasta"
        fasta.write_text(f">{name} circular=true\n{rotated}\n")
        genome = GenomeAssembly.from_file(fasta)
        with Pipeline(target_db, flank_budget=3, mode='collapse') as pipeline:
            found = [locus for locus in pipeline(genome) if locus.targets[0].id.startswith("ISEc23_")
                     and locus.start <= (233_800 if label == "as given" else len(seq) - ROTATION + 233_800) < locus.end]
            [locus] = found
            loci[label] = locus
            sequences[label] = locus.extract_sequence(genome, pipeline.graph)

    def flanks(locus):
        return [[(f.spatial.name, f.distance_bp, f.topological_dist) for f in side]
                for side in (locus.upstream_flanks, locus.downstream_flanks)]
    assert loci["rotated"].end > len(seq)
    assert sequences["rotated"] == sequences["as given"]
    assert flanks(loci["rotated"]) == flanks(loci["as given"])
