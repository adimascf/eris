"""
Prints the effect assessment of eris (#116): how well its DISRUPTED calls match the effect truth on the EC958 complete
genome, its two shovill assemblies and the synthetic insertions, with the truth's cross-checks and one descriptive
statistic that is not a label. See docs/adr/0009-effect-truth-from-split-genes.md.

eris runs in-process on each dataset, as the relation benchmark in tests/test_integration.py runs it, and is scored
with tests/relation_scoring.py. A dataset whose files are missing from DATA is skipped, as is a section whose inputs
are missing.

- **Per dataset**: the effect report of the scorer: the confusion matrix, precision, recall and F1, each false call
  and miss by cause, and the unscored flanks. On the synthetic genome only the loci of the inserted IS are scored,
  since the 61 IS already in EC958 have no truth there. Its recall is per disrupted gene, found when eris disrupts
  either of the gene's two pieces (#122); the per-piece recall is printed next to it.
- **Named literature loci**: fimB at ISEc53 (Totsika et al. 2011), catB4 at IS26_7 (same paper) and tssM at
  ISEc12_3 (Cummins et al. 2023). eris's call is the effect of its nearest matching flank on the truth's side.
- **EC958 complete only**: agreement of the truth with the submitter annotation, read from the output of the #114
  cross-check, and the number of disrupted truth relations at a 30, 60 (the truth's) and 120 bp split window.
- **Descriptive only, not a label**: how often the closest CDS downstream of an IS, on its strand, is partial, against
  how often any CDS is (the logbook statistic).

Usage:
    uv run python assess/effect_report.py [-d DATA] [--curated FILE] [--gff FILE]

    DATA       the benchmark data directory (default: data/)
    --curated  the hand-curated relations, NZ_HG941718.1_IS_cds_effect.txt (default: in DATA)
    --gff      the RefSeq annotation, GCF_000285655.3_EC958.v1_genomic.gff.gz (default: in DATA)
"""
import argparse
import csv
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from eris.constants import FeatureType
from eris.io import GenomeAssembly, TargetDatabase
from eris.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'scripts')]

from build_relation_truth import SPLIT_WINDOW, Cds, build, read_bed, read_curated, read_gff  # noqa: E402
from isoforms import read_isoform_groups  # noqa: E402
from relation_scoring import (EffectScore, GenePlacer, GeneSequences, ISCopy, Placement, TruthRelation,  # noqa: E402
                              effect_report, is_cover, locus_group, matching_flanks, nearest_on_side, read_flanks,
                              read_is_copies, read_truth, score_relations)

# As the relation benchmark runs eris (tests/test_integration.py)
FLANK_BUDGET = 3
MODE = 'collapse'
MIN_COVERAGE = 0.30

TARGETS = 'IS.mmi'
SUBMITTER_CROSS_CHECK = 'ec958_submitter_cross_check.tsv'  # written by the #114 cross-check
CURATED = 'NZ_HG941718.1_IS_cds_effect.txt'
GFF = 'GCF_000285655.3_EC958.v1_genomic.gff.gz'
COMPLETE_BED = 'complete_ec958_IS.reanotated.sorted.bed'
WINDOWS = (30, SPLIT_WINDOW, 120)
# The logbook took a CDS crossing the IS end by up to 15 bp as the closest one, at distance 0
OVERLAP_TOLERANCE = 15

# {gene name: (truth IS copy, locus tags of the gene's pieces)}
NAMED_LOCI = {
    'fimB': ('ISEc53', ('EC958_RS25065', 'EC958_RS25080')),
    'catB4': ('IS26_7', ('EC958_RS26485',)),
    'tssM': ('ISEc12_3', ('EC958_RS15715', 'EC958_RS15730')),
}


@dataclass(frozen=True)
class Dataset:
    name: str
    assembly: str  # paths are relative to the data directory
    truth: str
    copies: str  # the truth IS copies, a BED
    reference: str  # what eris's genes are placed on
    replicons: frozenset[str] | None = None  # the replicons the assembly covers; None for all
    synthetic: bool = False  # score only the loci of the inserted IS

    def missing(self, data: Path) -> list[str]:
        files = dict.fromkeys((self.assembly, self.truth, self.copies, self.reference))
        return [f for f in files if not (data / f).exists()]


EC958_TRUTH = ('ec958_IS_cds_relations.tsv', COMPLETE_BED, 'EC958_complete_genome.fasta')
DATASETS = (
    Dataset('EC958 complete genome', 'EC958_complete_genome.fasta', *EC958_TRUTH),
    Dataset('shovill, simulated reads (chromosome only)', 'contigs_shovill_simulated.gfa', *EC958_TRUTH,
            replicons=frozenset({'HG941718.1'})),
    Dataset('shovill, real reads', 'contigs_shovill_realfastq.gfa', *EC958_TRUTH),
    Dataset('synthetic insertions', 'synthetic/ec958_synthetic.fasta', 'synthetic/ec958_synthetic_effect_truth.tsv',
            'synthetic/ec958_synthetic_insertions.bed', 'synthetic/ec958_synthetic.fasta', synthetic=True),
)


@dataclass(frozen=True)
class NamedCall:
    gene: str
    is_id: str
    side: str
    locus_tag: str
    call: str  # eris's effect on its nearest matching flank, or 'not reported'
    truth: str
    cause: str  # of a miss, one of EFFECT_CAUSES; '' otherwise (every named locus is truth-disrupted, so no FP)


def named_calls(named: dict[str, tuple[str, tuple[str, ...]]], truths: list[TruthRelation], loci: list,
                groups: dict[str, str], place: Callable[[str], list[Placement]],
                effect: EffectScore) -> list[NamedCall]:
    """eris's call on each named locus the truth lists, with the cause of a miss from the effect score."""
    flanks = [f for locus in loci for f in read_flanks(locus, groups)]
    causes = {key: cause for kind, key, cause in effect.errors if kind == 'FN'}
    rows = []
    for gene, (is_id, tags) in named.items():
        for t in (t for t in truths if t.is_copy.name == is_id and t.locus_tag in tags):
            nearest = nearest_on_side(t, matching_flanks(t, flanks, place))
            rows.append(NamedCall(gene, is_id, t.side, t.locus_tag, nearest.effect.name if nearest else 'not reported',
                                  t.effect or 'not scored', causes.get(t.key, '')))
    return rows


def submitter_agreement(path: Path) -> Counter:
    """The rows of the submitter cross-check, counted by (status, reason)."""
    with open(path) as handle:
        return Counter((r['status'], r['reason']) for r in csv.DictReader(handle, delimiter='\t'))


def disrupted_by_window(curated: list[dict], genes: dict[str, Cds], bed: dict,
                        windows: tuple[int, ...]) -> dict[int, int]:
    """The number of disrupted truth relations the truth builder writes at each split window."""
    return {w: sum(r['effect'] == 'disrupted' for r in build(curated, genes, bed, w)[0]) for w in windows}


@dataclass(frozen=True)
class PartialEnrichment:
    adjacent_partial: int
    adjacent: int  # IS copies with a closest downstream CDS
    genome_partial: int
    genome: int  # every CDS, one per locus tag

    @property
    def adjacent_rate(self) -> str:
        return _fraction(self.adjacent_partial, self.adjacent)

    @property
    def genome_rate(self) -> str:
        return _fraction(self.genome_partial, self.genome)


def _fraction(part: int, whole: int) -> str:
    return f"{part}/{whole} = {100 * part / whole:.1f}%" if whole else f"{part}/0"


def partial_enrichment(genes: dict[str, Cds], copies: list[ISCopy]) -> PartialEnrichment:
    """
    How many of the closest CDS downstream of each IS copy are partial, against how many of all CDS are. The closest
    CDS is on the IS's strand, past its downstream end, and crosses that end by at most OVERLAP_TOLERANCE bp; one
    copy counts one CDS. This repeats the logbook's `bedtools closest -s -iu -io -k 1`, with its manual edit for
    small overlaps. It is not a label: it takes one side and one strand, and has no distance cap (docs/adr/0009).
    The denominators differ slightly from the logbook's 61 copies and 5094 CDS: every copy in the BED counts (62, its
    two MITEs included), and a CDS is counted once per locus tag, not once per CDS feature.
    """
    coding = [g for g in genes.values() if g.coding]
    closest = []
    for c in copies:
        candidates = []
        for g in coding:
            if g.replicon != c.replicon or g.strand != c.strand:
                continue
            if c.strand == '+' and g.end > c.end:
                candidates.append((g.start - c.end, g))
            elif c.strand == '-' and g.start < c.start:
                candidates.append((c.start - g.end, g))
        candidates = [(d, g) for d, g in candidates if d >= -OVERLAP_TOLERANCE]
        if candidates:
            closest.append(min(candidates, key=lambda dg: dg[0])[1])
    return PartialEnrichment(sum(g.partial for g in closest), len(closest), sum(g.partial for g in coding), len(coding))


class CachedPlace:
    """Places eris's genes on a reference once each, by gene id."""

    def __init__(self, placer: GenePlacer, sequences: dict[str, bytes]):
        self._placer, self._sequences = placer, sequences
        self._placements: dict[str, list[Placement]] = {}

    def __call__(self, gene: str) -> list[Placement]:
        if gene not in self._placements:
            self._placements[gene] = self._placer.place(self._sequences[gene])
        return self._placements[gene]


def assess(dataset: Dataset, data: Path, target_db: TargetDatabase, groups: dict[str, str],
           placers: dict[str, GenePlacer]) -> list[str]:
    """Runs eris on one dataset and reports its effect score and the named loci."""
    genome, genes = GenomeAssembly.from_file(data / dataset.assembly), GeneSequences()
    with Pipeline(target_db, flank_budget=FLANK_BUDGET, mode=MODE, min_coverage=MIN_COVERAGE) as pipeline:
        loci = list(pipeline(genome, genes))
    truths = read_truth(data / dataset.truth, groups, dataset.replicons)
    copies = read_is_copies(data / dataset.copies, groups, dataset.replicons)
    if dataset.synthetic:
        inserted = {c.group for c in copies}
        loci = [locus for locus in loci if locus_group(locus, groups) in inserted]
    if dataset.reference not in placers:
        placers[dataset.reference] = GenePlacer(data / dataset.reference)
    placer = placers[dataset.reference]
    place = CachedPlace(placer, genes.by_id)
    score = score_relations(truths, loci, groups, place, genes=genes.by_id, cover=is_cover(genome, placer, groups),
                            copies=copies)
    lines = [f"{len(loci)} loci, {len(truths)} truth flank relations "
             f"({sum(t.effect == 'disrupted' for t in truths)} disrupted)", *effect_report(score.effect)]
    if rows := named_calls(NAMED_LOCI, truths, loci, groups, place, score.effect):
        lines += ["named literature loci:",
                  f"  {'gene':6} {'IS':9} {'side':10} {'locus tag':14} {'eris':18} {'truth':10} cause",
                  *(f"  {r.gene:6} {r.is_id:9} {r.side:10} {r.locus_tag:14} {r.call:18} {r.truth:10} {r.cause or '-'}"
                    for r in rows)]
    return lines


def truth_checks(data: Path, curated: Path, gff: Path) -> list[str]:
    """The EC958 truth's agreement with the submitter annotation and its size at each split window."""
    lines = []
    if (path := data / SUBMITTER_CROSS_CHECK).exists():
        agreement = submitter_agreement(path)
        status: Counter[str] = Counter()
        for (s, _), n in agreement.items():
            status[s] += n
        lines += ["agreement with the submitter annotation (HG941718.1, HG941719.1; a cross-check, not the label): "
                  + ", ".join(f"{status[s]} {s}" for s in ('agree', 'truth_only', 'submitter_only')),
                  *(f"  {n:3} {s}: {reason}" for (s, reason), n in sorted(agreement.items()) if reason)]
    else:
        lines.append(f"agreement with the submitter annotation: skipped, {path} not found")
    if (bed := data / COMPLETE_BED).exists() and curated.exists() and gff.exists():
        counts = disrupted_by_window(read_curated(curated), read_gff(gff), read_bed(bed), WINDOWS)
        lines.append("disrupted truth relations by split window, those overlapping another target included: "
                     + ", ".join(f"{w} bp {n}" + (" (the truth's)" if w == SPLIT_WINDOW else '')
                                 for w, n in counts.items()))
    else:
        lines.append(f"disrupted truth relations by split window: skipped, needs {bed}, {curated} and {gff}")
    return lines


def partial_cds_next_to_is(data: Path, gff: Path) -> list[str]:
    if not ((bed := data / COMPLETE_BED).exists() and gff.exists()):
        return [f"skipped, needs {bed} and {gff}"]
    e = partial_enrichment(read_gff(gff), read_is_copies(bed, {}))
    return [f"closest CDS downstream of an IS, on its strand, partial: {e.adjacent_rate}",
            f"any CDS partial, genome-wide: {e.genome_rate}"]


def section(title: str, lines: list[str]) -> str:
    return "\n".join([f"## {title}", *lines, ""])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-d', '--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--curated', type=Path)
    parser.add_argument('--gff', type=Path)
    args = parser.parse_args(argv)
    data = args.data
    curated, gff = args.curated or data / CURATED, args.gff or data / GFF

    if (data / TARGETS).exists():
        target_db, groups = TargetDatabase(data / TARGETS, FeatureType.CDS), read_isoform_groups()
        placers: dict[str, GenePlacer] = {}
        for dataset in DATASETS:
            if missing := dataset.missing(data):
                print(section(dataset.name, [f"skipped, not found in {data}/: {', '.join(missing)}"]), flush=True)
            else:
                print(section(dataset.name, assess(dataset, data, target_db, groups, placers)), flush=True)
    else:
        print(section("datasets", [f"skipped, the target database {data / TARGETS} was not found"]))
    print(section("EC958 complete genome: truth cross-checks", truth_checks(data, curated, gff)))
    print(section("descriptive only, not a label: partial CDS next to IS", partial_cds_next_to_is(data, gff)))


if __name__ == '__main__':
    main()
