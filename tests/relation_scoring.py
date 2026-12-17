"""
Scores eris's relations against the EC958 relation truth (built by scripts/build_relation_truth.py).

eris genes are pyfgs predictions on the assembly, so each one is first placed on the reference genome; a gene then
matches a RefSeq CDS when it lies on the same replicon and strand and overlaps it by at least half of the shorter
of the two. A truth relation is keyed by (group, side, locus tag) and is found when any eris locus of that group
reports a matching flank on that side. The benchmark groups IS names by isoform group (docs/adr/0004), and prints
scores per IS family for reference. See docs/adr/0002-relation-benchmark-truth.md.

`score_assignment` is a second, geometric score (#52) that leaves gene calling out: the expected flank on each side of
each truth IS copy is the nearest of eris's own genes on the reference, and an eris gene is matched by its id.
"""
import csv
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import median

import mappy
from Bio import SeqIO
from Bio.Seq import reverse_complement

from eris.constants import Context, Effect, Strand
from eris.io import gene_id
from eris.pipeline import FeatureRelation

SIDES = ('upstream', 'downstream')
# A gene crossing an end of the IS is reported as a passenger, but it is a flank on the side it sticks out of
OVERLAP_SIDES = {Context.OVERLAPPING_START: 'upstream', Context.OVERLAPPING_END: 'downstream'}
MIN_OVERLAP = 0.5  # of the shorter of the eris gene and the RefSeq CDS
MIN_IDENTITY = 0.99  # over the aligned part, for a matched flank's sequence to count as correct
MIN_CDS_COVERAGE = 0.8  # of the RefSeq CDS; waived when it is partial or pseudo
RelationKey = tuple[str, str, str]  # (group, side, locus tag)
NEAR = 150  # bp; pyfgs start codons and eris's IS ends differ from RefSeq by a few to tens of bp, so distances are banded


@dataclass(frozen=True)
class ISCopy:
    """A truth IS copy from the BED."""
    name: str
    group: str
    replicon: str
    start: int  # 0-based, half-open
    end: int
    strand: str


@dataclass(frozen=True)
class TruthRelation:
    group: str
    side: str
    locus_tag: str
    replicon: str
    start: int  # 0-based, half-open
    end: int
    strand: str
    partial: bool
    pseudo: bool
    distance_bp: int  # negative when the CDS overlaps the IS
    effect: str | None  # 'disrupted' or 'none'; None when the effect is not scored
    is_copy: ISCopy  # the IS copy it flanks, with the BED's ends
    piece: str = ''  # '5prime' or '3prime' for one of the two pieces of a gene the synthetic truth splits; else ''

    @property
    def key(self) -> RelationKey:
        return self.group, self.side, self.locus_tag


@dataclass(frozen=True)
class Placement:
    """Where an eris gene lies on the reference: `strand` is the strand its coding sequence reads on."""
    replicon: str
    start: int
    end: int
    strand: str
    identity: float  # over the aligned part


def read_truth(path: Path, groups: dict[str, str], replicons: set[str] | None = None) -> list[TruthRelation]:
    """
    Reads the flank relations of the truth TSV, optionally only those on the given replicons. The effect of a flank
    that overlaps another truth target is not scored. A `piece` column, in the synthetic truth, names which piece of a
    split gene a row is.
    """
    with open(path) as handle:
        rows = [r for r in csv.DictReader(handle, delimiter='\t') if r['side'] in SIDES]
    truths = []
    for r in rows:
        if replicons is not None and r['replicon'] not in replicons:
            continue
        scored = not r['overlaps_target']
        truths.append(TruthRelation(
            group=group_of(r['is_id'], groups), side=r['side'], locus_tag=r['locus_tag'], replicon=r['replicon'],
            start=int(r['cds_start']), end=int(r['cds_end']), strand=r['cds_strand'], partial=r['partial'] == 'True',
            pseudo=r['pseudo'] == 'True', distance_bp=int(r['distance_bp']), effect=r['effect'] if scored else None,
            is_copy=ISCopy(r['is_id'], group_of(r['is_id'], groups), r['replicon'], int(r['is_start']),
                           int(r['is_end']), r['is_strand']), piece=r.get('piece') or ''))
    return truths


class GenePlacer:
    """
    Places eris genes on the reference genome by aligning their coding sequence with minimap2. A gene that aligns
    equally well to several places (e.g. a repeated gene) gets all of them; one too short to align is looked up by
    exact search.
    """

    def __init__(self, reference: Path):
        self._aligner = mappy.Aligner(str(reference), preset='asm5')
        self._replicons = {r.id: str(r.seq).upper() for r in SeqIO.parse(reference, 'fasta')}

    @property
    def lengths(self) -> dict[str, int]:
        return {name: len(seq) for name, seq in self._replicons.items()}

    def place(self, sequence: bytes) -> list[Placement]:
        seq = sequence.decode().upper()
        hits = self._best_hits(seq)
        if hits:
            return [Placement(h.ctg, h.r_st, h.r_en, '+' if h.strand == 1 else '-', h.mlen / h.blen) for h in hits]
        return self._search(seq)

    def place_part(self, sequence: bytes, start: int, end: int) -> list[Placement]:
        """
        Places `sequence[start:end]` by aligning all of `sequence`, so the sequence around the part can tell apart
        identical copies of it. Reference coordinates are read off the alignment's ends, ignoring indels.
        """
        seq = sequence.decode().upper()
        placements = []
        for h in self._best_hits(seq):
            a, b = max(start, h.q_st) - h.q_st, min(end, h.q_en) - h.q_st
            if a >= b:
                continue
            if h.strand == 1:
                ref_start, ref_end = h.r_st + a, h.r_st + b
            else:
                ref_start, ref_end = h.r_en - b, h.r_en - a
            placements.append(Placement(h.ctg, max(h.r_st, ref_start), min(h.r_en, ref_end),
                                        '+' if h.strand == 1 else '-', h.mlen / h.blen))
        return placements or self._search(seq[start:end])

    def _best_hits(self, seq: str) -> list:
        hits = list(self._aligner.map(seq))
        best = max((h.mlen for h in hits), default=0)
        return [h for h in hits if h.mlen == best]

    def _search(self, seq: str) -> list[Placement]:
        placements = []
        for name, replicon in self._replicons.items():
            for strand, query in (('+', seq), ('-', reverse_complement(seq))):
                start = replicon.find(query)
                while start != -1:
                    placements.append(Placement(name, start, start + len(seq), strand, 1.0))
                    start = replicon.find(query, start + 1)
        return placements


@dataclass(frozen=True)
class Flank:
    """One flank reported by eris, read from a locus."""
    group: str
    side: str
    relation: FeatureRelation


# no-copy: a false call where the truth has no IS copy of its group; is-strand: eris reads the IS on the other strand,
# so its sides are swapped against the truth's (#125)
EFFECT_CAUSES = ('no-copy', 'no-gene', 'is-strand', 'is-end', 'gene-model', 'rule')
EffectKey = tuple[str, str, str]  # (group, side, eris gene id) of a false call, or (group, side, locus tag) of a miss


@dataclass
class EffectScore:
    """
    eris's DISRUPTED calls against the truth's `disrupted`.
    Precision is over every reported flank whose truth effect is scored; recall is over the truth's disrupted
    relations, so the false negatives count truth relations and the other cells count reported flanks. Where the
    truth writes a disrupted gene as its two pieces (the synthetic set, #122), recall is per gene instead, since a
    piece a few bp long is too short for any gene caller: the gene is found when eris disrupts the nearest matching
    flank of either piece, and a miss counts once, keyed and tagged by its longer piece.
    """
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    true_negatives: int = 0
    truth_disrupted: int = 0  # truth disrupted relations, or disrupted genes where the truth splits them
    truth_found: int = 0  # ... whose nearest matching flank (of either piece) eris calls disrupted
    pieces_disrupted: int = 0  # disrupted pieces of split genes, each counted on its own
    pieces_found: int = 0
    unscored: int = 0  # reported flanks whose truth effect is unknown
    # Each false call or miss with its cause, one of EFFECT_CAUSES, as ('FP' or 'FN', key, cause)
    errors: list[tuple[str, EffectKey, str]] = field(default_factory=list)

    @property
    def precision(self) -> float:
        called = self.true_positives + self.false_positives
        return self.true_positives / called if called else 0.0

    @property
    def recall(self) -> float:
        return self.truth_found / self.truth_disrupted if self.truth_disrupted else 0.0

    @property
    def piece_recall(self) -> float:
        """Recall over the pieces of split genes, each on its own."""
        return self.pieces_found / self.pieces_disrupted if self.pieces_disrupted else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def causes(self) -> dict[str, dict[str, int]]:
        """The number of false calls ('FP') and misses ('FN') by cause."""
        return {kind: {cause: sum(k == kind and c == cause for k, _, c in self.errors) for cause in EFFECT_CAUSES}
                for kind in ('FP', 'FN')}


@dataclass
class RelationScore:
    total: dict[str, int] = field(default_factory=dict)  # truth relations per side
    found: set[RelationKey] = field(default_factory=set)
    misses: set[RelationKey] = field(default_factory=set)
    budget_misses: set[RelationKey] = field(default_factory=set)  # misses found with a larger hops budget
    nucleotide_mismatches: set[RelationKey] = field(default_factory=set)  # found, but the sequence is off
    found_any_side: set[RelationKey] = field(default_factory=set)  # the gene was found, maybe on the other side
    first_flanks: int = 0  # eris's first flank per side per branch
    true_first_flanks: int = 0  # ... that match a truth relation
    bands: list[tuple[str, str]] = field(default_factory=list)  # (truth, eris) distance band of each found relation
    distance_errors: list[int] = field(default_factory=list)
    effect: EffectScore = field(default_factory=EffectScore)
    upregulated: list[tuple[str, str, str]] = field(default_factory=list)  # (group, side, eris gene); not scored
    unplaceable: list[str] = field(default_factory=list)  # reported flank genes with no place on the reference

    @property
    def miss_causes(self) -> dict[RelationKey, str]:
        """Each miss with its cause: 'budget' if a larger hops budget finds it, else 'gene'."""
        return {k: 'budget' if k in self.budget_misses else 'gene' for k in self.misses}

    @property
    def recall(self) -> dict[str, float]:
        return {side: sum(k[1] == side for k in self.found) / n if n else 0.0 for side, n in self.total.items()}

    @property
    def pooled_recall(self) -> float:
        """Separates finding the gene from reading the IS strand right."""
        n = sum(self.total.values())
        return len(self.found_any_side) / n if n else 0.0

    @property
    def precision(self) -> float:
        return self.true_first_flanks / self.first_flanks if self.first_flanks else 0.0

    @property
    def band_agreement(self) -> float:
        return sum(t == e for t, e in self.bands) / len(self.bands) if self.bands else 0.0

    @property
    def median_distance_error(self) -> float:
        return median(self.distance_errors) if self.distance_errors else 0.0

    @property
    def max_distance_error(self) -> int:
        return max(self.distance_errors, default=0)


def group_of(name: str, groups: dict[str, str]) -> str:
    """
    The group of a target or truth IS name in `groups`, which maps IS names to their isoform group or IS family,
    e.g. 'IS600_IS3_IS3' or 'IS600_2' -> 'IS600'. A name not in `groups` is its own group.
    """
    name = name.split('_')[0]
    return groups.get(name, name)


def locus_group(locus, groups: dict[str, str]) -> str:
    return group_of(locus.targets[0].id, groups)


def read_flanks(locus, groups: dict[str, str]) -> list[Flank]:
    """Every flank of a locus, nearest first on each side, including passengers that cross an end of the IS."""
    group = locus_group(locus, groups)
    flanks = [Flank(group, OVERLAP_SIDES[r.spatial], r) for r in locus.passengers if r.spatial in OVERLAP_SIDES]
    flanks += [Flank(group, 'upstream', r) for r in locus.upstream_flanks]
    flanks += [Flank(group, 'downstream', r) for r in locus.downstream_flanks]
    return flanks


def band(distance: int, overlapping: bool = False) -> str:
    if overlapping or distance < 0:
        return 'overlapping'
    return 'near' if distance <= NEAR else 'far'


def first_flanks(flanks: list[Flank]) -> list[Flank]:
    """
    The nearest flank of each branch on each side of one locus. A flank on the IS's own contig is the only branch on
    its side. Otherwise each contig at the fewest hops that carries a gene starts a branch; flanks further along are
    left out, since eris does not report which branch a deeper contig continues.
    """
    firsts = []
    for side in SIDES:
        on_side = [f for f in flanks if f.side == side]
        if not on_side:
            continue
        nearest_hop = min(f.relation.topological_dist for f in on_side)
        contigs = set()
        for f in on_side:
            contig = f.relation.feature.segments[0].contig
            if f.relation.topological_dist == nearest_hop and contig not in contigs:
                contigs.add(contig)
                firsts.append(f)
            if nearest_hop == 0:
                break
    return firsts


def overlap(placement: Placement, truth: TruthRelation) -> int:
    return min(placement.end, truth.end) - max(placement.start, truth.start)


def matches(placement: Placement, truth: TruthRelation) -> bool:
    if placement.replicon != truth.replicon or placement.strand != truth.strand:
        return False
    return overlap(placement, truth) >= MIN_OVERLAP * min(placement.end - placement.start, truth.end - truth.start)


def sequence_agrees(placement: Placement, truth: TruthRelation) -> bool:
    """Whether a matched eris gene has the RefSeq CDS's sequence; boundaries of partial or pseudo CDS are not checked."""
    covered = overlap(placement, truth) / (truth.end - truth.start)
    return placement.identity >= MIN_IDENTITY and (covered >= MIN_CDS_COVERAGE or truth.partial or truth.pseudo)


def matching_flanks(truth: TruthRelation, flanks: list[Flank], place: Callable[[str], list[Placement]]) -> list[Flank]:
    """Flanks of the truth relation's group, on either side, whose gene matches its CDS."""
    return [f for f in flanks if f.group == truth.group and any(matches(p, truth) for p in place(f.relation.feature.id))]


def nearest_on_side(truth: TruthRelation, matching: list[Flank]) -> FeatureRelation | None:
    """The nearest of a truth relation's matching flanks on its side, the one whose effect is scored; None if none."""
    on_side = [f.relation for f in matching if f.side == truth.side]
    return min(on_side, key=lambda r: (r.topological_dist, r.distance_bp), default=None)


def _faces_left(side: str, c: ISCopy) -> bool:
    """Whether the flanks on `side` of a copy lie to its left on the reference."""
    return (side == 'upstream') == (c.strand == '+')


def _eris_end(c: ISCopy, side: str, is_placements: list[Placement]) -> int | None:
    """
    Where eris's IS ends on `side` of a truth copy, from the reference placements of a locus's IS segments that overlap
    the copy; None when none does.
    """
    on_copy = [p for p in is_placements if _overlaps_copy(p, c)]
    if not on_copy:
        return None
    return min(p.start for p in on_copy) if _faces_left(side, c) else max(p.end for p in on_copy)


def effect_cause(c: ISCopy, side: str, genes: list[Placement], cds: TruthRelation | None,
                 eris_ends: list[int], eris_strands: Iterable[str]) -> str:
    """
    The cause of a wrong effect on `side` of a truth copy, the first of EFFECT_CAUSES that applies. `genes` are the
    placements of eris's gene on the truth CDS, `cds` that CDS (None for a call matching no truth relation),
    `eris_ends` where eris's IS ends on that side, and `eris_strands` the strands eris reads the IS on over the copy:
    all of them opposite to the copy's swaps eris's sides. Each end is the gene's or CDS's end facing the IS: a span
    crosses an IS end when that end lies past it.
    """
    if not genes:
        return 'no-gene'
    if (strands := set(eris_strands)) and c.strand not in strands:
        return 'is-strand'
    left = _faces_left(side, c)
    bed_end = c.start if left else c.end

    def crosses(span: Placement | TruthRelation, at: int) -> bool:
        return span.end > at if left else span.start < at

    if any(crosses(g, e) != crosses(g, bed_end) for g in genes for e in eris_ends):
        return 'is-end'
    if cds is not None and any(crosses(g, bed_end) != crosses(cds, bed_end) for g in genes):
        return 'gene-model'
    return 'rule'


def _first_cause(causes: Iterable[str]) -> str:
    """The first of EFFECT_CAUSES among `causes`; `no-copy` when there are none, as for a call with no truth copy."""
    return min(causes, key=EFFECT_CAUSES.index, default='no-copy')


def _strands(c: ISCopy, covers: Iterable[list[Placement]]) -> set[str]:
    """The strands eris reads the IS on, over a truth copy."""
    return {p.strand for is_placements in covers for p in is_placements if _overlaps_copy(p, c)}


def _overlaps_copy(p: Placement, c: ISCopy) -> bool:
    return p.replicon == c.replicon and p.start < c.end and c.start < p.end


def _score_calls(effect: EffectScore, truths: list[TruthRelation], copies: set[ISCopy], per_locus: list[list[Flank]],
                 covers: list[list[Placement]], place: Callable[[str], list[Placement]]) -> None:
    """
    Scores eris's effect on every reported flank. A flank matching a truth relation of its group and side takes its
    effect; one matching none takes `none`, unless it lies on a truth IS copy, where the truth cannot say: across an
    end it has no RefSeq CDS to be disrupted, and inside the IS, or on another target, the truth does not score it. A
    false call matching no truth relation has no CDS, so its cause is `is-strand`, `is-end` or `rule`, or `no-copy`
    when the truth has no IS copy of its group.
    """
    for flanks, is_placements in zip(per_locus, covers):
        for f in flanks:
            placements = place(f.relation.feature.id)
            matched = [t for t in truths
                       if t.group == f.group and t.side == f.side and any(matches(p, t) for p in placements)]
            if (not placements or any(t.effect is None for t in matched)
                    or not matched and any(_overlaps_copy(p, c) for p in placements for c in copies)):
                effect.unscored += 1
                continue
            called = bool(f.relation.effect & Effect.DISRUPTED)
            disrupted = any(t.effect == 'disrupted' for t in matched)
            effect.true_positives += called and disrupted
            effect.true_negatives += not called and not disrupted
            if not called or disrupted:
                continue
            effect.false_positives += 1
            cases: list[tuple[ISCopy, list[Placement], TruthRelation | None]]
            if matched:
                cases = [(t.is_copy, [p for p in placements if matches(p, t)], t) for t in matched]
            else:
                cases = [(c, placements, None) for c in copies if c.group == f.group]
            cause = _first_cause(effect_cause(c, f.side, genes, cds, _ends(c, f.side, [is_placements]),
                                              _strands(c, [is_placements]))
                                 for c, genes, cds in cases)
            effect.errors.append(('FP', (f.group, f.side, f.relation.feature.id), cause))


def _ends(c: ISCopy, side: str, covers: Iterable[list[Placement]]) -> list[int]:
    return [e for is_placements in covers if (e := _eris_end(c, side, is_placements)) is not None]


def _disrupts(nearest: FeatureRelation | None) -> bool:
    return bool(nearest and nearest.effect & Effect.DISRUPTED)


def _score_genes(effect: EffectScore, genes: list[list[tuple[TruthRelation, FeatureRelation | None]]],
                 miss_cause: Callable[[TruthRelation, FeatureRelation | None], str]) -> None:
    """
    Scores recall over the truth's disrupted genes, each given as its truth relations with the nearest matching flank
    of each: one relation, or the two pieces of a split gene. A gene is found when eris disrupts any of them, a piece
    whose own effect is not scored included; a missed gene is keyed and tagged by its longer scored piece, the one a
    gene caller can see.
    """
    for pieces in genes:
        scored = [(t, nearest) for t, nearest in pieces if t.effect == 'disrupted']
        if not scored:
            continue
        if any(t.piece for t, _ in pieces):
            effect.pieces_disrupted += len(scored)
            effect.pieces_found += sum(_disrupts(nearest) for _, nearest in scored)
        effect.truth_disrupted += 1
        if any(_disrupts(nearest) for _, nearest in pieces):
            effect.truth_found += 1
            continue
        effect.false_negatives += 1
        t, nearest = max(scored, key=lambda p: p[0].end - p[0].start)
        effect.errors.append(('FN', t.key, miss_cause(t, nearest)))


def score_relations(truths: list[TruthRelation], loci: list, groups: dict[str, str],
                    place: Callable[[str], list[Placement]], reach_loci: list | None = None,
                    genes: Iterable[str] = (), cover: Callable[[object], list[Placement]] | None = None,
                    copies: Iterable[ISCopy] | None = None) -> RelationScore:
    """
    Scores eris loci against the truth. `place` returns the reference placements of an eris gene by its id, or an
    empty list when the gene cannot be placed. `reach_loci` are the same assembly's loci from a run with a larger
    hops budget: a miss they find is put down to the budget rather than to a wrong gene. `genes` are the ids of every
    gene eris called, and `cover` returns the reference placements of a locus's IS segments; the effect's cause tags
    use them to tell gene calling and IS ends apart from eris's rule (see `effect_cause`). `copies` are the truth IS
    copies of the BED, by default those the truth lists flanks for; a flank on one has no known effect.
    """
    per_locus = [read_flanks(locus, groups) for locus in loci]
    flanks = [f for locus_flanks in per_locus for f in locus_flanks]
    covers = [cover(locus) if cover else [] for locus in loci]
    score = RelationScore(total={side: sum(t.side == side for t in truths) for side in SIDES})
    score.unplaceable = sorted({f.relation.feature.id for f in flanks if not place(f.relation.feature.id)})
    score.upregulated = [(f.group, f.side, f.relation.feature.id) for f in flanks
                         if f.relation.effect & Effect.UPREGULATED]
    for f in (f for locus_flanks in per_locus for f in first_flanks(locus_flanks)):
        placements = place(f.relation.feature.id)
        score.first_flanks += 1
        score.true_first_flanks += any(t.group == f.group and t.side == f.side and matches(p, t)
                                       for t in truths for p in placements)
    copies = set(copies) if copies is not None else {t.is_copy for t in truths}
    _score_calls(score.effect, truths, copies, per_locus, covers, place)
    all_genes = {*genes, *(f.relation.feature.id for f in flanks)}

    def miss_cause(t: TruthRelation, nearest: FeatureRelation | None) -> str:
        # The gene eris reports, else any gene it called on the CDS
        on_cds = [p for g in ([nearest.feature.id] if nearest else all_genes) for p in place(g) if matches(p, t)]
        group_covers = [covers[i] for i, locus in enumerate(loci) if locus_group(locus, groups) == t.group]
        return effect_cause(t.is_copy, t.side, on_cds, t, _ends(t.is_copy, t.side, group_covers),
                            _strands(t.is_copy, group_covers))

    # Each disrupted gene: one truth relation, or the pieces of a split gene (an unscored one too), with the nearest
    # matching flank of each
    disrupted: dict[object, list[tuple[TruthRelation, FeatureRelation | None]]] = {}
    for t in truths:
        matching = matching_flanks(t, flanks, place)
        if matching:
            score.found_any_side.add(t.key)
        nearest = nearest_on_side(t, matching)
        if t.effect == 'disrupted' or t.piece:
            disrupted.setdefault((t.is_copy, t.locus_tag) if t.piece else t, []).append((t, nearest))
        if nearest is None:
            score.misses.add(t.key)
            continue
        score.found.add(t.key)
        score.bands.append((band(t.distance_bp), band(nearest.distance_bp, nearest.spatial in OVERLAP_SIDES)))
        # eris reports an overlap as distance 0
        score.distance_errors.append(abs(nearest.distance_bp - max(0, t.distance_bp)))
        if not any(sequence_agrees(p, t) for p in place(nearest.feature.id) if matches(p, t)):
            score.nucleotide_mismatches.add(t.key)

    _score_genes(score.effect, list(disrupted.values()), miss_cause)
    if reach_loci is not None:
        reach_flanks = [f for locus in reach_loci for f in read_flanks(locus, groups)]
        score.budget_misses = {t.key for t in truths if t.key in score.misses
                               and any(f.side == t.side for f in matching_flanks(t, reach_flanks, place))}
    return score


IS_CONTEXT = 1000  # bp of contig either side of an IS segment, so its placement tells identical copies apart


def _is_strand(contig_on_reference: str, is_on_contig: Strand) -> str:
    """The strand an IS reads on along the reference, from the contig's strand there and the IS's on the contig."""
    return '-' if (contig_on_reference == '-') != (is_on_contig == Strand.REVERSE) else '+'


def is_cover(genome, placer, groups):
    """
    Places a locus's IS segments of its first target's group on the reference, each with the contig around it. Each
    placement's strand is the one the IS reads on along the reference.
    """

    def cover(locus):
        group = group_of(locus.targets[0].id, groups)
        placements = []
        for target in (t for t in locus.targets if group_of(t.id, groups) == group):
            for seg in target.segments:
                contig = genome[seg.contig]
                start, end = max(0, seg.start - IS_CONTEXT), min(len(contig), seg.end + IS_CONTEXT)
                placements += [replace(p, strand=_is_strand(p.strand, seg.strand))
                               for p in placer.place_part(bytes(contig[start:end]), seg.start - start, seg.end - start)]
        return placements

    return cover


class GeneSequences:
    """Collects the coding sequence of every eris gene call, as the _cds.fna output would hold them."""

    def __init__(self):
        self.by_id = {}

    def write_global_genes(self, contig_id, sequence, genes):
        for g in genes:
            self.by_id[gene_id(contig_id, g)] = g.sequence()


def headline(score: RelationScore) -> list[str]:
    """Recall on each side and pooled, and precision of first flanks."""
    found = {side: sum(k[1] == side for k in score.found) for side in SIDES}
    return [
        *(f"recall {side}: {found[side]}/{score.total[side]} = {score.recall[side]:.3f}" for side in SIDES),
        f"recall pooled over sides: {len(score.found_any_side)}/{sum(score.total.values())} = {score.pooled_recall:.3f}",
        f"precision of first flanks: {score.true_first_flanks}/{score.first_flanks} = {score.precision:.3f}",
    ]


def effect_report(effect: EffectScore) -> list[str]:
    """The effect's confusion matrix, precision, recall and F1, and each error by cause."""
    causes = effect.causes()
    return [
        "effect (FN counts truth relations, or genes where the truth splits them into pieces; the other cells reported"
        " flanks):",
        "                   truth disrupted  truth none",
        f"  eris disrupted   {effect.true_positives:15}  {effect.false_positives:10}",
        f"  eris none        {effect.false_negatives:15}  {effect.true_negatives:10}",
        f"  precision {effect.true_positives}/{effect.true_positives + effect.false_positives} = "
        f"{effect.precision:.3f}  recall {effect.truth_found}/{effect.truth_disrupted} = {effect.recall:.3f}"
        f"{' per disrupted gene' if effect.pieces_disrupted else ''}  F1 {effect.f1:.3f}",
        *([f"  recall per piece: {effect.pieces_found}/{effect.pieces_disrupted} = {effect.piece_recall:.3f}"]
          if effect.pieces_disrupted else []),
        *(f"  {kind} by cause: " + ", ".join(f"{c} {n}" for c, n in causes[kind].items()) for kind in ('FP', 'FN')),
        f"  unscored flanks: {effect.unscored}",
        *(f"    {kind} {cause:10} {key}" for kind, key, cause in sorted(effect.errors)),
    ]


def report(score: RelationScore, by_family: RelationScore | None = None) -> str:
    """A readable summary of a score, for the test log; `by_family` is the same run scored per IS family."""
    lines = [
        *headline(score),
        f"distance band agreement: {score.band_agreement:.3f} (median error {score.median_distance_error} bp, "
        f"max {score.max_distance_error} bp)",
        *effect_report(score.effect),
        f"misses: {len(score.misses)}, of which {len(score.budget_misses)} within reach of a larger hops budget",
        *(f"  {cause:6} {k}" for k, cause in sorted(score.miss_causes.items())),
        f"nucleotide mismatches: {sorted(score.nucleotide_mismatches)}",
        f"UPREGULATED calls (not scored): {score.upregulated}",
        f"unplaceable flank genes: {score.unplaceable}",
    ]
    if by_family is not None:
        lines += ["per IS family, for reference:", *(f"  {line}" for line in headline(by_family))]
    return "\n".join(lines)


# Assignment score (#52) ---------------------------------------------------------------------------------------------
TIERS = ('side', 'nearest', 'distance')
AssignmentKey = tuple[str, str, str]  # (isoform group, side, eris gene id)
FP_CAUSES = ('FP_unplaced', 'FP_overcall', 'FP_side', 'FP_group', 'FP_not_nearest')
FN_CAUSES = ('FN_undetected', 'FN_side', 'FN_group', 'FN_budget', 'FN_unreported')
# Which genes inside truth IS can be a copy's nearest gene (ADR 0005): `own_copy` leaves out only the genes inside the
# copy itself, so in an adjacent pair each IS's transposase flanks the other, as in the curated truth (ADR 0002);
# `any_copy` leaves out every gene inside any truth IS.
UNIVERSES = ('own_copy', 'any_copy')


@dataclass(frozen=True)
class ExpectedRelation:
    """
    The nearest eris gene on one side of the truth copies of one isoform group. `genes` holds every eris gene id that
    lands at that place (the same gene called twice, or an exact tie); reporting any of them is right.
    """
    group: str
    side: str
    genes: frozenset[str]
    distances: frozenset[int]  # one per copy it flanks; negative when the gene crosses the IS's end
    copies: frozenset[ISCopy]

    @property
    def key(self) -> AssignmentKey:
        return self.group, self.side, min(self.genes)

    def distance_band_agrees(self, relation: FeatureRelation) -> bool:
        """Whether eris's distance falls in the band of any copy's, since eris does not say which copy it flanks."""
        return _eris_band(relation) in {band(d) for d in self.distances}

    def distance_error(self, relation: FeatureRelation) -> int:
        """|eris - reference| bp to the nearest of the copies' distances, with overlaps read as 0 as eris reports them."""
        return min(abs(relation.distance_bp - max(0, d)) for d in self.distances)


def read_is_copies(path: Path, groups: dict[str, str], replicons: set[str] | None = None) -> list[ISCopy]:
    """Reads the truth IS copies of a BED (replicon, start, end, name, score, strand), optionally on some replicons."""
    copies = []
    with open(path) as handle:
        for line in handle:
            replicon, start, end, name, _, strand = line.rstrip('\n').split('\t')[:6]
            if replicons is None or replicon in replicons:
                copies.append(ISCopy(name, group_of(name, groups), replicon, int(start), int(end), strand))
    return copies


def _inside(p: Placement, c: ISCopy) -> bool:
    return p.replicon == c.replicon and c.start <= p.start and p.end <= c.end


def _half_overlap(a: Placement | ISCopy, b: Placement | ISCopy) -> bool:
    """Same replicon, overlapping by at least half of the shorter, as `matches` asks of a gene and a CDS."""
    shorter = min(a.end - a.start, b.end - b.start)
    return a.replicon == b.replicon and min(a.end, b.end) - max(a.start, b.start) >= MIN_OVERLAP * shorter


def _same_gene(p: Placement, q: Placement) -> bool:
    return p.strand == q.strand and _half_overlap(p, q)


def side_distances(c: ISCopy, p: Placement, lengths: dict[str, int] | None = None) -> dict[str, int]:
    """
    The distance from a copy to a gene on each side the gene lies on, relative to the IS strand; negative when the gene
    crosses that end of the IS. A replicon in `lengths` is circular, so a gene can lie across its origin.
    """
    if p.replicon != c.replicon:
        return {}
    length = (lengths or {}).get(c.replicon)
    left, right = [], []
    for shift in (0, -length, length) if length else (0,):
        start, end = p.start + shift, p.end + shift
        if start < c.start:
            left.append(c.start - end)
        if end > c.end:
            right.append(start - c.end)
    up, down = (left, right) if c.strand == '+' else (right, left)
    return {side: min(ds) for side, ds in zip(SIDES, (up, down)) if ds}


def _universe(copies: list[ISCopy], genes: Iterable[str], place: Callable[[str], list[Placement]],
              universe: str = 'own_copy') -> dict[str, list[Placement]]:
    """
    eris's placed genes, at the places that can flank a copy. A gene inside a copy has no side of that copy anyway
    (`side_distances`), so `own_copy` keeps every place and `any_copy` drops those inside any truth IS.
    """
    if universe not in UNIVERSES:
        raise ValueError(f"universe must be one of {UNIVERSES}, not {universe!r}")
    found = {}
    for gene in genes:
        if placements := [p for p in place(gene)
                          if universe == 'own_copy' or not any(_inside(p, c) for c in copies)]:
            found[gene] = placements
    return found


def expected_relations(copies: list[ISCopy], genes: Iterable[str], place: Callable[[str], list[Placement]],
                       lengths: dict[str, int] | None = None, universe: str = 'own_copy') -> list[ExpectedRelation]:
    """The nearest of eris's genes on each side of each truth copy, merged per (group, side, gene)."""
    return _expected(copies, _universe(copies, genes, place, universe), lengths)


def _expected(copies: list[ISCopy], universe: dict[str, list[Placement]],
              lengths: dict[str, int] | None) -> list[ExpectedRelation]:
    by_key: dict[AssignmentKey, ExpectedRelation] = {}
    for c in copies:
        for side in SIDES:
            candidates = [(d, gene, p) for gene, placements in universe.items() for p in placements
                          if (d := side_distances(c, p, lengths).get(side)) is not None]
            if not candidates:
                continue
            nearest = min(d for d, _, _ in candidates)
            places = [p for d, _, p in candidates if d == nearest]
            found = frozenset(g for d, g, p in candidates if d == nearest or any(_same_gene(p, q) for q in places))
            relation = ExpectedRelation(c.group, side, found, frozenset({nearest}), frozenset({c}))
            if (old := by_key.get(relation.key)) is not None:
                relation = ExpectedRelation(c.group, side, old.genes | found, old.distances | relation.distances,
                                            old.copies | relation.copies)
            by_key[relation.key] = relation
    return list(by_key.values())


@dataclass
class AssignmentScore:
    """
    How eris assigns its own gene calls to IS sides. The headline leaves out IS-detection errors: first flanks of a
    group with no truth copy (FP_overcall), and expected relations of copies no locus of the group covers
    (FN_undetected).
    """
    first_flanks: int = 0
    overcalls: int = 0
    precise: dict[str, int] = field(default_factory=lambda: dict.fromkeys(TIERS, 0))  # true first flanks per tier
    expected: int = 0
    undetected: int = 0
    recalled: dict[str, int] = field(default_factory=lambda: dict.fromkeys(TIERS, 0))  # found relations per tier
    band_agreements: list[bool] = field(default_factory=list)  # one per found relation
    distance_errors: list[int] = field(default_factory=list)
    # Found relations whose eris distance falls outside the reference's band, by the gene eris reports
    band_errors: set[AssignmentKey] = field(default_factory=set)
    errors: set[tuple[AssignmentKey, str]] = field(default_factory=set)

    def precision(self, tier: str) -> float:
        n = self.first_flanks - self.overcalls
        return self.precise[tier] / n if n else 0.0

    def recall(self, tier: str) -> float:
        n = self.expected - self.undetected
        return self.recalled[tier] / n if n else 0.0

    def f1(self, tier: str) -> float:
        p, r = self.precision(tier), self.recall(tier)
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def band_agreement(self) -> float:
        return sum(self.band_agreements) / len(self.band_agreements) if self.band_agreements else 0.0

    def causes(self) -> dict[str, int]:
        return {cause: sum(c == cause for _, c in self.errors) for cause in FP_CAUSES + FN_CAUSES}


def _eris_band(relation: FeatureRelation) -> str:
    return band(relation.distance_bp, relation.spatial in OVERLAP_SIDES)


def score_assignment(copies: list[ISCopy], genes: Iterable[str], loci: list, groups: dict[str, str],
                     place: Callable[[str], list[Placement]], cover: Callable[[object], list[Placement]],
                     reach_loci: list | None = None, lengths: dict[str, int] | None = None,
                     universe: str = 'own_copy') -> AssignmentScore:
    """
    Scores how eris assigns its own genes to IS sides (#52). `genes` are the ids of every gene eris called, `place`
    returns a gene's reference placements, and `cover` the reference placements of a locus's IS segments.
    `reach_loci` are the loci of a run with a larger hops budget, to tell budget misses apart. `universe` is one of
    UNIVERSES.
    """
    universe = _universe(copies, genes, place, universe)
    expected = _expected(copies, universe, lengths)
    by_gene: dict[str, list[ExpectedRelation]] = {}
    for e in expected:
        for gene in e.genes:
            by_gene.setdefault(gene, []).append(e)
    truth_groups = {c.group for c in copies}
    per_locus = [(locus, read_flanks(locus, groups)) for locus in loci]
    score = AssignmentScore(expected=len(expected))

    for f in (f for _, flanks in per_locus for f in first_flanks(flanks)):
        gene = f.relation.feature.id
        score.first_flanks += 1
        key = (f.group, f.side, gene)
        if not place(gene):
            score.errors.add((key, 'FP_unplaced'))
            continue
        if f.group not in truth_groups:
            score.overcalls += 1
            score.errors.add((key, 'FP_overcall'))
            continue
        nearest = {(e.group, e.side): e for e in by_gene.get(gene, [])}
        distances: dict[str, int] = {}
        for c in (c for c in copies if c.group == f.group):
            for p in universe.get(gene, []):
                for side, d in side_distances(c, p, lengths).items():
                    distances[side] = min(d, distances.get(side, d))
        expected_here = nearest.get((f.group, f.side))
        # The side tier contains the nearest tier: a gene between two copies can be nearest to the farther one
        on_nearer_side = f.side in distances and distances[f.side] == min(distances.values())
        score.precise['side'] += expected_here is not None or on_nearer_side
        if expected_here is not None:
            score.precise['nearest'] += 1
            score.precise['distance'] += expected_here.distance_band_agrees(f.relation)
        elif any(group == f.group for group, _ in nearest):
            score.errors.add((key, 'FP_side'))
        elif nearest:
            score.errors.add((key, 'FP_group'))
        else:
            score.errors.add((key, 'FP_not_nearest'))

    covers = [cover(locus) for locus, _ in per_locus]
    reported = [(i, locus_group(locus, groups), f) for i, (locus, flanks) in enumerate(per_locus) for f in flanks]
    reach_flanks = [f for locus in reach_loci or [] for f in read_flanks(locus, groups)]
    for e in expected:
        covering_loci = {i for i, (locus, _) in enumerate(per_locus) if locus_group(locus, groups) == e.group
                    and any(_half_overlap(p, c) for p in covers[i] for c in e.copies)}
        of_group = [(i, f) for i, group, f in reported if group == e.group and f.relation.feature.id in e.genes]
        on_side = [(i, f.relation) for i, f in of_group if f.side == e.side]
        if on_side:
            # The distance is read off a locus covering one of the copies; another locus may report the same gene
            # from a different copy, at that copy's distance
            r = min([r for i, r in on_side if i in covering_loci] or [r for _, r in on_side],
                    key=lambda r: (r.topological_dist, r.distance_bp))
            score.recalled['side'] += 1
            score.recalled['nearest'] += 1
            agrees = e.distance_band_agrees(r)
            score.recalled['distance'] += agrees
            score.band_agreements.append(agrees)
            if not agrees:
                score.band_errors.add((e.group, e.side, r.feature.id))
            score.distance_errors.append(e.distance_error(r))
            continue
        if not covering_loci:
            score.undetected += 1
            cause = 'FN_undetected'
        elif of_group:
            cause = 'FN_side'
        elif any(f.relation.feature.id in e.genes for _, _, f in reported):
            cause = 'FN_group'
        elif any(f.group == e.group and f.side == e.side and f.relation.feature.id in e.genes for f in reach_flanks):
            cause = 'FN_budget'
        else:
            cause = 'FN_unreported'
        score.errors.add((e.key, cause))
    return score


def tier_table(score: AssignmentScore) -> list[str]:
    """Precision, recall and F1 of each tier, one line each."""
    first, expected = score.first_flanks - score.overcalls, score.expected - score.undetected
    labels = {'side': 'side', 'nearest': 'side + nearest (headline)', 'distance': 'side + nearest + distance band'}
    return [f"  {labels[t]:32} precision {score.precise[t]}/{first} = {score.precision(t):.3f}  "
            f"recall {score.recalled[t]}/{expected} = {score.recall(t):.3f}  F1 {score.f1(t):.3f}" for t in TIERS]


def assignment_report(score: AssignmentScore) -> str:
    """The three tiers, the errors by cause, each error and each band disagreement, for the test log."""
    errors = sorted(score.errors, key=lambda e: (e[1], e[0]))
    causes = score.causes()
    return "\n".join([
        "assignment of eris's own genes to IS sides (IS-detection errors excluded):",
        *tier_table(score),
        f"  distance on found relations: band agreement {score.band_agreement:.3f}, error median "
        f"{median(score.distance_errors) if score.distance_errors else 0} bp, "
        f"max {max(score.distance_errors, default=0)} bp",
        "  (recall is the same in the side and nearest tiers: every expected relation is a nearest gene)",
        f"  excluded: FP_overcall {score.overcalls} of {score.first_flanks} first flanks, "
        f"FN_undetected {score.undetected} of {score.expected} expected relations",
        "  FP by cause: " + ", ".join(f"{c} {causes[c]}" for c in FP_CAUSES),
        "  FN by cause: " + ", ".join(f"{c} {causes[c]}" for c in FN_CAUSES),
        *(f"    {cause:15} {key}" for key, cause in errors),
        f"  distance band disagreements: {len(score.band_errors)}",
        *(f"    {key}" for key in sorted(score.band_errors)),
    ])
