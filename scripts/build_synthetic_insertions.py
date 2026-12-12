"""
Builds a synthetic genome with exact effect truth: insertion sequences dropped into the EC958 chromosome at known
points, so eris's effect rule can be scored without the gene model or the IS ends getting in the way (docs/adr/0009).

Each insertion is one IS from the target database, in either orientation, with its family's target-site duplication:
the genome becomes `reference[:point] + site + IS + site + reference[point:]`, where `site` is the duplicated
`reference[point:point + tsd]`. RefSeq CDS coordinates are lifted over to the synthetic genome, so the truth needs no
reannotation.

**The truth rule**: a host CDS is `disrupted` if and only if the insertion point lies strictly inside it; every other
flank is `none`. What makes that rule exact is where the target sites are allowed to go: for every CDS a site touches,
it lies strictly inside, both ends clear of the CDS's own, or wholly outside it. A site flush with either end is
refused, because the duplication would leave a whole copy of the CDS on one side of the IS, so the insertion point
would lie inside a CDS it does not cut. A disrupted CDS is written as the two pieces the insertion leaves, one on each
side of the IS; the duplicated bases belong to both.

Insertions are at least 10 kb from the IS copies already in the genome and from each other, spread over ten IS of
different families and sizes, with orientation balanced against the host gene's strand. About a sixth are edge cases:
between two convergent genes about 20 bp apart (both `none`), inside the bases two genes share (both `disrupted`), and
1 bp outside a gene end (`none`). Everything is drawn from one seeded RNG, so a seed gives byte-identical outputs.

Usage:
    uv run python scripts/build_synthetic_insertions.py GENOME GFF BED TARGETS [-o OUTDIR] [-p PREFIX]
        [-r REPLICON] [-s SEED] [--max-flank-distance BP] [--flank-genes N]

    GENOME   data/EC958_complete_genome.fasta (the chromosome HG941718.1 is used)
    GFF      GCF_000285655.3_EC958.v1_genomic.gff.gz
    BED      data/complete_ec958_IS.reanotated.sorted.bed (the IS copies already in the genome)
    TARGETS  data/IS.mmi, or any FASTA of target sequences, named '<IS>_<family>_<group>'
"""
import argparse
import hashlib
import itertools
import random
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

# The relation truth builder owns the GFF reader and the side-and-distance rule; both are reused here unchanged
sys.path.insert(0, str(Path(__file__).parent))
from build_relation_truth import Cds, cds_fields, read_bed, read_gff, relate, write_tsv

CHROMOSOME = 'HG941718.1'
SYNTHETIC_SUFFIX = '_synthetic'
MIN_SPACING = 10_000  # bp between insertion points
IS_MARGIN = 10_000  # bp either side of an IS copy already in the genome
MAX_FLANK_DISTANCE = 5000  # bp; eris's default, so the truth lists the flanks eris can reach
FLANK_BUDGET = 3  # flanks per side; eris's default
COMPLEMENT = str.maketrans('ACGTNacgtn', 'TGCANtgcan')

# Ten IS, one per family, from 766 to 2704 bp, with their families' target-site duplication. None shares an isoform
# group with an IS already in EC958 (tests/isoform_groups.tsv), so synthetic and natural copies never score as one.
# IS91 moves by rolling-circle transposition and duplicates nothing.
TARGET_CHOICES = (
    ('IS1N', 9), ('IS431mec', 8), ('IS481', 6), ('IS903', 9), ('IS911', 3),
    ('IS256', 8), ('IS10R', 9), ('ISL3', 8), ('IS91', 0), ('IS679', 8),
)
CONVERGENT_GAP = range(10, 41)  # bp between the two genes of a convergent pair
TRUTH_FIELDS = ['is_id', 'replicon', 'is_start', 'is_end', 'is_strand', 'side', 'locus_tag', 'gene', 'product',
                'cds_start', 'cds_end', 'cds_strand', 'partial', 'pseudo', 'distance_bp', 'effect', 'overlaps_target',
                'kind', 'piece']
MANIFEST_FIELDS = ['is_id', 'target', 'target_length', 'target_md5', 'tsd', 'strand', 'kind', 'reference_point',
               'synthetic_start', 'synthetic_end', 'host_strand', 'same_strand_as_host', 'hosts']


@dataclass(frozen=True)
class Kind:
    """
    One kind of insertion: how many to try, whether it is anchored on a neighbouring pair of genes rather than one
    gene, and how many genes it must end up inside, which is how many the truth calls disrupted.
    """
    name: str
    count: int
    hosts: int
    paired: bool = False
    edge: bool = False  # an edge case, which the plan keeps to about a sixth of the insertions


KINDS = (
    Kind('mid_gene', 17, hosts=1),  # well inside a gene
    Kind('inside_left_end', 17, hosts=1),  # 1-10 bp past the gene's first base
    Kind('inside_right_end', 17, hosts=1),  # 1-10 bp before its last
    Kind('at_stop', 17, hosts=1),  # in the stop codon
    Kind('outside_gene', 17, hosts=0),  # 1-50 bp outside a gene end
    Kind('convergent_pair', 5, hosts=0, paired=True, edge=True),  # in the gap between two convergent genes
    Kind('shared_bases', 5, hosts=2, paired=True, edge=True),  # in the bases two genes share
    Kind('one_bp_outside', 5, hosts=0, edge=True),  # 1 bp outside a gene end
)
EDGE_KINDS = tuple(kind.name for kind in KINDS if kind.edge)


@dataclass(frozen=True)
class Target:
    """One IS from the target database, with the length of the target site its family duplicates."""
    name: str  # IS1N
    identifier: str  # IS1N_IS1_unknown, as the database names it
    sequence: str
    tsd: int


@dataclass(frozen=True)
class Insertion:
    copy_name: str  # IS1N_1
    target: Target
    strand: str  # the orientation the IS is inserted in
    point: int  # 0-based reference coordinate of the first base of the target site
    kind: str
    hosts: tuple[str, ...]  # locus tags of the CDS the insertion point lies strictly inside

    @property
    def added_length(self) -> int:
        """How many bases the insertion adds: the IS and the second copy of the target site."""
        return len(self.target.sequence) + self.target.tsd


def reverse_complement(sequence: str) -> str:
    return sequence.translate(COMPLEMENT)[::-1]


def read_fasta(path: Path) -> dict[str, str]:
    records, name, chunks = {}, None, []
    with open(path) as handle:
        for line in handle:
            if line.startswith('>'):
                if name:
                    records[name] = ''.join(chunks)
                name, chunks = line[1:].split()[0], []
            else:
                chunks.append(line.strip())
    if name:
        records[name] = ''.join(chunks)
    return records


def read_targets(path: Path) -> list[Target]:
    """The chosen IS from the target database, which is a FASTA or a minimap2 index."""
    if path.suffix == '.mmi':
        import mappy
        aligner = mappy.Aligner(str(path))
        sequences = {name: aligner.seq(name) for name in aligner.seq_names}
    else:
        sequences = read_fasta(path)
    by_name = {}
    for identifier, sequence in sorted(sequences.items()):
        by_name.setdefault(identifier.rsplit('_', 2)[0], (identifier, sequence))
    targets = []
    for name, tsd in TARGET_CHOICES:
        if name not in by_name:
            raise SystemExit(f'{name} is not in {path}')
        identifier, sequence = by_name[name]
        targets.append(Target(name, identifier, sequence.upper(), tsd))
    return targets


# Building the synthetic genome ----------------------------------------------------------------------------------------

def build_genome(reference: str, insertions: Iterable[Insertion]) -> str:
    """The reference with every insertion in place: at each point, the target site, the IS, then the site again."""
    pieces, cursor = [], 0
    for ins in sorted(insertions, key=lambda i: i.point):
        site_end = ins.point + ins.target.tsd
        sequence = ins.target.sequence if ins.strand == '+' else reverse_complement(ins.target.sequence)
        pieces += [reference[cursor:site_end], sequence, reference[ins.point:site_end]]
        cursor = site_end
    pieces.append(reference[cursor:])
    return ''.join(pieces)


class Liftover:
    """Reference coordinates read on the synthetic genome: each insertion shifts everything after its target site."""

    def __init__(self, insertions: Iterable[Insertion]):
        self._insertions = sorted(insertions, key=lambda i: i.point)

    def __call__(self, coord: int) -> int:
        """Where the reference base at `coord` sits in the synthetic genome."""
        return coord + sum(i.added_length for i in self._insertions if i.point + i.target.tsd <= coord)

    def end(self, coord: int) -> int:
        """
        Where a half-open end lands. An end follows the last base it covers, not the base it points at: a gene whose
        last base sits just before an insertion ends where the insertion starts, and must not be carried past the IS.
        """
        return self(coord - 1) + 1

    def span(self, insertion: Insertion) -> tuple[int, int]:
        """The IS's own bases in the synthetic genome, without the target site copies either side of it."""
        start = self(insertion.point + insertion.target.tsd) - insertion.added_length
        return start, start + len(insertion.target.sequence)


# Placing an insertion -------------------------------------------------------------------------------------------------

def hosts_at(point: int, tsd: int, genes: dict[str, Cds]) -> tuple[str, ...] | None:
    """
    The locus tags the target site `[point, point + tsd)` lies strictly inside, or None when the site touches a CDS
    boundary: the truth rule only holds for a site wholly inside a CDS, clear of both its ends, or wholly outside it.
    """
    hosts = []
    for tag, cds in genes.items():
        if point >= cds.end or point + tsd <= cds.start:
            continue  # wholly outside
        if cds.start < point and point + tsd < cds.end:
            hosts.append((cds.start, tag))
        else:
            return None
    return tuple(tag for _, tag in sorted(hosts))


def propose_point(kind: str, anchor: tuple[Cds, ...], tsd: int, rng: random.Random) -> int | None:
    """A candidate insertion point of this kind around the anchor gene (or pair), or None when it does not fit."""
    gene = anchor[0]
    if kind == 'mid_gene':
        quarter = (gene.end - gene.start) // 4
        low, high = gene.start + quarter, gene.end - quarter - tsd
    elif kind == 'inside_left_end':
        low, high = gene.start + 1, gene.start + 10
    elif kind == 'inside_right_end':
        low, high = gene.end - tsd - 10, gene.end - tsd - 1
    elif kind == 'at_stop':
        # Inside the stop codon, which is the last codon of a forward gene and the first bases of a reverse one. The
        # cut must leave the target site inside the gene, so a forward gene only works for an IS that duplicates at
        # most two bases; a longer site would reach past the gene's last base and leave the gene whole before the IS
        point = gene.end - tsd - 1 if gene.strand == '+' else gene.start + 1
        if gene.strand == '+' and point < gene.end - 3:
            return None
        return point if gene.start < point and point + tsd < gene.end else None
    elif kind in ('outside_gene', 'one_bp_outside'):
        distance = 1 if kind == 'one_bp_outside' else rng.randint(1, 50)
        return gene.end + distance if rng.random() < 0.5 else gene.start - tsd - distance
    elif kind == 'convergent_pair':
        low, high = gene.end, anchor[1].start - tsd
    elif kind == 'shared_bases':
        low, high = anchor[1].start + 1, gene.end - tsd - 1
    else:
        raise ValueError(f'unknown kind: {kind}')
    return rng.randint(low, high) if low <= high else None


def can_anchor(cds: Cds) -> bool:
    """Whether an insertion may be placed against this gene: only a complete CDS gives an exact truth label."""
    return cds.coding and not cds.partial and not cds.pseudo


def anchors(kind: Kind, by_start: list[Cds]) -> list[tuple[Cds, ...]]:
    """The genes, or neighbouring gene pairs, an insertion of this kind can be placed against."""
    if not kind.paired:
        return [(cds,) for cds in by_start]
    pairs = []
    for left, right in itertools.pairwise(by_start):
        convergent = left.strand == '+' and right.strand == '-' and right.start - left.end in CONVERGENT_GAP
        if convergent if kind.name == 'convergent_pair' else right.start < left.end:
            pairs.append((left, right))
    return pairs


def plan_insertions(genes: dict[str, Cds], targets: list[Target], forbidden: list[tuple[int, int]], seed: int,
                    plan: tuple[Kind, ...] = KINDS) -> list[Insertion]:
    """
    Where every insertion goes. One slot per planned insertion, each with its IS taken round-robin so the kinds are
    spread over the targets; slots are shuffled so no kind is starved when the genome runs out of room. A slot is
    dropped when no anchor gives a point that keeps its target site clear of gene boundaries, the forbidden zones and
    the insertions already placed.

    An insertion is anchored on a complete CDS, but `genes` must hold every annotated gene on the replicon: a site
    that touched a partial, pseudo or non-coding gene would cut one the truth never labels.
    """
    rng = random.Random(seed)  # noqa: S311  a seeded RNG is the point: the same seed must rebuild the same set
    by_start = sorted((cds for cds in genes.values() if can_anchor(cds)), key=lambda c: (c.start, c.end))
    slots = [(kind, targets[n % len(targets)])
             for n, kind in enumerate(k for kind in plan for k in [kind] * kind.count)]
    rng.shuffle(slots)

    placed: list[Insertion] = []
    points: list[int] = []
    for order, (kind, target) in enumerate(slots):
        candidates = anchors(kind, by_start)
        rng.shuffle(candidates)
        for anchor in candidates:
            point = propose_point(kind.name, anchor, target.tsd, rng)
            if point is None or not _is_clear(point, target.tsd, points, forbidden):
                continue
            hosts = hosts_at(point, target.tsd, genes)
            if hosts is None or len(hosts) != kind.hosts:
                continue
            with_host = sum(1 for i in placed if i.hosts)
            strand = _orientation(anchor[0], hosts, with_host if hosts else order)
            placed.append(Insertion('', target, strand, point, kind.name, hosts))
            points.append(point)
            break
    return _number_copies(placed)


def _orientation(gene: Cds, hosts: tuple[str, ...], order: int) -> str:
    """
    The IS's strand. Insertions with a host gene alternate same and opposite strand as they are placed, so the two
    are balanced over the set; one with no host gene alternates + and -.
    """
    if not hosts:
        return '+' if order % 2 == 0 else '-'
    return gene.strand if order % 2 == 0 else ('-' if gene.strand == '+' else '+')


def _is_clear(point: int, tsd: int, points: list[int], forbidden: list[tuple[int, int]]) -> bool:
    if any(start <= point + tsd and point <= end for start, end in forbidden):
        return False
    return all(abs(point - other) >= MIN_SPACING for other in points)


def _number_copies(insertions: list[Insertion]) -> list[Insertion]:
    """Numbers the copies of each IS in genome order, as the truth BED names them."""
    counts: dict[str, int] = {}
    named = []
    for ins in sorted(insertions, key=lambda i: i.point):
        counts[ins.target.name] = counts.get(ins.target.name, 0) + 1
        named.append(Insertion(f'{ins.target.name}_{counts[ins.target.name]}', ins.target, ins.strand, ins.point,
                               ins.kind, ins.hosts))
    return named


def forbidden_zones(bed: dict, replicon: str) -> list[tuple[int, int]]:
    """Where no insertion may go: around every IS copy already in the genome."""
    return sorted((max(0, start - IS_MARGIN), end + IS_MARGIN)
                  for (bed_replicon, start, end) in bed if bed_replicon == replicon)


# The effect truth -----------------------------------------------------------------------------------------------------

def _piece(cds: Cds, start: int, end: int, replicon: str) -> Cds:
    """One of the two pieces an insertion leaves of a CDS: partial, since the insertion cut it."""
    return Cds(replicon, start, end, cds.strand, partial=True, pseudo=cds.pseudo, gene=cds.gene, product=cds.product)


def build_truth(insertions: Iterable[Insertion], genes: dict[str, Cds], lift: Liftover, replicon: str,
                max_flank_distance: int = MAX_FLANK_DISTANCE, flank_budget: int = FLANK_BUDGET) -> list[dict]:
    """
    One row per truth relation, in synthetic coordinates: the two pieces of each disrupted host gene, and the nearest
    intact flanks on each side. A disrupted piece is always written; an intact flank only within the flank distance,
    and only the nearest `flanks` of its side.
    """
    by_start = sorted(genes.items(), key=lambda tc: (tc[1].start, tc[0]))
    rows = []
    for ins in sorted(insertions, key=lambda i: i.point):
        is_start, is_end = lift.span(ins)
        fields = {'is_id': ins.copy_name, 'replicon': replicon, 'is_start': is_start, 'is_end': is_end,
                  'is_strand': ins.strand, 'kind': ins.kind,
                  'overlaps_target': ''}  # insertions are 10 kb clear of the genome's own IS copies
        on_side: dict[str, list[dict]] = {'upstream': [], 'downstream': []}
        for tag, cds in by_start:
            if tag in ins.hosts:
                left, right = ('5prime', '3prime') if cds.strand == '+' else ('3prime', '5prime')
                for name, piece in ((left, _piece(cds, lift(cds.start), is_start, replicon)),
                                    (right, _piece(cds, is_end, lift.end(cds.end), replicon))):
                    side, distance = relate(is_start, is_end, ins.strand, piece)
                    rows.append({**fields, **cds_fields(tag, piece), 'side': side, 'distance_bp': distance,
                                 'effect': 'disrupted', 'piece': name})
                continue
            if not cds.coding:
                continue  # eris reports gene calls, so a tRNA or rRNA gene is never one of its flanks
            moved = Cds(replicon, lift(cds.start), lift.end(cds.end), cds.strand, cds.partial, cds.pseudo, cds.gene,
                        cds.product)
            side, distance = relate(is_start, is_end, ins.strand, moved)
            if side in on_side and distance <= max_flank_distance:
                on_side[side].append({**fields, **cds_fields(tag, moved), 'side': side, 'distance_bp': distance,
                                      'effect': 'none', 'piece': ''})
        for found in on_side.values():
            rows += sorted(found, key=lambda r: r['distance_bp'])[:flank_budget]
    return rows


# Output ---------------------------------------------------------------------------------------------------------------

def write_fasta(path: Path, name: str, sequence: str, width: int = 70):
    with open(path, 'w') as handle:
        handle.write(f'>{name}\n')
        for start in range(0, len(sequence), width):
            handle.write(sequence[start:start + width] + '\n')


def write_bed(path: Path, insertions: Iterable[Insertion], lift: Liftover, replicon: str):
    with open(path, 'w') as handle:
        for ins in sorted(insertions, key=lambda i: i.point):
            start, end = lift.span(ins)
            handle.write(f'{replicon}\t{start}\t{end}\t{ins.copy_name}\t0\t{ins.strand}\n')


def manifest_rows(insertions: Iterable[Insertion], genes: dict[str, Cds], lift: Liftover) -> list[dict]:
    """The manifest: every insertion with the database sequence it used, so the run can be traced back."""
    rows = []
    for ins in sorted(insertions, key=lambda i: i.point):
        start, end = lift.span(ins)
        host_strands = {genes[tag].strand for tag in ins.hosts}
        same = '' if len(host_strands) != 1 else str(ins.strand in host_strands)
        rows.append({
            'is_id': ins.copy_name, 'target': ins.target.identifier, 'target_length': len(ins.target.sequence),
            'target_md5': hashlib.md5(ins.target.sequence.encode()).hexdigest(),  # noqa: S324  identity, not security
            'tsd': ins.target.tsd, 'strand': ins.strand, 'kind': ins.kind, 'reference_point': ins.point,
            'synthetic_start': start, 'synthetic_end': end, 'host_strand': ''.join(sorted(host_strands)),
            'same_strand_as_host': same, 'hosts': ','.join(ins.hosts)})
    return rows


def write_outputs(outdir: Path, prefix: str, replicon: str, reference: str, genes: dict[str, Cds],
                  targets: list[Target], forbidden: list[tuple[int, int]], seed: int,
                  max_flank_distance: int = MAX_FLANK_DISTANCE,
                  flank_budget: int = FLANK_BUDGET) -> tuple[list[Insertion], list[dict]]:
    """Plans the insertions and writes the synthetic genome, the insertion BED, the effect truth and the manifest."""
    insertions = plan_insertions(genes, targets, forbidden, seed)
    lift = Liftover(insertions)
    synthetic = replicon + SYNTHETIC_SUFFIX
    truth = build_truth(insertions, genes, lift, synthetic, max_flank_distance, flank_budget)

    outdir.mkdir(parents=True, exist_ok=True)
    out = lambda suffix: outdir / f'{prefix}{suffix}'
    write_fasta(out('.fasta'), synthetic, build_genome(reference, insertions))
    write_bed(out('_insertions.bed'), insertions, lift, synthetic)
    write_tsv(out('_effect_truth.tsv'), truth, TRUTH_FIELDS)
    write_tsv(out('_manifest.tsv'), manifest_rows(insertions, genes, lift), MANIFEST_FIELDS)
    return insertions, truth


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('genome', type=Path)
    parser.add_argument('gff', type=Path)
    parser.add_argument('bed', type=Path)
    parser.add_argument('targets', type=Path)
    parser.add_argument('-o', '--outdir', type=Path, default=Path('data/synthetic'))
    parser.add_argument('-p', '--prefix', default='ec958_synthetic')
    parser.add_argument('-r', '--replicon', default=CHROMOSOME)
    parser.add_argument('-s', '--seed', type=int, default=0)
    parser.add_argument('--max-flank-distance', type=int, default=MAX_FLANK_DISTANCE)
    parser.add_argument('--flank-genes', type=int, default=FLANK_BUDGET, dest='flank_budget')
    args = parser.parse_args(argv)

    reference = read_fasta(args.genome)[args.replicon]
    # Every annotated gene on the replicon: insertions are anchored on the complete CDS among them, but no target
    # site may touch any of the others either
    genes = {tag: cds for tag, cds in read_gff(args.gff).items() if cds.replicon == args.replicon}
    insertions, truth = write_outputs(args.outdir, args.prefix, args.replicon, reference, genes,
                                      read_targets(args.targets), forbidden_zones(read_bed(args.bed), args.replicon),
                                      args.seed, args.max_flank_distance, args.flank_budget)

    kinds = {kind.name: sum(i.kind == kind.name for i in insertions) for kind in KINDS}
    effects = {e: sum(r['effect'] == e for r in truth) for e in ('disrupted', 'none')}
    print(f'{len(insertions)} insertions ({kinds}) and {len(truth)} truth relations ({effects}) '
          f'written to {args.outdir}/{args.prefix}.*', file=sys.stderr)


if __name__ == '__main__':
    main()
