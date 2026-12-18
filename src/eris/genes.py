"""
A contig's gene calls: each gene the gene finder predicts on it, with its start site, and the queries the passenger
sweep and the flank search ask of them. The genes are held sorted by start, and the sort is kept in here.
"""
from collections.abc import Iterable, Iterator, Sequence
from typing import NamedTuple, Optional, Protocol, Union, cast, overload

import numpy as np

from eris.constants import Strand
from eris.interval import Interval, IntervalBatch
from eris.relation import StartSite
from eris.start_site import read_start_site


# Classes --------------------------------------------------------------------------------------------------------------
class GeneRecord(Protocol):
    """A gene as the gene finder calls it: 0-based, half-open, on strand 1 or -1."""
    start: int
    end: int
    strand: int


class GeneCall(NamedTuple):
    """
    One gene the gene finder predicts on a contig.

    Attributes:
        contig: Its contig.
        start: Its start on the contig, 0-based.
        end: Its end on the contig, exclusive.
        strand: The strand it is read on.
        start_site: What its sequence says about its start codon (#126), or None if not read.
    """
    contig: str
    start: int
    end: int
    strand: Strand
    start_site: Optional[StartSite] = None

    @property
    def id(self) -> str:
        """Its gene ID, which the report, GFF and FASTA share (see `gene_id`)."""
        return gene_id(self.contig, self.start, self.end)

    @property
    def interval(self) -> Interval:
        """Where it lies on its contig."""
        return Interval(self.start, self.end, self.strand)


class WalkGene(NamedTuple):
    """A gene call as a walk reads it along one strand of its contig: `start` and `end` are in walk coordinates."""
    gene: GeneCall
    start: int
    end: int


class ContigGenes(Sequence[GeneCall]):
    """
    One contig's gene calls, in the order they were given, and three queries on them. Each query returns gene calls;
    which gene lies where in the sort by start is kept in here.
    """
    __slots__ = ('_batch', '_calls')

    def __init__(self, calls: Iterable[GeneCall]):
        """
        Args:
            calls: The contig's gene calls, in any order.
        """
        self._calls = tuple(calls)
        self._batch = IntervalBatch(np.array([g.start for g in self._calls], dtype=np.int64),
                                    np.array([g.end for g in self._calls], dtype=np.int64),
                                    np.array([g.strand for g in self._calls], dtype=np.int8)).sort()

    @classmethod
    def from_records(cls, contig: str, records: Iterable[GeneRecord], sequence: bytes) -> 'ContigGenes':
        """The genes called on `contig`, its sequence `sequence`, each with its start site read from it."""
        return cls(_call(contig, r.start, r.end, Strand(r.strand), sequence) for r in records)

    @classmethod
    def from_spans(cls, contig: str, spans: Iterable[tuple[int, int, Strand]], *, sequence: Optional[bytes] = None,
                   start_sites: Optional[Iterable[Optional[StartSite]]] = None) -> 'ContigGenes':
        """
        Genes from their (start, end, strand) on `contig`, with start sites read from `sequence` or given one per gene
        in `start_sites`; with neither, no gene has one. ValueError if both are given.
        """
        spans = list(spans)
        if sequence is not None and start_sites is not None:
            raise ValueError("Start sites are read from a sequence or given, not both")
        if sequence is not None:
            return cls(_call(contig, s, e, Strand(strand), sequence) for s, e, strand in spans)
        sites = list(start_sites) if start_sites is not None else [None] * len(spans)
        return cls(GeneCall(contig, int(s), int(e), Strand(strand), site)
                   for (s, e, strand), site in zip(spans, sites, strict=True))

    def __len__(self) -> int:
        return len(self._calls)

    @overload
    def __getitem__(self, index: int) -> GeneCall: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[GeneCall, ...]: ...

    def __getitem__(self, index: Union[int, slice]) -> Union[GeneCall, tuple[GeneCall, ...]]:
        return self._calls[index]

    def overlapping(self, start: int, end: int) -> list[GeneCall]:
        """The genes overlapping the span from `start` to `end`, in start order."""
        return [self._at_rank(i) for i in self._batch.query(start, end)]

    def reaching_past(self, boundary: int, direction: int) -> Iterator[GeneCall]:
        """
        The genes that reach past `boundary` walking in `direction` (1 forwards, -1 backwards), crossing it or wholly
        past it, nearest first by their gap to it, a crossing gene's being 0. Sorted by start, walking backwards the
        gene ends are unsorted wherever one gene nests another, and a search on them can miss or misplace a gene (#109):
        every gene is checked instead. Genes the same gap away come in the order they lie along the walk.
        """
        starts, ends = self._batch.starts, self._batch.ends
        if direction == -1:
            reaching = np.flatnonzero(starts < boundary)[::-1]
            gaps = np.maximum(0, boundary - ends[reaching])
        else:
            reaching = np.flatnonzero(ends > boundary)
            gaps = np.maximum(0, starts[reaching] - boundary)
        return (self._at_rank(i) for i in reaching[np.argsort(gaps, kind='stable')])

    def along(self, strand: Strand, length: int) -> Iterator[WalkGene]:
        """
        The genes as a walk reads them along `strand` of the contig, `length` bp long, in walk order: on REVERSE, from
        the contig's end, each laid on the walk from there.
        """
        n = len(self._batch)
        if strand == Strand.FORWARD:
            for i in range(n):
                yield WalkGene(self._at_rank(i), int(self._batch.starts[i]), int(self._batch.ends[i]))
        else:
            for i in range(n - 1, -1, -1):
                start, end = int(self._batch.starts[i]), int(self._batch.ends[i])
                yield WalkGene(self._at_rank(i), length - end, length - start)

    def _at_rank(self, rank: int) -> GeneCall:
        """The gene at `rank` in the sort by start."""
        return self._calls[int(cast(np.ndarray, self._batch.original_indices)[rank])]


# Functions ------------------------------------------------------------------------------------------------------------
def gene_id(contig: str, start: int, end: int) -> str:
    """The gene ID of a gene call from `start` to `end` on `contig`: its contig, start and end, 1-based and closed."""
    return f"{contig}_{start + 1}_{end}"


def _call(contig: str, start: int, end: int, strand: Strand, sequence: bytes) -> GeneCall:
    """A gene call with its start site read from its contig's `sequence`."""
    start, end = int(start), int(end)
    return GeneCall(contig, start, end, strand, read_start_site(sequence, start, end, strand))
