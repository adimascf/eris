"""
The one fixture the flank and pipeline tests build their gene calls with, and names to read them back by.
"""
from typing import Optional

from eris.constants import Strand
from eris.genes import ContigGenes, GeneCall

# Each gene ID's position on its contig, as the genes were last built. A test reads its own genes back by it
_POSITIONS: dict[str, int] = {}


def contig_genes(genes: dict, start_sites: Optional[dict] = None) -> dict[str, ContigGenes]:
    """
    genes: contig -> [(start, end)] of its genes on '+', or [(start, end, strand)], in start order.
    start_sites: contig -> each of its genes' start site, in the same order; a contig left out has none.
    """
    built = {c: ContigGenes.from_spans(c, [(g[0], g[1], g[2] if len(g) > 2 else Strand.FORWARD) for g in spans],
                                       start_sites=(start_sites or {}).get(c))
             for c, spans in genes.items()}
    for contig in built.values():
        _POSITIONS.update((gene.id, n) for n, gene in enumerate(contig))
    return built


def index_of(gene: GeneCall) -> int:
    """The gene's position, from 0, in the list its contig's genes were given in."""
    return _POSITIONS[gene.id]


def name_of(gene_id: str) -> str:
    """A gene's name, gene_<contig>_<n> with n its position from 1, from its gene ID."""
    return f"gene_{gene_id.rsplit('_', 2)[0]}_{_POSITIONS[gene_id] + 1}"
