from types import SimpleNamespace

import pytest

from eris.constants import Strand
from eris.genes import ContigGenes, GeneCall
from eris.interval import Interval
from eris.relation import StartSite
from eris.start_site import read_start_site

F, R = Strand.FORWARD, Strand.REVERSE


def _spans(genes):
    return [(g.start, g.end) for g in genes]


# GeneCall -------------------------------------------------------------------------------------------------------------
def test_a_gene_call_is_named_by_its_contig_start_and_end_in_one_based_closed_coordinates():
    gene = GeneCall("HG941718.1", 3334642, 3335068, R)

    assert (gene.id, gene.interval) == ("HG941718.1_3334643_3335068", Interval(3334642, 3335068, R))


def test_a_gene_call_is_hashable_with_its_start_site():
    sites = {GeneCall("c", 0, 90, F, StartSite(5, False)), GeneCall("c", 0, 90, F, StartSite(5, False))}

    assert len(sites) == 1


# Constructors ---------------------------------------------------------------------------------------------------------
def test_contig_genes_keep_the_order_they_are_given_in():
    genes = ContigGenes.from_spans("c", [(500, 600, F), (100, 200, R)])

    assert list(genes) == [GeneCall("c", 500, 600, F), GeneCall("c", 100, 200, R)]


def test_start_sites_are_read_from_the_sequence():
    sequence = b"AGGAGGCCCCCATGCCCCCCCCCTAA" + b"C" * 20
    records = [SimpleNamespace(start=11, end=26, strand=1)]

    [gene] = ContigGenes.from_records("c", records, sequence)

    assert gene == GeneCall("c", 11, 26, F, read_start_site(sequence, 11, 26, F))


def test_start_sites_can_be_given_per_gene():
    genes = ContigGenes.from_spans("c", [(0, 90, F), (100, 190, R)], start_sites=[StartSite(5, False), None])

    assert [g.start_site for g in genes] == [StartSite(5, False), None]


def test_without_a_sequence_or_start_sites_no_gene_has_a_start_site():
    assert [g.start_site for g in ContigGenes.from_spans("c", [(0, 90, F)])] == [None]


def test_start_sites_come_from_a_sequence_or_are_given_not_both():
    with pytest.raises(ValueError):
        ContigGenes.from_spans("c", [(0, 90, F)], sequence=b"A" * 100, start_sites=[None])


# Overlapping a span ---------------------------------------------------------------------------------------------------
def test_the_genes_overlapping_a_span_come_in_start_order():
    genes = ContigGenes.from_spans("c", [(700, 800, F), (100, 200, F), (150, 600, R), (900, 950, F)])

    assert _spans(genes.overlapping(180, 750)) == [(100, 200), (150, 600), (700, 800)]


# Reaching past a boundary (#109) --------------------------------------------------------------------------------------
def test_the_genes_reaching_past_a_boundary_forwards_come_nearest_first():
    genes = ContigGenes.from_spans("c", [(1700, 1800, F), (100, 200, F), (950, 1100, F), (1500, 1600, F)])

    assert _spans(genes.reaching_past(1000, 1)) == [(950, 1100), (1500, 1600), (1700, 1800)]


def test_the_genes_reaching_past_a_boundary_backwards_are_all_checked_though_one_nests_another():
    # Sorted by start, the ends run 900, 300, 450: a gene nesting another leaves them unsorted
    genes = ContigGenes.from_spans("c", [(100, 900, F), (200, 300, F), (350, 450, F), (700, 800, F)])

    assert _spans(genes.reaching_past(500, -1)) == [(100, 900), (350, 450), (200, 300)]


def test_genes_the_same_gap_past_a_boundary_come_in_walk_order():
    genes = ContigGenes.from_spans("c", [(300, 700, F), (350, 450, F), (100, 200, F), (150, 200, F)])

    assert _spans(genes.reaching_past(400, -1)) == [(350, 450), (300, 700), (150, 200), (100, 200)]
    assert _spans(genes.reaching_past(400, 1)) == [(300, 700), (350, 450)]


# Read along a strand --------------------------------------------------------------------------------------------------
def test_the_genes_read_along_the_forward_strand_keep_their_coordinates():
    genes = ContigGenes.from_spans("c", [(500, 600, R), (100, 200, F)])

    assert [(g.gene.start, g.start, g.end) for g in genes.along(F, 1000)] == [(100, 100, 200), (500, 500, 600)]


def test_the_genes_read_along_the_reverse_strand_come_from_the_contig_end_in_walk_coordinates():
    genes = ContigGenes.from_spans("c", [(500, 600, R), (100, 200, F)])

    assert [(g.gene.start, g.start, g.end) for g in genes.along(R, 1000)] == [(500, 400, 500), (100, 800, 900)]
