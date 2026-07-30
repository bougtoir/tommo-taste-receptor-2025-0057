"""Unit tests for taste_drug.genes."""

from taste_drug import genes


def test_gene_lists():
    assert len(genes.TAS1R_GENES) == 3
    assert len(genes.TAS2R_GENES) == 7
    assert len(genes.SCNN1_GENES) == 4
    assert len(genes.TASTE_TRANSDUCTION_GENES) == 6
    assert len(genes.TASTE_RECEPTOR_GENES) == 20
    assert "TAS2R14" in genes.TASTE_RECEPTOR_GENES
    assert "SCNN1B" in genes.TASTE_RECEPTOR_GENES


def test_group_coverage():
    all_genes = []
    for g in genes.TASTE_GENE_GROUPS.values():
        all_genes.extend(g)
    assert set(all_genes) == set(genes.TASTE_RECEPTOR_GENES)
