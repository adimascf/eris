# `eris` 🧬🍏✨

[![PyPI version](https://img.shields.io/pypi/v/eris.svg)](https://pypi.org/project/pyeris/)
[![Python versions](https://img.shields.io/pypi/pyversions/eris.svg)](https://pypi.org/project/pyeris/)
[![Documentation](https://img.shields.io/badge/docs-GitHub_Pages-blue.svg)](https://tomdstanton.github.io/eris/)
[![License](https://img.shields.io/github/license/tomdstanton/eris.svg)](LICENSE)

⋆⁺‧₊☽◯☾₊‧⁺⋆ **Graph-aware contextual annotation of targeted genomic features.** ⋆⁺‧₊☽◯☾₊‧⁺⋆

`eris` is a bioinformatics pipeline designed to resolve and annotate shattered genomic
features (like mobile genetic elements or structural variants) directly from assembly graphs.
By employing a dynamic "Anchor-and-Traverse" depth-first search through de Bruijn/string graphs (GFA),
`eris` stitches together split alignments across multiple micro-contigs, bridging sequence
bubbles and gaps.

It uses the read depth of each contig in the assembly graph to estimate how many copies of each target a replicon carries, and to tell dominant wild-type structures from rare sub-clonal insertions with fractional depth.

---

## 🚀 Features

* **Graph-Aware Traversal:** Walks the assembly graph to bridge micro-contigs the aligner can't place and to join targets split across contigs.
* **Copy Number Estimation:** Uses graph read depth to estimate a target's copy number per replicon, from the highest depth in the target hub and the number of edges into and out of the hub. Eight copies of an IS on a plasmid present at two copies per cell is a copy number of 8, not 16. Where eris can tell the copies apart by depth tier, it also reports how they split across tiers.
* **Sub-Clonal Resolution:** Uses graph read depth (`DP`, `dp` or `depth` tags) to calculate fractional depth, which separates low-frequency variant bubbles from dominant paths. If any contig lacks a depth tag, eris warns and reports fractional depth, and the copy number of collapsed repeats, as `NA`.
* **Contextual Annotation:** Walks across stitched paths to identify internal passenger genes (e.g., AMR genes trapped inside transposons) and flanking genomic context.
* **High Performance:** Uses `numpy`, `numba`, and `mappy` (Minimap2) for speed.
* **Standardized Outputs:** Generates tabular reports (TSV), locus-specific FASTAs, and GFF3/FAA annotations from `pyfgs`.

## 📦 Installation

`eris` requires **Python 3.11 or later**.

Install directly from PyPI:
```bash
pip install pyeris
```

### Dependencies

`eris` relies on the following core libraries:

* `numpy` (>=2.4)
* `numba` (>=0.65)
* `mappy` (>=2.3)
* `pyfgs` (>=0.0.1)
* `biopython` (>=1.87)

## 🛠️ Usage

`eris` installs a command-line interface `eris` for immediate use.

```bash
eris -i assembly.gfa -d targets.fasta -o results/sample_A
```

### Basic Arguments
* `-i`, `--genome`: Path to a genome in fasta or GFA format (can be compressed). GFA is heavily recommended to utilize topological stitching.
* `-d`, `--targets`: Path to target nucleotide features (fasta or pre-indexed `.mmi`).
* `-o`, `--outprefix`: Prefix for all generated output files.
* `-f`, `--feature-type`: The type of feature to annotate (default: `CDS`).
* `--flank-genes`: Maximum number of flanking genes to report on each side of a target (default: `3`). It counts genes, not graph steps: genes on the target's own contig are counted first, and the rest of the budget goes to the assembly graph, where contigs that carry no gene do not use it up (so the `topo_hops` column can exceed it). In collapse mode the budget applies along each branch of the assembly graph, so every copy of a collapsed repeat gets its own flanks; in variant mode each copy is already its own locus, and the budget is shared across branches. `--hops` is a deprecated alias that still works but prints a warning.
* `--max-flank-distance`: Maximum distance in base pairs from a target to a contextual gene (default: `5000`). It applies on the target's own contig and across the assembly graph alike, so a complete genome and a fragmented assembly follow the same rule: `--flank-genes` caps how many flanks are reported, this caps how far away they can be.
* `--tolerance`: Target alignments up to this many base pairs apart are merged into one locus (default: `0`). At `0`, alignments share a locus only when they share at least half the shorter alignment, as near-identical targets aligning to one target copy do. Two target copies that sit end to end are two loci, each with its own strand and flanks, and each is the other's flank on the shared side.
* `-c`, `--min-coverage`: Minimum target coverage, a fraction from `0.0` to `1.0`, required to report a locus target (default: `0.3`).
* `--min-identity`: Minimum target identity (matching bases over aligned bases, gaps counted), a fraction from `0.0` to `1.0`, required to report a locus target (default: `0.0`, no filtering). A stitched locus is kept or dropped on the identity pooled over its fragments.
* `--overlap-gene-fraction`: A gene crossing a target end with at least this fraction of its length inside the target, from `0.0` to `1.0`, is taken as the target's own gene, such as an IS's transposase sticking out where the alignment stops short of the IS end. A passenger (a gene on the target's own contig) is then reported as INSIDE rather than disrupted; a flank (a gene the flank search reaches, such as one on the next contig across a link) is skipped as a piece of the target and does not use up `--flank-genes` (default: off, every crossing gene is reported as crossing). It is measured against where eris places the target end, including across links into the next contig.

### Outputs
Depending on the arguments provided, eris will output:

1. **`{prefix}_report.tsv`**: A detailed report of every resolved locus, including targets and their target identity, context (INSIDE, UPSTREAM, DOWNSTREAM), biological effects, topological hops, and fractional depths.
2. **`{prefix}_loci.fasta`**: The nucleotide sequence of each locus, with its contig path in the header. A local locus is its slice of the contig, on the contig's forward strand; a stitched locus is its target's extent read along the contig path, each contig on the strand it is read on and each edge overlap counted once.
3. **`{prefix}_assembly.gff`**: GFF3 annotation of the global features.
4. **`{prefix}_proteins.faa`**: Amino acid fasta of the global features.
5. **`{prefix}_cds.fna`**: Nucleotide fasta of the global features.

All positions are 1-based and closed, as in GFF. Each gene is named by its gene ID, `{contig}_{start}_{end}` (e.g. `HG941718.1_3334643_3335068`), in the report's `gene_id` column, the GFF `ID=` and the FASTA headers, so the files join on it.

## 📚 Documentation

For detailed guides, API reference, and advanced configuration, visit the [eris Documentation](https://tomdstanton.github.io/eris/).

## 💻 Development

`eris` uses [`hatch`](https://hatch.pypa.io/) for build and environment management.

To set up a local development environment ([uv](https://docs.astral.sh/uv/getting-started/installation/) needs to be installed):
```bash
# Clone the repository
git clone [https://github.com/tomdstanton/eris.git](https://github.com/tomdstanton/eris.git)
cd eris
make dev
```

### Running Tests & Linting

`eris` enforces rigorous type checking and linting.

```bash
# Run tests
pytest

# Run static type checking
mypy

# Run linting and formatting
ruff check
ruff format
```

## 📝 License

This project is licensed under the terms of the LICENSE file included in the repository.

## 🤝 Authors

* **Tom Stanton** - [tomdstanton@gmail.com](mailto:tomdstanton@gmail.com)

---

![eris](https://static.wikia.nocookie.net/dreamworks/images/6/6f/Sinbad-disneyscreencaps.com-1100.jpg/revision/latest?cb=20240311205845)