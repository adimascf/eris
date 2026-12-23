# `eris` 🧬🍏✨

[![Tests](https://github.com/adimascf/eris/actions/workflows/ci.yml/badge.svg)](https://github.com/adimascf/eris/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/adimascf/eris.svg)](LICENSE)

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

`eris` requires **Python 3.11 or later**. It is not on PyPI or bioconda yet, so install a tagged release from GitHub:

```bash
pip install "git+https://github.com/adimascf/eris@v0.1.0"
```

In a conda or Snakemake environment file, pick the Python version that has a prebuilt `pyfgs` for your platform, so
pip doesn't need Rust to compile it. On x86-64 Linux:

```yaml
channels:
  - conda-forge
dependencies:
  - python=3.12
  - pip
  - pip:
      - git+https://github.com/adimascf/eris@v0.1.0
```

On an Apple Silicon Mac:

```yaml
channels:
  - conda-forge
dependencies:
  - python=3.14
  - pip
  - c-compiler
  - zlib
  - pip:
      - --no-binary=mappy
      - git+https://github.com/adimascf/eris@v0.1.0
```

`pyfgs` 0.0.3 has wheels for Python 3.12 on x86-64 Linux and Windows and for Python 3.14 on Apple Silicon macOS;
anywhere else, such as an Intel Mac, pip builds it from source and needs a Rust toolchain (add `rust` to the
environment's dependencies).

pip builds `mappy` from source, which needs a C compiler and the zlib headers. On Linux, install them with the system
(`zlib1g-dev` on Debian and Ubuntu). The Mac file above takes both from conda-forge. It also skips `mappy`'s only wheel,
for Python 3.14 on Apple Silicon macOS (`mappy` 2.31): that wheel looks for zlib at `/opt/local/lib/libz.1.dylib`,
which only MacPorts installs, and without MacPorts `eris` fails on start with `Library not loaded`. If you installed
with plain pip and hit that error, rebuild `mappy` from source:

```bash
pip install --force-reinstall --no-binary mappy mappy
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
* `-o`, `--outprefix`: Prefix for all generated output files. Without it, eris prints the report to stdout and writes no other files.
* `-m`, `--mode`: `collapse` (default) reports each repeat once, with its copy number; `variant` reports each copy of a repeat as its own locus, with its fractional depth.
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

### Report columns

The report has one row per gene related to a locus. A locus with no gene in reach still gets one row, with `gene_id` `None`, `context` `NONE` and `dist_bp` `-1`.

| Column | Meaning |
|---|---|
| `locus_id` | The locus. All rows for one locus share it. |
| `target` | The target or targets found at the locus, comma-separated. |
| `target_identity` | Each target's identity (matching bases over aligned bases, gaps counted), in the same order as `target`. |
| `contig_path` | The contigs the target runs through, in the target's direction, each with the strand it is read on (e.g. `ctgA+,ctgB-`). A local locus has one contig. |
| `gene_id` | The related gene, as `{contig}_{start}_{end}`. |
| `context` | Where the gene sits relative to the target, read in the target's direction: `INSIDE`, `UPSTREAM`, `DOWNSTREAM`, or, for a gene that crosses a target end, `OVERLAPPING_START`, `OVERLAPPING_END` or `OVERLAPPING` (both ends). |
| `dist_bp` | Gap in bp between the gene and the target. A gene that overlaps the target is 0. |
| `topo_hops` | Assembly graph steps from the target's contig to the gene's contig; 0 on the same contig. |
| `orientation` | The gene's strand relative to the target: `same strand`, `opposite strand`, or `-` when either has no strand. |
| `effect` | `DISRUPTED` when the target breaks the gene, otherwise `NONE`. |

The last columns depend on `--mode`. In `variant` mode there is one:

| Column | Meaning |
|---|---|
| `fractional_depth` | Read depth of the locus's path relative to the contig it starts from, to flag sub-clonal copies. `NA` without read depth. |

In `collapse` mode (the default) there are four:

| Column | Meaning |
|---|---|
| `copy_number` | Copies of the target per replicon, from the read depth of the contigs next to the repeat. A locus in unique sequence is 1. `NA` for a repeat when the assembly has no read depth. |
| `copy_number_edges` | Copies counted from the graph links into and out of the repeat instead of depth, given even without read depth; 0 when `copy_fallback` is `true`. |
| `copy_tiers` | How the copies split by depth tier, as `copies@depth` (e.g. `2@45.1x,1@90.3x`). |
| `copy_fallback` | `true` when the repeat had no neighbouring contigs to measure against, so its depth was compared with the genome's baseline depth instead. |

## 💻 Development

`eris` uses [`hatch`](https://hatch.pypa.io/) for build and environment management.

To set up a local development environment ([uv](https://docs.astral.sh/uv/getting-started/installation/) needs to be installed):
```bash
# Clone the repository
git clone https://github.com/adimascf/eris.git
cd eris
make dev
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for how changes are made.

### Running Tests & Linting

`eris` enforces rigorous type checking and linting.

```bash
# Run tests
uv run python -m pytest

# Run static type checking
uv run mypy

# Run linting (pyproject.toml sets fix = true, so --no-fix only reports)
uvx ruff check --no-fix
```

## 📝 License

eris is released under the GNU General Public License v3.0. See [LICENSE](LICENSE).

## 🤝 Authors

* **Tom Stanton** - [tomdstanton@gmail.com](mailto:tomdstanton@gmail.com)
* **Achmad Dimas Cahyaning Furqon** - [d.furqon@uq.edu.au](mailto:d.furqon@uq.edu.au)

Tom Stanton wrote eris and its first releases at [tomdstanton/eris](https://github.com/tomdstanton/eris). Development
continues here, at [adimascf/eris](https://github.com/adimascf/eris); please open issues and pull requests here.

## 📖 Citing eris

If you use eris, please cite it using the metadata in [CITATION.cff](CITATION.cff). GitHub's "Cite this repository"
button gives the same in APA and BibTeX.

---

![eris](https://static.wikia.nocookie.net/dreamworks/images/6/6f/Sinbad-disneyscreencaps.com-1100.jpg/revision/latest?cb=20240311205845)