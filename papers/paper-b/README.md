# Joint State and Weight Adaptation in Looped Dory 2.0 4B and Single-Pass Qwen3.5-4B

[Manuscript](main.tex) · [Bibliography](../refs.bib) · [Figures](figures/) · [Source checker](check_paper.py)

Paper B compares learned initial recurrent states (S0), low-rank weight updates (D) and joint training. Dory uses a loop with per-visit feed-forward and attention updates. Qwen uses feed-forward updates only. The paper compares effects within each checkpoint. Data preparation, adaptation sites, generation limits and parameter counts differ between them.

## Build and verify

Run the commands below at the repository root. The manuscript needs Tectonic and the shared bibliography. Verification uses Git, Python 3.11 or newer and Poppler's `pdftotext`. The four vector PDFs are tracked. No model files, inference engine or private run journals are needed.

```sh
git fetch origin
git cat-file -e 'c29c46317d596816557f8a3175d34817e06d81cd^{commit}'
git cat-file -e 'f014fe58941e91ed9a9f40983e79ec1e04def452^{commit}'
python3 -B papers/paper-b/check_paper.py
(
  cd papers/paper-b &&
  tectonic --untrusted --keep-logs --keep-intermediates main.tex
)
python3 -B papers/paper-b/check_paper.py --sources --build
```

The first build can fetch TeX packages. For a fully cached build use `tectonic -C --untrusted --keep-logs --keep-intermediates main.tex` in the same directory. The local `main.pdf`, intermediate files and logs are ignored by Git. To review the rendered pages with Poppler, run the following from the root.

```sh
mkdir -p papers/paper-b/build
pdftoppm -scale-to 1200 -png papers/paper-b/main.pdf papers/paper-b/build/page
```

If the two commits are absent in a single-branch clone, run `git fetch origin razer/paper-b-controls razer/paper-b-qwen`. The checkers and generator use immutable object IDs. They never check out either source branch.

## Rebuild the figures

[The generator](generate_figures.py) reads Markdown tables with `git show`. It uses ReportLab 4.4.10, bundled Vera fonts and invariant PDF mode. Run on Python 3.11 with uv. The second command checks for byte changes relative to the index.

```sh
uv run --python 3.11 papers/paper-b/generate_figures.py
git diff --exit-code -- papers/paper-b/figures
python3 -B papers/paper-b/check_paper.py --sources
```

| Figure | Interpretation |
|---|---|
| [Prefill](figures/prefill.pdf) | B2 deterministic controls. Uncached batch-one prefill includes a final head projection. The 3.41-fold ratio uses the report's unrounded comparison. |
| [Context](figures/context.pdf) | B3 and B5.2 contiguous training. Lines show millinats relative to D. The first and last bands use paired effects, the middle bands subtract printed means. Absolute losses appear below. Both experiments use a common rate. |
| [Rates](figures/rates.pdf) | B5.1 and B5.4a text checkpoints scored on identical unprefixed inputs. B5.3 and B5.4b are separate program fits. Only the state rate changes within each joint program seed. |
| [Transfer](figures/transfer.pdf) | B4 and B5.4b zero-shot execution and graph transfer. The open marker is a post hoc CPU diagnostic. The original Joint 421 score remains 31/172. |

## Source ledger

An annotation such as `% evidence: R05:26-41 R06:13-26` binds the following TeX up to the next annotation to inclusive, one-based report line ranges. Each source is read directly at the indicated commit. The paper excludes the unrelated interface results from the controls report.

| Key | Source | Use |
|---|---|---|
| R03 | [Initial state and weight controls](https://github.com/macshonle/dory-loop-lab/blob/c29c46317d596816557f8a3175d34817e06d81cd/reports/RAZER-UPDATE-03.md) | Dory placement, scaling, wider controls and numerical checks |
| R04 | [Program training](https://github.com/macshonle/dory-loop-lab/blob/c29c46317d596816557f8a3175d34817e06d81cd/reports/RAZER-UPDATE-04.md) | Masked supervision, PTC, validation and retention |
| R05 | [Dory controls](https://github.com/macshonle/dory-loop-lab/blob/c29c46317d596816557f8a3175d34817e06d81cd/reports/RAZER-UPDATE-05.md) | B1–B3 and B4 graph confirmation |
| PACK | [Verified program pack](https://github.com/macshonle/dory-loop-lab/blob/c29c46317d596816557f8a3175d34817e06d81cd/reports/PTC-PACK.md) | Dory tokenizer digest and training examples by family, linked by R04 |
| R06 | [Qwen replication](https://github.com/macshonle/dory-loop-lab/blob/f014fe58941e91ed9a9f40983e79ec1e04def452/reports/RAZER-UPDATE-06.md) | B5.1–B5.3 and evaluation without the delimiter |
| R07 | [Separate rates](https://github.com/macshonle/dory-loop-lab/blob/f014fe58941e91ed9a9f40983e79ec1e04def452/reports/RAZER-UPDATE-07.md) | B5.4a/b, official scores from `4584afc` |
| S | [Targeted spacing replay](https://github.com/macshonle/dory-loop-lab/blob/f014fe58941e91ed9a9f40983e79ec1e04def452/reports/RAZER-UPDATE-07-SPACING.md) | Failure-selected diagnostic from `ce21258` |
| U | [Uniform spacing replay](https://github.com/macshonle/dory-loop-lab/blob/f014fe58941e91ed9a9f40983e79ec1e04def452/reports/RAZER-UPDATE-07-SPACING-UNIFORM.md) | Same rule across all saved endpoints, including successful outputs |

## What is checked

- The default check strips TeX comments, checks citation keys as a subset of the shared bibliography, resolves labels and verifies the vector figure set and source metadata.
- `--sources` checks numerical literals and signed interval pairs against the annotated excerpts, checks table rows against the reported conditions, and binds each revision and digest to its source. It recomputes exact two-sided tests in the paired table cells. For Dory PTC, R04 supplies gains and losses and the manuscript derives the probabilities. For graph transfer the probabilities are also checked against the published values.
- The state-rate factor divides D's selected rate by the rate minimizing the no-EOT S0 sweep. The 94.4% recovery fraction divides 51 recoveries by the 54 selected spacing failures. The abstract reports two loss reductions as positive magnitudes. Timing labels and probabilities permit rounding to displayed precision.
- `--build` checks the retained TeX and BibTeX logs, PDF structure, page count, extracted text, references and printed identifiers. Review the figures and the direction of each comparison visually as well. These checks verify the paper against the reports. They do not rerun training or replay private journals.

The shared bibliography already contains all cited keys. For future shared bibliography edits the read-only source checks are `python3 -B papers/paper-a/check_paper.py --sources` and `python3 -B papers/draft-01/check_paper.py --sources`.
