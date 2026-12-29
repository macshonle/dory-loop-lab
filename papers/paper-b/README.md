# Joint State and Weight Adaptation in Looped Dory 2.0 4B and Single-Pass Qwen3.5-4B

[Manuscript](main.tex) · [Bibliography](../refs.bib) · [Figures](figures/) · [Source checker](check_paper.py)

Paper B compares learned initial recurrent states (S0), low-rank weight updates (D) and joint training. Dory uses a loop with per-visit feed-forward and attention updates. Qwen uses feed-forward updates only. The paper compares effects within each checkpoint. Data preparation, adaptation sites, generation limits and parameter counts differ between them.

At a state rate of `1e-5` with D at `1e-4`, Qwen Joint overtook both standalone fits on graphs at both seeds. Only seed 422 passed the full retention gate at that setting. D still led Qwen on programmatic tool calling (PTC). Only Dory showed a clear Joint advantage over both components at text positions 257–512. Dory also had smaller, more consistent increases in text loss at the common program rate. The program experiments tested a single shared rate on Dory.

## Build and verify

Run the commands below at the repository root. The manuscript needs Tectonic and the shared bibliography. Verification uses Git, Python 3.11 or newer and Poppler's `pdftotext`. The four vector PDFs are tracked. No model files, inference engine or private run journals are needed.

```sh
git fetch origin razer/paper-b-controls razer/paper-b-qwen razer/paper-b-review
git cat-file -e 'c29c46317d596816557f8a3175d34817e06d81cd^{commit}'
git cat-file -e 'f014fe58941e91ed9a9f40983e79ec1e04def452^{commit}'
git cat-file -e '797ca91e305fc09c23bcfa1c9ae158701777a738^{commit}'
git cat-file -e '172c06826ee7c41f6e608ba8d1e2dfd44bf80ee3^{commit}'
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

Skip the fetch if all four commits are present. The checker and generator use `git show` with immutable object IDs. They leave the review branches separate from the manuscript.

## Rebuild the figures

[The generator](generate_figures.py) reads Markdown tables with `git show`. It uses ReportLab 4.4.10, bundled Vera fonts and invariant PDF mode. Run on Python 3.11 with uv. The second command regenerates all four PDFs in a temporary directory and requires byte equality. It uses the cached uv environment. The final command also checks the files against Git.

```sh
uv run --python 3.11 papers/paper-b/generate_figures.py
python3 -B papers/paper-b/check_paper.py --sources --build --figures
git diff --exit-code -- papers/paper-b/figures
```

| Figure | Interpretation |
|---|---|
| [Prefill](figures/prefill.pdf) | B2 deterministic controls. Uncached batch-one prefill includes a final head projection. The 3.41-fold ratio uses the report's unrounded comparison. |
| [Context](figures/context.pdf) | B3 contiguous and matched-reset training. Dory uses BOS and a common rate. Qwen uses bare text and separate rates. Lines show millinats relative to D within each condition. The right axis magnifies differences tenfold. Only Dory's middle bands use differences of rounded means. Tables give absolute losses. |
| [Rates](figures/rates.pdf) | The left panel scores text checkpoints on identical bare inputs. The right panel compares program fits across three state rates. Shading marks fits that pass A1 and both text drift thresholds. The weight rate stays fixed within each joint program seed. |
| [Transfer](figures/transfer.pdf) | Official PTC and graph scores include both Dory D seeds and both Qwen Joint seeds at each state rate. The open marker shows the post hoc spacing replay for Qwen Joint 421 at `3e-6`. Its official score remains 31/172. Neither new `1e-5` fit needed a spacing edit. |

## Source ledger

An annotation such as `% evidence: R05:26-41 R06:13-26` binds the following TeX up to the next annotation to inclusive, one-based report line ranges. Each experimental source is read directly at the indicated commit. The paper excludes the unrelated interface results from the controls report.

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
| R08 | [Review experiments and paired audit](https://github.com/macshonle/dory-loop-lab/blob/172c06826ee7c41f6e608ba8d1e2dfd44bf80ee3/reports/RAZER-UPDATE-08.md) | Dory rate bracket, second D seed, pointers and paired comparisons, Qwen bare B3 and higher state rate |

R08 records the evaluation changes in [`797ca91`](https://github.com/macshonle/dory-loop-lab/commit/797ca91e305fc09c23bcfa1c9ae158701777a738). The checker verifies the report digest and both parent links back to `f014fe5`.

## External evidence

- [Young, HumanEval and LoRA placement](https://arxiv.org/pdf/2604.01168) reports a 10.8 percentage point advantage for S0 over attention LoRA on Qwen3.5-4B.
- [Borobia et al., sequential and parallel hybrids](https://arxiv.org/pdf/2604.22127) study recurrent weight updates on sequential Qwen3.5-0.8B and a parallel hybrid. Their transfer results motivate a topology control.
- [W3C SPARQL 1.1 grammar](https://www.w3.org/TR/sparql11-query/#grammar) uses the longest matching token. A variable beginning with a question mark takes precedence over the shorter optional-path token.

The three lines above are manual source notes for offline checking under LIT. The [Dory model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) describes the residual connection between visits. All experimental values come from the Git reports or the calculations below.

## What is checked

- The default check strips TeX comments, checks citation keys against the shared bibliography, resolves labels and verifies the vector figure set and source metadata.
- `--sources` checks measurements, signed intervals, revisions and digests against the annotated excerpts. It checks the order of the headline scores and reconciles table rows with their source conditions.
- R08 supplies the discordant items directly. The checker recomputes two-sided exact sign tests on non-tied groups and exact McNemar tests on items. It checks the direction of each comparison and reconciles wins minus losses with available score differences. The main text reports grouped results. Appendices C and D report item tests. J and L identify Qwen Joint fits at state rates of `1e-5` and `3e-6`, respectively.
- The PTC totals include development, catalog and held-out trials. Subtracting catalog and held-out passes leaves 27 and 25 development passes for the new Qwen Joint fits. D's 92 passes include 60 catalog, 30 development and two held-out workflows. The uniform spacing diagnostic stays separate from official totals.
- On Dory, the lower side of the B1 rate bracket comes from the shorter screen. The upper comparison uses 64,000 labels. The original mixed pointer panel and the augmented four-hop panel share 50 questions. Their paired tests are separate.
- Other calculations include rate penalties, validation gaps and the fraction of spacing failures recovered. The deployment estimate assumes two bytes per BF16 value for 2,162,688 learned Dory state values, or 4,325,376 bytes. The training parameters use FP32.
- `--build` checks the retained TeX and BibTeX logs, PDF structure, page count, extracted text, references, placeholders and printed identifiers. `--figures` checks reproducibility against the pinned tables. These checks require no training or replay of private journals.
