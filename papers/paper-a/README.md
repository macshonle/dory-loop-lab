# Auditing Programmatic Tool Calls and Looped Depth in Small Language Models

[Manuscript](main.tex) · [Shared bibliography](../refs.bib) · [Vector figures](figures/)

Paper A compares frozen Dory 2.0 4B (K1 through K4 and two controlled exits) with single-pass Qwen3.5-4B. A1 measures supplied evidence and autonomous tool use, A2 measures dependency graph reasoning, and A4 compares decoding policies on reused tasks. A5 supplies the external checkpoint comparison throughout. These panels overlap.

## Build and verify

Start in the repository root. The three figure PDFs are tracked. Building the manuscript requires TeX and the shared bibliography. Verification uses Python 3.11 or later, Git and Poppler's `pdftotext`. No model, inference runtime, datasets or raw generations are needed.

```sh
python3 -B papers/paper-a/check_paper.py
(
  cd papers/paper-a &&
  tectonic --untrusted --keep-logs --keep-intermediates main.tex
)
python3 -B papers/paper-a/check_paper.py --sources --build
```

Tectonic may fetch fonts and packages on the first build. With a populated cache, add `-C` after `tectonic` to build offline. Alternatively, run `latexmk -pdf main.tex` from `papers/paper-a/` and retain the logs. The local `main.pdf` and TeX state are ignored by Git.

## Reproduce the figures

The script pins ReportLab 4.4.10 and uses its bundled Vera fonts and invariant PDF mode. Run from the repository root. The last command should exit successfully with no differences.

```sh
uv run --python 3.11 papers/paper-a/generate_figures.py
git diff --exit-code -- papers/paper-a/figures
```

| Figure | What is plotted |
|---|---|
| [Depth and exit conditioning](figures/depth.pdf) | Verified one-shot attempts and graph programs. Lines connect only native Dory schedules. Tail denotes `K2-as-K4-tail`. |
| [Virtual budgets](figures/budgets.pdf) | Successes and capped generations at each cutoff of the same decode. The first two panels compare writing with programs. The third measures native thinking. |
| [Compute allocation](figures/compute.pdf) | Batch wall seconds on a log scale versus tasks solved. Multi-sample results require oracle selection. Only Dory appears because the Qwen workflow thinking batch ran under swap pressure. |

## Evidence and checks

Both scripts read the pinned [report tree](https://github.com/macshonle/dory-loop-lab/tree/9b09ec1d26d7fba23d45faa8a3d8d3ecfc1dd952/reports) through `git show`. Figure regeneration and `--sources` require that commit in the clone. The checker with no flags works from a source snapshot.

- [Lifted caps](../../reports/LIFTED-CAPS-V1.md) supplies the primary measurements, schedule definitions, paired comparisons, budget curves, timings and dual replay digests. All plotted scores come from its tables.
- [Depth audit](../../reports/DEPTH-PTC-AUDIT.md) describes the earlier paired execution subsets and selection of the decoding tasks.
- [Matched checkpoint protocol](../../reports/EXTERNAL-QWEN35-4B.md) documents the prompt controls, external model and earlier limits.
- [Graph construction](../../reports/LOGIC-V2.md) gives the owner-set construction, independent controls and scoring rules.

Each `% evidence:` line names the report excerpts for the block up to the next annotation. Ranges are one-based and inclusive. For example, `LIFTED-CAPS-V1:27-31,303` selects lines 27 through 31 and line 303.

The default check validates TeX structure, references, cited keys and vector files. `--sources` checks numerical literals, signed interval pairs if present, model revisions and SHA-256 identifiers. It checks the supplied, one-shot and graph score tables by row and column, recomputes the exact two-sided tests in `\paired` cells and checks every journal and trial digest by job. Probabilities and elapsed seconds may be rounded to the displayed precision. Reviewers should still check the meaning of each comparison. The reports contain aggregate results. Checking the ledger does not rerun the independent CPU grading passes.

`--build` checks the final TeX and BibTeX logs and reads the PDF to verify its page count, text and identifiers. For a visual check, run the following from the root.

```sh
mkdir -p papers/paper-a/build
pdftoppm -png -scale-to 1200 papers/paper-a/main.pdf papers/paper-a/build/page
```

After shared bibliography edits, run `python3 -B papers/draft-01/check_paper.py --sources`. To check the archived build without writing into its directory, use a temporary copy under Paper A. The source check also needs the older Git objects listed in the [archived instructions](../draft-01/README.md).

```sh
mkdir -p papers/paper-a/build
regression=$(mktemp -d papers/paper-a/build/archive.XXXXXX)
cp -R papers/draft-01 "$regression/"
cp papers/refs.bib "$regression/"
(
  cd "$regression/draft-01" &&
  tectonic --untrusted --keep-logs --keep-intermediates main.tex &&
  python3 -B check_paper.py --sources --build
)
```
