# Auditing Programmatic Tool Calls and Looped Depth in Two 4B Hybrid Models

[Manuscript](main.tex) · [Shared bibliography](../refs.bib) · [Vector figures](figures/)

Paper A compares frozen Dory 2.0 4B (K1 through K4 and two controlled exits) with single-pass Qwen3.5-4B. A1 measures supplied evidence and autonomous tool use, A2 measures dependency graph reasoning, and A4 compares decoding policies on reused tasks. A5 supplies the external checkpoint comparison throughout. These panels overlap.

## Build and verify

Start in the repository root. The three figure PDFs are tracked. Building the manuscript requires TeX and the shared bibliography. Verification uses Python 3.11 or later, Git and Poppler's `pdftotext`. No model, inference runtime, datasets or raw generations are needed.

The Mac baseline and the CUDA thinking report live on different branches. The two exact revisions below must be available for source checks and figure generation. If the second is missing, run `git fetch origin razer/paper-a-qwen-thinking`. The scripts read both Git objects directly without switching branches.

```sh
git cat-file -e '9b09ec1d26d7fba23d45faa8a3d8d3ecfc1dd952^{commit}'
git cat-file -e '81ca9688477a7fbab97fb66e8355d6c5729e1401^{commit}'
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
| [Depth and exit conditioning](figures/depth.pdf) | Verified one-shot attempts and graph programs. The dashed series shows written graph answers at native Dory depths. Tail denotes `K2-as-K4-tail`. |
| [Virtual budgets](figures/budgets.pdf) | Successes and capped generations at each cutoff of the same decode. The first two panels compare writing with programs. The last two show Mac greedy and CUDA sampled thinking. The Mac curves end at 8,192. Both CUDA presets continue to 32,768. |
| [Compute allocation](figures/compute.pdf) | Sampled programs at four and eight nominal recurrent visits per aligned token. Counts and measured wall seconds use separate linear scales. Multi-sample results require oracle selection. |

## Evidence and checks

The scripts use the pinned [report tree](https://github.com/macshonle/dory-loop-lab/tree/9b09ec1d26d7fba23d45faa8a3d8d3ecfc1dd952/reports) through `git show`. The Qwen follow-up uses a separate pin. The checker with no flags works from a source snapshot.

- [Lifted caps](../../reports/LIFTED-CAPS-V1.md) supplies the primary measurements, schedule definitions, paired comparisons, budget curves, timings and dual replay digests. The Mac columns in the A4 thinking table must match both reports.
- [Qwen thinking on A4](https://github.com/macshonle/dory-loop-lab/blob/81ca9688477a7fbab97fb66e8355d6c5729e1401/reports/QWEN-THINKING-A4.md) supplies the two sampled presets, the five virtual cutoffs and the paired tests against the 8,192-token Mac runs. Each preset has one response per task. The Mac used MLX in batches of ten and the RTX 4090 Laptop GPU used CUDA in batches of two. Comparisons across these runs cannot isolate the effect of sampling or support a timing ratio.
- [Dory loop layout](../../reports/PLAN.md#where-should-the-experts-go) identifies the three full-attention layers in the repeated block. Shared prefix prefill and early exit on the first verified lane are proposed optimizations. The reported pass@4 costs charge all four attempts.
- [Earlier one-shot results](../../reports/PTC-BASELINE.md), [supplied-record controls](../../reports/STORE-CONTROL.md), [catalog references](../../reports/STORE.md) and [fixture references](../../reports/PTC.md) document retrieval stages, baselines, split definitions and coverage.
- [Depth audit](../../reports/DEPTH-PTC-AUDIT.md) describes the earlier paired execution subsets and selection of the decoding tasks.
- [Matched checkpoint protocol](../../reports/EXTERNAL-QWEN35-4B.md) documents the prompt controls, external model and earlier limits.
- [Graph construction](../../reports/LOGIC-V2.md) gives the owner-set construction, independent controls and scoring rules.

Each `% evidence:` line names the report excerpts for the block up to the next annotation. Ranges are one-based and inclusive. For example, `LIFTED-CAPS-V1:27-31,303` selects lines 27 through 31 and line 303.

Some passages also carry a `% claim:` marker. The checker uses these markers to verify the order of numbers independently of the printed headings. Two comparisons in Section 3 follow from the margins in the [graph results](../../reports/LIFTED-CAPS-V1.md) and [execution audit](trial-audit.md).

- K2 missed four written joins, so at least seven of K4's eleven new program successes were questions K2 answered correctly in writing. This is a lower bound on the overlap.
- K4 and Tail each solved every reachability task. Subtracting those 40 successful executions from each model's normal returns gives 14 completed joins for K4 and 28 for Tail. Of those, K4 solved 11 and Tail solved none.

The default check validates TeX structure, references, cited keys, the exact prompt and vector files. `--sources` checks numerical literals, signed interval pairs if present, model revisions and SHA-256 identifiers. It checks the supplied, one-shot, graph and schedule tables by row and column, matches each A4 comparison to its ordered policy pair and recomputes the exact two-sided tests in `\paired` cells. For the thinking comparison it verifies the report commit, the SHA-256 of the committed Markdown, the inference seal and the two published replay digests. It reconciles stratum totals, cap counts, closures, outcomes and the signed comparisons at both cutoffs. The budget figure carries both source revisions and has a pinned PDF digest. The optional archive check verifies the original Mac journal and trial digests by job. Probabilities and elapsed seconds may be rounded to the displayed precision. Reviewers should still check the meaning of each comparison. The reports contain aggregate results. Checking the ledger does not rerun the independent CPU grading passes.

`--build` checks the final TeX and BibTeX logs and reads the PDF to verify its page count, text and identifiers. For a visual check, run the following from the root.

```sh
mkdir -p papers/paper-a/build
pdftoppm -png -scale-to 1200 papers/paper-a/main.pdf papers/paper-a/build/page
```

## Read-only CPU audit

[Aggregate diagnostics](trial-audit.md) supply the `TRIAL-AUDIT` evidence blocks. The checker can verify the manuscript in a public clone without any private trial files. If the archived run is available, run this additional check from the root of the Paper A worktree.

```sh
python3 -B papers/paper-a/check_paper.py --sources --build --archive ../dory-loop-lab/runs/lifted-caps-v1
```

This executes [audit_trials.py](audit_trials.py) in a separate CPU process and compares its aggregate output byte for byte to the tracked summary. It verifies both replay receipts, journal and trial hashes for every job and batch hashes for A1. It reads existing grades, counts literal returns and held-out passes, inspects graph calls in both orders and pairs the sampled allocations by task ID. No scores or generations are written to the archive. The new contrasts are exploratory. Raw programs and item-level results stay local.

## Model card guidance

The [pinned Qwen card](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/README.md) recommends sampling with presence penalties of 1.5 for general thinking and 0.0 for precise coding.
It suggests 32,768 output tokens for most queries and a longer limit for complex benchmarks.

`QWEN-CARD` refers to these two lines from the card's Best Practices section, summarized for offline checking. The CUDA follow-up evaluates both presets. Temperature and presence penalty change together.

## Representative prompt

[The prompt](prompt.txt) reproduces the first K4 development knowledge request, including the native Dory framing and distractors. Only the PDF wraps long lines. The prompt digest covers its literal synthetic IDs and examples. This command compares it with the public renderer at the report revision from the repository root.

```sh
python3 -B - <<'PYTHON'
from pathlib import Path
from looplab.ptc import lookups, protocol
task = lookups.generate(420, "train", "entity_id", False)
prompt = protocol.render(task.tools, task.prompt, protocol.EXAMPLES["knowledge"], task.distractors)
assert prompt.encode() == Path("papers/paper-a/prompt.txt").read_bytes()
PYTHON
```

## Shared bibliography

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
