# Auditing Programmatic Tool Calls and Looped Depth in Two 4B Hybrid Models

[Manuscript](main.tex) · [Shared bibliography](../refs.bib) · [Vector figures](figures/)

Paper A asks what extra recurrent depth changes when a model must express a solution as a program. It compares frozen Dory 2.0 4B at native depths K1 through K4 and three conditioning controls with single-pass Qwen3.5-4B. A1 covers evidence and retrieval, A2 covers graph queries, and A4 compares decoding policies on reused tasks. A5 supplies the external checkpoint comparison. The panels overlap.

**The depth effect on joins depends on the demonstration.** Of the 11 archived K4 program gains, K2 already answered 10 correctly in writing. On 10 gains the K2 program failed by passing a list as the root. Nine gains satisfy both descriptions. A worked example of the owner call and unordered set matching brought both depths to 40/40 under both fact presentations and both tool result orders. The example tests both skills together. The result is specific to this template.

## Build and verify

Start in the repository root. The four vector PDFs are tracked. Build with pdfLaTeX and BibTeX using the shared bibliography. Verification uses Python 3.11 or later, Git and Poppler's `pdftotext`. It requires no inference runtime or raw evaluation files. The scripts read three exact Git objects directly. If necessary, fetch `mac/curve-v1`, `razer/paper-a-qwen-thinking` and `mac/aim1-audit` from `origin` without switching worktrees.

```sh
git cat-file -e '9b09ec1d26d7fba23d45faa8a3d8d3ecfc1dd952^{commit}'
git cat-file -e '81ca9688477a7fbab97fb66e8355d6c5729e1401^{commit}'
git cat-file -e 'ccfd0e03648803cbd543ceec582a6d0a3037e54b^{commit}'
python3 -B papers/paper-a/check_paper.py --sources
(
  set -e
  cd papers/paper-a
  if [ -x build/tex/TinyTeX/bin/universal-darwin/pdflatex ]; then
    export PATH="$PWD/build/tex/TinyTeX/bin/universal-darwin:$PATH"
    export TEXMFVAR="$PWD/build/texmf-var" TEXMFCONFIG="$PWD/build/texmf-config" TEXMFHOME="$PWD/build/texmf-home"
  fi
  pdflatex -halt-on-error -interaction=nonstopmode main.tex
  bibtex main
  pdflatex -halt-on-error -interaction=nonstopmode main.tex
  pdflatex -halt-on-error -interaction=nonstopmode main.tex
  pdflatex -halt-on-error -interaction=nonstopmode main.tex
)
python3 -B papers/paper-a/check_paper.py --sources --build
```

The review build used TeX Live 2026 with pdfTeX 1.40.29 and BibTeX 0.99e. The local `main.pdf`, TeX state and `build/` directory are ignored by Git. Keep the last logs for verification.

## Reproduce the figures

The script pins ReportLab 4.4.10 and uses its bundled Vera fonts and invariant PDF mode. Run from the repository root. The last command should exit successfully with no differences.

```sh
uv run --python 3.11 papers/paper-a/generate_figures.py
git diff --exit-code -- papers/paper-a/figures
```

| Figure | What is plotted |
|---|---|
| [Owner calls and strict passes](figures/joins.pdf) | Fresh first attempts, with and without the clarification and worked example. Each fact order is shown separately. Both result orders must pass. |
| [Depth and exit conditioning](figures/depth.pdf) | Verified one-shot attempts and graph programs. The dashed series shows written graph answers at native Dory depths. Tail denotes `K2-as-K4-tail`. |
| [Virtual budgets](figures/budgets.pdf) | Successes and capped generations at each cutoff of the same decode. The first two panels compare writing with programs. The last two show Mac and CUDA thinking. The Mac sampled K4 point is measured only at 8,192, with no interpolated curve. The Mac curves end at 8,192. Both CUDA presets continue to 32,768. |
| [Compute allocation](figures/compute.pdf) | Sampled programs at four and eight nominal recurrent visits per aligned token. Counts and measured wall seconds use separate linear scales. Multi-sample results require oracle selection. |

## Evidence and checks

The scripts use the pinned [report tree](https://github.com/macshonle/dory-loop-lab/tree/9b09ec1d26d7fba23d45faa8a3d8d3ecfc1dd952/reports) through `git show`. The Qwen and tool-use follow-ups have separate pins. The checker with no flags works from a source snapshot.

- [Lifted caps](../../reports/LIFTED-CAPS-V1.md) supplies the primary measurements, schedule definitions, paired comparisons, budget curves, timings and dual replay digests. The Mac columns in the A4 thinking table must match both reports.
- [Qwen thinking on A4](https://github.com/macshonle/dory-loop-lab/blob/81ca9688477a7fbab97fb66e8355d6c5729e1401/reports/QWEN-THINKING-A4.md) supplies the two sampled presets, the five virtual cutoffs and the paired tests against the 8,192-token Mac runs. Each preset has one response per task. The Mac used MLX in batches of ten and the RTX 4090 Laptop GPU used CUDA in batches of two. Comparisons across these runs cannot isolate the effect of sampling or support a timing ratio.
- [Aim 1 audit](https://github.com/macshonle/dory-loop-lab/blob/ccfd0e03648803cbd543ceec582a6d0a3037e54b/reports/AIM1-AUDIT-01.md) on `mac/aim1-audit` supplies the six-schedule archived classification, strict owner checks, Qwen schema replays, factorial, four-visit B2 control and sampled Dory thinking. The checker verifies the Markdown SHA-256 `66f06e84126ecf09454ff3cc657fa41d4208c9b52fbe2af016c2c15ae6ef82a0`. The subsequent [join export](#verified-join-export) selects the exact pairings among the six published alternatives.
- [Dory loop layout](../../reports/PLAN.md#where-should-the-experts-go) identifies the three full-attention layers in the repeated block. Shared prefix prefill and early exit on the first verified lane are proposed optimizations. The reported pass@4 costs charge all four attempts.
- [Earlier one-shot results](../../reports/PTC-BASELINE.md), [supplied-record controls](../../reports/STORE-CONTROL.md), [catalog references](../../reports/STORE.md) and [fixture references](../../reports/PTC.md) document retrieval stages, baselines, split definitions and coverage.
- [Depth audit](../../reports/DEPTH-PTC-AUDIT.md) describes the earlier paired execution subsets and selection of the decoding tasks.
- [Matched checkpoint protocol](../../reports/EXTERNAL-QWEN35-4B.md) documents the prompt controls, external model and earlier limits.
- [Graph construction](../../reports/LOGIC-V2.md) gives the owner-set construction, independent controls and scoring rules.

Each `% evidence:` line names the report excerpts for the block up to the next annotation. Ranges are one-based and inclusive. For example, `LIFTED-CAPS-V1:27-31,303` selects lines 27 through 31 and line 303.

The `% claim:` markers bind the order of measurements to specific comparisons. The checker validates TeX structure, references, cited keys, the original prompt, vector provenance and file digests. With `--sources` it checks the annotated literals, model identifiers, signed tests and table coordinates. It recomputes two-sided exact McNemar and grouped sign probabilities from discordant pairs. Item tests are exploratory. The small number of templates and depths limits the resolution of grouped tests.

- The archive varied tool result order. Fresh A2 runs also reversed displayed fact order, with batch size five in place of ten. The clarification, example and one-retry option form the factorial. Repeated presentations and replays do not add independent graphs. The checker sums retries across the two presentations only, excluding their intersection. The 190 attempts include 127 fresh retries and 63 from archived answers. Runtime exceptions accompanied some retries, so the error text was not identical throughout.
- A2 schema sensitivity keeps the official grade separate. The alternative replays drop unsupported arguments and change no query semantics. The checker also verifies the two sets of ten among the eleven gains and their intersection directly from the trace audit.
- B2 retains K4 progress and uses half budget, including at exit. All 320 generations repeated a single ID to the cap. The checker reconciles the four response groups and the two independent parity measurements. A generation failure limits conclusions about useful reasoning.
- A4 sampled K4 used singletons. The matched budget for recommended sampling is 8,192 tokens. The 32,768-token result gives only Qwen extra time. Oracle pass@4 charges all four attempts and requires an external selector.

## Verified join export

- Canonical SHA-256 `7e5c43eb001e5d83c7ed67a9d1c53d98e79a0d5b117dd7e419ce2bc7aa976369`
- 8192 tokens, 1 Qwen-only success
- 32768 tokens, 1 Qwen-only success

The ordered Razer join flags arrived after `ccfd0e0`. The two aggregate counts above select [rows 677 and 680 of the audit](https://github.com/macshonle/dory-loop-lab/blob/ccfd0e03648803cbd543ceec582a6d0a3037e54b/reports/AIM1-AUDIT-01.md#L674-L681). All Qwen successes were joins. Of the two joins missed by sampled K4, Qwen solved one at each cutoff. The shared successes were three and five. The item comparisons favor sampled K4 by 11/1 (exact p = 0.00634765625) and 9/1 (exact p = 0.021484375). The grouped tests remain 6/0 by cluster (p = 0.03125) and 2/0 by template (p = 0.5).

The digest covers the JSON object of ordered Boolean arrays serialized with sorted keys, compact separators and no trailing newline. No flag values, predictions or raw receipts are tracked. The public pairing check uses the aggregate counts above, the pinned reports and exact arithmetic. Given authorized local copies, the optional flags check verifies the ordered digest, counts and nesting. Adding the sampled trials verifies the joint outcomes directly against the sealed replay in selector order. Set `FLAGS` to the local `qwen-flags.json` and optionally `SAMPLED_TRIALS` to the corresponding `trials.jsonl` from the sampled K4 run. Omit `--sampled-trials` and its argument when only the exported flags are available.

```sh
python3 -B papers/paper-a/check_paper.py --sources --build \
  --qwen-flags "$FLAGS" --sampled-trials "$SAMPLED_TRIALS"
```

`--build` checks the final TeX and BibTeX logs and reads the PDF to verify its page count, text and identifiers. For a visual check, run the following from the root.

```sh
mkdir -p papers/paper-a/build
pdftoppm -png -scale-to 1200 papers/paper-a/main.pdf papers/paper-a/build/page
```

## Read-only CPU audit

[Aggregate diagnostics](trial-audit.md) supply the `TRIAL-AUDIT` evidence blocks. The checker can verify the manuscript in a public clone without any private trial files. If the archived run is available, run this additional check from the root of the Paper A worktree.

```sh
python3 -B papers/paper-a/check_paper.py --sources --build --archive "$LIFTED_ARCHIVE"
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
