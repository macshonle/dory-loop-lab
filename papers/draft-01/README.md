# Orthogonal State-and-Weight Adaptation and Symbolic Offloading for Looped Hybrid Language Models

[Manuscript](main.tex) · [Shared bibliography](../refs.bib) · [Vector figures](figures/)

> **Status:** Archived Sprint 04 combined draft (superseded by the three-paper split in [`reports/THREE-PAPER-ROADMAP.md`](../../reports/THREE-PAPER-ROADMAP.md)).

This first draft covers the experiments through Sprint 04. The author line and four visible `\todo` entries remain open. Three await the Razer joint-adapter study on `curve-v1`, `mix-v1` and pointer retention. The fourth awaits Phase 2 tool-use training. The earlier routing experiment used constant learning rates. It motivates a cosine schedule test.

## Build the paper

Run the following from the repository root. The three figure PDFs are included, so a TeX build needs no model files, datasets or Python packages.

```sh
cd papers/draft-01
latexmk -pdf main.tex
```

With pdfLaTeX and BibTeX alone, run `pdflatex main.tex`, then `bibtex main`, then `pdflatex main.tex` twice. The draft was built with the following alternative from inside `papers/draft-01/`.

```sh
tectonic --untrusted --keep-logs --keep-intermediates main.tex
```

Tectonic may fetch TeX resources on the first build. Add `-C` for a cached build. The local manuscript PDF and intermediate files are ignored by Git.

## Reproduce the figures and check the evidence

Run these commands from the repository root with Python 3.11 or newer. The first check also works in a source snapshot without Git or TeX.

```sh
python3 -B papers/draft-01/check_paper.py
uv run --python 3.11 papers/draft-01/generate_figures.py
git diff --exit-code -- papers/draft-01/figures
python3 -B papers/draft-01/check_paper.py --sources --build
```

The generator pins ReportLab and reads Markdown tables with `git show` at [Sprint 04](https://github.com/macshonle/dory-loop-lab/tree/e7f4f57d10b129287c4bbef90a03fbc09067296b/reports). The evidence check additionally reads [Razer Update 02](https://github.com/macshonle/dory-loop-lab/blob/581c60272a6fd2ab0c0b2bd32910166bbd751b0d/reports/RAZER-UPDATE-02.md) from its own history. In a single-branch clone, fetch that history with `git fetch origin razer/progress-01`. Both pins require the corresponding Git objects.

| Figure | Committed tables | Reading |
| --- | --- | --- |
| [Initialization](figures/decay.pdf) | [S0-DECAY](../reports/S0-DECAY.md) | Positive values show savings over D-bos. The plotted sign reverses the reported contrast and swaps the two interval endpoints. |
| [Tool use](figures/failures.pdf) | [PTC-BASELINE](../reports/PTC-BASELINE.md) | Each attempt has one primary outcome, including responses that never reached execution. |
| [Dependency depth](figures/logic.pdf) | [LOGIC-PTC](../reports/LOGIC-PTC.md) and [LOGIC-INVARIANT](../reports/LOGIC-INVARIANT.md) | The paired audit reports owner joins by depth. The graph uses that same subset for all three series. |

The checker verifies document structure, citations, references and figure files. The `--sources` option checks numeric literals, signed interval pairs and SHA-256 strings against the report groups named in `% evidence:` comments. Reviewers should still check row identity, denominators and interpretation. The `--build` option inspects the PDF and retained TeX and BibTeX logs.
