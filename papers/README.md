# Dory Loop Lab papers

Paper A and Paper B share one worktree on `mac/papers` and one annotated bibliography in [refs.bib](refs.bib). Each manuscript has its own figures, source checks and build files. The [research roadmap](../reports/THREE-PAPER-ROADMAP.md) describes how the three papers fit together.

## Layout

| Directory | Manuscript | Status |
|---|---|---|
| [`paper-a/`](paper-a/) | [Auditing Programmatic Tool Calls and Looped Depth in Two 4B Hybrid Models](paper-a/main.tex) | Draft |
| [`paper-b/`](paper-b/) | [Joint State and Weight Adaptation in Looped Dory 2.0 4B and Single-Pass Qwen3.5-4B](paper-b/main.tex) | Draft |
| `paper-c/` | Abductive Hypermedia Interfaces, Server-Managed State, and Root-Set Context Compaction (`A3`, `/whyBlocked`, `keep_refs`, capability mesh) | Planned |
| [`draft-01/`](draft-01/) | Archived Sprint 04 combined preprint (previously `paper/`) | Superseded archive |

## Build and verify both drafts

Run from the repository root. The [Paper A](paper-a/README.md) and [Paper B](paper-b/README.md) guides list the Git objects needed for source verification and give the Tectonic commands. For a pdfLaTeX and BibTeX build, use TeX Live with Python 3.11 or newer and Poppler's `pdftotext`.

```sh
(
  set -e
  for paper in paper-a paper-b; do
    (
      cd "papers/$paper"
      pdflatex -interaction=nonstopmode -halt-on-error main.tex
      bibtex main
      for pass in 1 2 3; do
        pdflatex -interaction=nonstopmode -halt-on-error main.tex
      done
    )
    python3 -B "papers/$paper/check_paper.py" --sources --build
  done
)
```

Each checker reads the final PDF, TeX log and BibTeX log in its manuscript directory. Keep those files local.

## Shared bibliography

- Every manuscript inside `papers/<slug>/main.tex` loads the shared database via `\bibliography{../refs}`.
- Keep cited keys stable. Add new entries to the appropriate section of `papers/refs.bib` with a `% [Paper X]` relevance note.
- After editing the bibliography, rebuild and check both drafts. Each paper may cite a different subset of the shared keys.
