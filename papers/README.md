# Papers (`dory-loop-lab`)

This directory holds the manuscripts for the three-paper split defined in [`reports/THREE-PAPER-ROADMAP.md`](../reports/THREE-PAPER-ROADMAP.md), all sharing a single annotated bibliography in [`refs.bib`](refs.bib).

## Layout

| Path | Scope | Status |
|---|---|---|
| [`refs.bib`](refs.bib) | Shared, comment-annotated BibTeX database (`\bibliography{../refs}`) | Active |
| [`paper-a/`](paper-a/) | **Paper A:** *Auditing Programmatic Tool Calls and Looped Depth in Small Language Models* (frozen `A1`, `A2`, `A4`, `A5`, `K1–K4`, `K4@2`, `K2-as-K4-tail`, lifted caps; zero HATEOAS, zero `S0`/PEFT) | Ready to draft |
| `paper-b/` | **Paper B:** *Complementary State-and-Weight Adaptation (`S0 + D`) in Looped Hybrid Models* (`B1–B4` Dory + `B5`/`B5.4` Qwen3.5-4B; zero HATEOAS) | Pending `RAZER-UPDATE-07.md` |
| `paper-c/` | **Paper C:** *Abductive Hypermedia Interfaces, Server-Managed State, and Root-Set Context Compaction* (`A3`, `/whyBlocked`, `keep_refs`, capability mesh) | Planned |
| [`draft-01/`](draft-01/) | Archived Sprint 04 combined preprint (previously `paper/`) | Superseded archive |

## Shared Bibliography Conventions

- Every manuscript inside `papers/<slug>/main.tex` loads the shared database via `\bibliography{../refs}`.
- Keep existing BibTeX keys immutable once cited; add new entries into the appropriate commented section of `papers/refs.bib` with a `% [Paper X]` relevance note.
- Each paper's `check_paper.py` validates that every cited key exists in `../refs.bib` (subset check `cited <= keys`) and ignores `%` comment lines.
