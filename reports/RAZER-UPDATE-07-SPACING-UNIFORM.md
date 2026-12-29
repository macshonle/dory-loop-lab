# B5.3 and B5.4 · Uniform whitespace replay on saved PTC outputs

**D remains first at 92/172 in both comparisons.** Only B5.4 Joint 421 changes, from 31 to 82. It moves from fourth to third, ahead of S0 at 1e-5 and four passes behind Joint 422. The two B5.4 Joint seeds tie on the evaluation slice at 55/124. The full B5.3 ranking is unchanged.

This is a post-hoc CPU diagnostic. The official [B5.3](RAZER-UPDATE-06.md) and [B5.4](RAZER-UPDATE-07.md) results stand. The [first spacing check](RAZER-UPDATE-07-SPACING.md) selected 54 failures. Here every saved zero-shot PTC response was eligible, including successes, Frozen and D.

## All nine endpoints

Frozen and D are the same saved controls in both comparisons, counted once. B5.3 used 1e-4 for each trained component. B5.4 rates below refer to S0, with D fixed at 1e-4 in Joint. Dev and evaluation partition the total. Store, lookup and workflow give a second partition. Arrows show official → diagnostic. Single numbers are unchanged.

| Series | Arm | Seed | Total /172 | Dev /48 | Eval /124 | Store /84 | Lookup /56 | Workflow /32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both | Frozen | — | 0 | 0 | 0 | 0 | 0 | 0 |
| Both | D | 421 | **92** | 30 | **62** | 60 | 14 | 18 |
| B5.3 | S0 | 421 | 78 | 24 | 54 | 54 | 8 | 16 |
| B5.3 | Joint | 421 | 82 | 29 | 53 | 53 | 13 | 16 |
| B5.3 | Joint | 422 | 68 | 22 | 46 | 46 | 8 | 14 |
| B5.4 | S0 1e-5 | 421 | 48 | 16 | 32 | 32 | 12 | 4 |
| B5.4 | S0 3e-6 | 421 | 18 | 14 | 4 | 3 | 14 | 1 |
| B5.4 | Joint 3e-6 | 421 | **31 → 82** | 27 | **4 → 55** | **4 → 55** | 11 | 16 |
| B5.4 | Joint 3e-6 | 422 | 86 | 31 | 55 | 55 | 15 | 16 |

The repair closes 51 of the 55 passes separating the B5.4 Joint seeds (92.7%) and 51 of the 61 separating Joint 421 from D (83.6%). Joint 421 and Joint 422 each pass three evaluation trials the other misses. The remaining four-pass gap comes from development. D passes every trial the repaired Joint 421 passes, plus three development and seven evaluation trials. The two Joint 421 checkpoints now tie at 82/172, with four unique passes each.

## What changed

We scanned 136 saved responses per endpoint, 1,224 in all, covering 1,548 trials across the original worlds. We inserted one ASCII space before `?value` only when it immediately followed a `wdt:` property ID, including an ID assembled from a JavaScript `.pid` field. We left the parser, grader, stop conditions and all other bytes alone.

```diff
- prop.pid + "?value
+ prop.pid + " ?value
```

- **Only B5.4 Joint 421 had matches.** The literal edit above matched 63 responses covering 81 trials. Allowing another variable name (`hub.pid`) picked up one additional development lookup. Both definitions give identical pass/fail decisions on every trial.
- Of 82 trials with edited source, 26 failed before the query ran. All 56 queries that reached the missing separator were accepted after repair. The two development lookups still failed grading.
- All 54 store receipts matched the earlier targeted replay. The 51 gains were 19 PopQA-tail answers and 32 counterfactual worlds. Fully correct counterfactual pairs rose from 2 to 18 out of 20. The other three store answers still used the wrong field. **No pass became a failure anywhere.**

Uniform replay removes the concern that selecting only failed trials hid losses or gains for competitors. The rule itself came from observing Joint 421. These results measure sensitivity to that specific separator on the saved outputs. They do not establish how often a future checkpoint will generate valid queries.

## Reproduction and checks

- Source `ce2125857e67d3d0f2c1dea1e1faad73d8838970`. The saved journals are under `runs/b06/eval`, `runs/b07/eval-1e-5` and `runs/b07/eval-3e-6`. Evaluation seal SHA-256 `4fbd5e80aeaf6846502c45147b81389af5864d3e7dbd966ee9d9dbaeb55bdcc3`.
- With the saved journals and Node v26.15.1 on PATH, the local commands were `python -B -u -m runs.b07.uniform_spacing` and `python -B -m runs.b07.uniform_counts`. The helpers and `runs/b07/uniform-spacing/` are gitignored. Replay helper SHA-256 `74ab7826143d7b4bba8c6b2acff87417d4e8b915adbc115d96c44c4d9e014267`.
- The replay verified journal identities and the common seal, then ran the original [PTC evaluator](../looplab/qwen_eval.py) on the saved programs with the original seeds, budgets and read-only stores. One untouched control reproduced every archived PTC receipt. Two independent CPU passes of the uniform edit agreed exactly after excluding host latency. For every affected query, earlier calls matched and the request differed only by the one space.
- No model inference, training or other panel evaluation ran. All 601 input files in the integrity inventory retained their original SHA-256 digests. Diagnostic summary SHA-256 `012afbf5c73f2ce4297bec594ab80a9779606b9a7769afa4fedf5e97879d66b0`.
