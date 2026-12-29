# B5.4 diagnostic · One missing space in Joint 421

**Inserting one ASCII space recovered 51 of 54 failed trials.** Holding all 118 other scores fixed gives **82/172** in this post-hoc diagnostic. The official [Update 07](RAZER-UPDATE-07.md) score remains **31/172**. The model generated no new text.

The edit accounts for **51 of the 55 net passes** separating Joint 421 from Joint 422 (92.7%) and **51 of 61** separating it from D (83.6%). The remaining gaps are four and ten trials respectively. Against Joint 422, the diagnostic gains three and loses seven items. Against D it gains none and loses ten.

| Measure | Joint 421 official | Joint 421 diagnostic | Joint 422 official | D official |
| --- | ---: | ---: | ---: | ---: |
| Zero-shot PTC /172 | 31 | **82** | 86 | 92 |
| Development /48 | 27 | 27 | 31 | 30 |
| Evaluation /124 | 4 | **55** | 55 | 62 |
| Store /84 | 4 | **55** | 55 | 60 |
| PopQA-tail /20 | 0 | 19 | 19 | 20 |
| USGS /24 | 0 | 0 | 0 | 0 |
| Counterfactual worlds /40 | 4 | 36 | 36 | 40 |
| Both worlds correct /20 pairs | 2 | **18** | 18 | 20 |

Rows overlap. The evaluation slice includes the store. The 54 selected trials used **37 distinct generated programs**. Each of 17 edit-pair programs ran on two snapshots. The change recovered 19 of 20 PopQA programs and 16 of 17 paired programs in both worlds, or 35 of 37 programs. Joint 422 passed the same number of selected trials, with 48 passes in common and three unique to each.

## What the replay isolates

Only the 54 previously identified store failures were eligible. The edit changed the program text immediately before the object variable, once per source.

```diff
- prop.pid + "?value
+ prop.pid + " ?value
```

The [fixture parser](../looplab/ptc/lookups.py) requires whitespace here. All 54 original receipts reproduced exactly after excluding host latency. The first two tool events were unchanged in every replay. The final query differed by that single byte. The unmodified [store grader](../looplab/store/autonomous.py) verified grounded evidence on **54/54**. In three worlds the program read `[0].value.label` where the response provided `[0].label`, yielding a null answer. These were one PopQA item and both snapshots of one edit pair. No further corrections were made.

This is a targeted sensitivity check on failures selected from the original outputs. The gain is specific to this endpoint and these trials. It does not estimate the effect of changing the parser across models. Two development knowledge trials with a similar spacing pattern were outside the selected set and left untouched. No graph, A1 or other panel was rescored.

## Reproduction and integrity

- Source commit `4584afcbddbe529c39a2aa4f14f86ac523bae8a3`. B5.4b Joint 421 used S0 3e-6 and D 1e-4. The input journal was `runs/b07/eval-3e-6/s0-D-421`.
- Original trial file SHA-256 `be7af1817408e05770185af0404da07b272875f431ed612427cf234e3f237566`. Evaluation seal `4fbd5e80aeaf6846502c45147b81389af5864d3e7dbd966ee9d9dbaeb55bdcc3`.
- On the machine with the saved B5 journals and pinned Node runtime on PATH, run `python -B -m runs.b07.spacing_diagnostic` from the project root. The local helper and its outputs in `runs/b07/spacing-diagnostic/` are gitignored.
- The helper checks the seal and script fingerprints, selects failed store calls matching `wdt:P[0-9]+\?value`, and reruns the saved programs in fresh CPU sandboxes using the original read-only stores, world identities, seed and budgets. It runs the unchanged control once and the one-space variant twice. Corrected receipts matched on both passes after excluding latency. It recomputes the diagnostic aggregate in memory with only those 54 substitutions.
- All 528 files in the before/after integrity check matched byte for byte, including the original journals, paired results and Update 07.
