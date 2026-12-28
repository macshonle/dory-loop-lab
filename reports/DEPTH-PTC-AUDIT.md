# A4 · Where extra depth helps and how decoding changes the result

The [archived one-shot gain](PTC-BASELINE.md) survives restricting the analysis to scripts that parse at both depths. The largest change is in successful execution. Separately, a new decoding comparison on 40 selected prompts shows substantial variation across samples. The two studies have different panels and denominators.
## Independent K2 and K4 on the archived panel

**All 24 one-shot corrections occurred where both programs parsed and neither hit the generation cap.** On those 163 paired attempts, passes rose from 12 to 36 (24 wins, zero losses, two-sided exact p = 1.19209e-7). The same discordances appear on all 172 attempts. Gains came from 14 store attempts, six knowledge fixtures and four workflow attempts. In zero-shot, accepted scripts rose from 21/172 to 98/172 but neither budget passed a task.

**Execution is a major part of the difference.** On 20 of the 24 corrections the K2 program failed after parsing. Among 22 attempts where both interpreters completed normally, K2 passed 12 and K4 passed 16 (4/0, p = .125). All four gains came from store requests where K2 completed with a schema or grounding failure. No workflow entered this stricter subset. Completion depends on the model response, so this small selected comparison cannot isolate a causal effect on reasoning or rule out a difference.

We replayed the [baseline](PTC-BASELINE.md) without new inference. The original generation used independent K settings with greedy decoding, thinking off and caps of 256 tokens for store, 384 for knowledge and 512 for workflows. **Valid** means the response ended before the cap, yielded a program under the original extractor and passed the VM's Acorn parser. An exception during execution still counts as syntactically valid. **Completed** means the VM returned successfully. **Pass** adds the original answer, evidence, state and safety requirements. These programs have no uniform guessing distribution. A no-call constant answer has 0% verified chance because every task requires observed actions.

Each condition has 136 distinct prompts and 172 attempts. An edited record reuses its base script. A pair of timeout outcomes shares a workflow script. The task-level sign test groups each store subject, each knowledge template and seed, or each workflow template and timeout pair, pooling API renamings. The stricter template test pools all store questions into one group alongside seven knowledge and four workflow templates. It gives six one-shot gains and zero losses across 12 groups (p = .03125). A sensitivity check splits the store by property. The limited number of templates constrains generalization.

### Completion stages by depth

All percentages use N exposures. Valid includes both VM failures after parsing and programs that completed. Distinct rows collapse identical public prompts and only report generation stages.

| Shots | Family | K | N | Cap | Extraction failure | Parse error | Valid | VM failure | Completed |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Store | 2 | 84 | 0 (0.0%) | 0 (0.0%) | 1 (1.2%) | 83 (98.8%) | 66 (78.6%) | 17 (20.2%) |
| 1 | Store | 4 | 84 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 84 (100.0%) | 70 (83.3%) | 14 (16.7%) |
| 1 | Knowledge | 2 | 56 | 0 (0.0%) | 0 (0.0%) | 1 (1.8%) | 55 (98.2%) | 34 (60.7%) | 21 (37.5%) |
| 1 | Knowledge | 4 | 56 | 0 (0.0%) | 0 (0.0%) | 1 (1.8%) | 55 (98.2%) | 26 (46.4%) | 29 (51.8%) |
| 1 | Workflow | 2 | 32 | 2 (6.2%) | 0 (0.0%) | 2 (6.2%) | 28 (87.5%) | 28 (87.5%) | 0 (0.0%) |
| 1 | Workflow | 4 | 32 | 4 (12.5%) | 0 (0.0%) | 0 (0.0%) | 28 (87.5%) | 8 (25.0%) | 20 (62.5%) |
| 1 | All | 2 | 172 | 2 (1.2%) | 0 (0.0%) | 4 (2.3%) | 166 (96.5%) | 128 (74.4%) | 38 (22.1%) |
| 1 | All | 4 | 172 | 4 (2.3%) | 0 (0.0%) | 1 (0.6%) | 167 (97.1%) | 104 (60.5%) | 63 (36.6%) |
| 1 | Distinct | 2 | 136 | 1 (0.7%) | 0 (0.0%) | 3 (2.2%) | 132 (97.1%) | — | — |
| 1 | Distinct | 4 | 136 | 2 (1.5%) | 0 (0.0%) | 1 (0.7%) | 133 (97.8%) | — | — |
| 0 | Store | 2 | 84 | 0 (0.0%) | 0 (0.0%) | 83 (98.8%) | 1 (1.2%) | 0 (0.0%) | 1 (1.2%) |
| 0 | Store | 4 | 84 | 0 (0.0%) | 0 (0.0%) | 46 (54.8%) | 38 (45.2%) | 1 (1.2%) | 37 (44.0%) |
| 0 | Knowledge | 2 | 56 | 0 (0.0%) | 0 (0.0%) | 54 (96.4%) | 2 (3.6%) | 2 (3.6%) | 0 (0.0%) |
| 0 | Knowledge | 4 | 56 | 0 (0.0%) | 0 (0.0%) | 22 (39.3%) | 34 (60.7%) | 18 (32.1%) | 16 (28.6%) |
| 0 | Workflow | 2 | 32 | 14 (43.8%) | 0 (0.0%) | 0 (0.0%) | 18 (56.2%) | 6 (18.8%) | 12 (37.5%) |
| 0 | Workflow | 4 | 32 | 6 (18.8%) | 0 (0.0%) | 0 (0.0%) | 26 (81.2%) | 20 (62.5%) | 6 (18.8%) |
| 0 | All | 2 | 172 | 14 (8.1%) | 0 (0.0%) | 137 (79.7%) | 21 (12.2%) | 8 (4.7%) | 13 (7.6%) |
| 0 | All | 4 | 172 | 6 (3.5%) | 0 (0.0%) | 68 (39.5%) | 98 (57.0%) | 39 (22.7%) | 59 (34.3%) |
| 0 | Distinct | 2 | 136 | 7 (5.1%) | 0 (0.0%) | 117 (86.0%) | 12 (8.8%) | — | — |
| 0 | Distinct | 4 | 136 | 3 (2.2%) | 0 (0.0%) | 62 (45.6%) | 71 (52.2%) | — | — |

### Passes on the same paired attempts

W/L gives K4-only and K2-only successes, followed by the two-sided exact McNemar p-value. Ties drop out. A dash means no eligible pairs.

| Shots | Family | Cohort | N | K2 | K4 | W/L, p |
|---:|---|---|---:|---:|---:|---:|
| 1 | Store | All | 84 | 0 (0.0%) | 14 (16.7%) | 14/0, 0.00012207 |
| 1 | Store | Both valid | 83 | 0 (0.0%) | 14 (16.9%) | 14/0, 0.00012207 |
| 1 | Store | Both complete | 4 | 0 (0.0%) | 4 (100.0%) | 4/0, 0.125 |
| 1 | Knowledge | All | 56 | 12 (21.4%) | 18 (32.1%) | 6/0, 0.03125 |
| 1 | Knowledge | Both valid | 54 | 12 (22.2%) | 18 (33.3%) | 6/0, 0.03125 |
| 1 | Knowledge | Both complete | 18 | 12 (66.7%) | 12 (66.7%) | 0/0, 1 |
| 1 | Workflow | All | 32 | 0 (0.0%) | 4 (12.5%) | 4/0, 0.125 |
| 1 | Workflow | Both valid | 26 | 0 (0.0%) | 4 (15.4%) | 4/0, 0.125 |
| 1 | Workflow | Both complete | 0 | — | — | — |
| 1 | All | All | 172 | 12 (7.0%) | 36 (20.9%) | 24/0, 1.19209e-07 |
| 1 | All | Both valid | 163 | 12 (7.4%) | 36 (22.1%) | 24/0, 1.19209e-07 |
| 1 | All | Both complete | 22 | 12 (54.5%) | 16 (72.7%) | 4/0, 0.125 |
| 0 | Store | All | 84 | 0 (0.0%) | 0 (0.0%) | 0/0, 1 |
| 0 | Store | Both valid | 1 | 0 (0.0%) | 0 (0.0%) | 0/0, 1 |
| 0 | Store | Both complete | 1 | 0 (0.0%) | 0 (0.0%) | 0/0, 1 |
| 0 | Knowledge | All | 56 | 0 (0.0%) | 0 (0.0%) | 0/0, 1 |
| 0 | Knowledge | Both valid | 2 | 0 (0.0%) | 0 (0.0%) | 0/0, 1 |
| 0 | Knowledge | Both complete | 0 | — | — | — |
| 0 | Workflow | All | 32 | 0 (0.0%) | 0 (0.0%) | 0/0, 1 |
| 0 | Workflow | Both valid | 14 | 0 (0.0%) | 0 (0.0%) | 0/0, 1 |
| 0 | Workflow | Both complete | 0 | — | — | — |
| 0 | All | All | 172 | 0 (0.0%) | 0 (0.0%) | 0/0, 1 |
| 0 | All | Both valid | 17 | 0 (0.0%) | 0 (0.0%) | 0/0, 1 |
| 0 | All | Both complete | 1 | 0 (0.0%) | 0 (0.0%) | 0/0, 1 |

### What failed at K2 on one-shot K4 wins?

The first four outcome columns partition the wins using the K2 VM status. The last column counts completed K2 scripts classified as schema or grounding failures.

| Family | Wins | ExecutionFailure | ToolError | Other failure | Completed | Completed with schema or grounding failure |
|---|---:|---:|---:|---:|---:|---:|
| Store | 14 | 9 | 1 | 0 | 4 | 4 |
| Knowledge | 6 | 5 | 1 | 0 | 0 | 0 |
| Workflow | 4 | 4 | 0 | 0 | 0 | 0 |
| All | 24 | 18 | 2 | 0 | 4 | 4 |

### Dependence and stage checks

The first three columns after family test the indicated event directly. For caps, a K4-only event is worse. The last columns test passes by signing the net gain in each cluster. Tests are unadjusted.

| Shots | Family | Capped W/L, p | Valid W/L, p | Completed W/L, p | Task groups | Template groups | Templates with store by relation |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Store | 0/0, 1 | 1/0, 1 | 10/13, 0.677639 | N=64, 12/0, 0.000488281 | N=1, 1/0, 1 | N=10, 6/0, 0.03125 |
| 1 | Knowledge | 0/0, 1 | 1/1, 1 | 11/3, 0.057373 | N=28, 6/0, 0.03125 | N=7, 4/0, 0.125 | N=7, 4/0, 0.125 |
| 1 | Workflow | 2/0, 0.5 | 2/2, 1 | 20/0, 1.90735e-06 | N=8, 2/0, 0.5 | N=4, 1/0, 1 | N=4, 1/0, 1 |
| 1 | All | 2/0, 0.5 | 4/3, 1 | 41/16, 0.00126356 | N=100, 20/0, 1.90735e-06 | N=12, 6/0, 0.03125 | N=21, 11/0, 0.000976562 |
| 0 | Store | 0/0, 1 | 37/0, 1.45519e-11 | 36/0, 2.91038e-11 | N=64, 0/0, 1 | N=1, 0/0, 1 | N=10, 0/0, 1 |
| 0 | Knowledge | 0/0, 1 | 32/0, 4.65661e-10 | 16/0, 3.05176e-05 | N=28, 0/0, 1 | N=7, 0/0, 1 | N=7, 0/0, 1 |
| 0 | Workflow | 4/12, 0.0768127 | 12/4, 0.0768127 | 6/12, 0.237885 | N=8, 0/0, 1 | N=4, 0/0, 1 | N=4, 0/0, 1 |
| 0 | All | 4/12, 0.0768127 | 81/4, 1.09974e-19 | 58/12, 2.24892e-08 | N=100, 0/0, 1 | N=12, 0/0, 1 | N=21, 0/0, 1 |

### Offline reproduction

Starting from the original journal, copy the generation files into a new ignored directory and replay them on CPU. The analysis validates the manifest, checksums both trial logs against their own summaries, verifies all paired scores and compares the sorted per-trial hashes with latency removed. All 688 receipts matched the published digest, including execution events, returned values and grades.

```sh
mkdir runs/s05-a4-replay
cp runs/ptc-baseline-v1/manifest.json runs/ptc-baseline-v1/done.json runs/ptc-baseline-v1/batch-*.json runs/s05-a4-replay/
python -B -m looplab.ptc.baseline grade --store data/store-v1 --out runs/s05-a4-replay
python -B -m looplab.ptc.depth_archive
```

| Artifact | SHA-256 |
|---|---|
| Original generation manifest | `d03b5d67a110b1e0c5de2193ec4cc7e79999d08473d1de494c68f5651b3be31e` |
| Time-independent receipts in both runs | `f01370e67994001163622fa6c038c71f93c24cb6e17381dae4d273f05406b9f9` |

## Decoding study on 40 distinct public prompts

We drew the subset using identities and a fixed RNG seed of 50421, without filtering on previous successes or lengths. This is sensitivity analysis on reused panels. It is a different mix from the 172-attempt depth comparison. The K4 greedy arm is generated anew in the same ten-row batches as the other modes. The panel contains no separate knowledge-fixture stratum.

| Stratum | Selection and unit of success |
|---|---|
| Store | Five PopQA-tail and five post-checkpoint USGS questions. A verified lookup and exact return in the original catalog. |
| Counterfactual | Ten distinct edit subjects. The same script must pass on both the original and edited records. |
| Workflow | Five development and five held-out cases. Each split includes every template × naming pair plus one additional case. Five use renamed operations and five encounter the post-commit timeout across the two splits. One hidden timeout outcome per distinct public prompt. |
| Logic | Ten [A2](LOGIC-V2.md) owner-set joins with 3, 2, 2 and 3 cases at depths 3, 4, 5 and 6 respectively. The same program must pass in both result orders. |

Each procedure has the original one-shot example, answer contract and grader. Each draw and world starts fresh. Three of the strata have no uniform guessing distribution. For logic, a blind letter has a 1/5 (20%) label match rate. Replaying one letter in both orders does not square that rate. A script that always returns a constant without a call has **0% verified chance** in all four strata.

- **Greedy** has thinking off. Budgets are 256 for either store stratum, 512 for workflow and 192 for logic.
- **Thinking** uses Dory's native efficient effort option and open thinking tag, greedy decoding and a 2,048-token total cap including the final program. A unique closing boundary is required. We discard the private span before logging the final response. A cap always fails and its code never executes. This comparison changes both the model's mode and the token allowance.
- **Sampling** uses thinking off and the same caps as greedy. Scale FP32 logits by temperature 0.6 before nucleus filtering at top-p 0.95. Draw from the retained distribution. The MLX seed is derived independently for each ordered batch and draw from the experiment seed, draw name and prompt IDs. Four attempts are independent of tool feedback. The oracle pass@4 score is an opportunity to succeed if a verifier is available.

### Reproduction of decoding study

Use the A4 checkpoint on top of `6e43147`, the pinned BF16 model and original SQLite worlds. Frozen MLX holds `../atlas/.metal.lock` for all six K4 passes through this subset. In this section a draw always gets its own complete four-loop execution. A CPU replay reconstructs the same trials twice. All generated artifacts stay under ignored `runs/decode-audit-v1`.

```sh
python -B -m looplab.ptc.decode_panel freeze
../ouro/.venv/bin/python -B -u -m looplab.ptc.decode_panel run
python -B -m looplab.ptc.decode_panel grade
python -B -m looplab.ptc.decode_panel grade
python -B -m unittest discover -s tests -v
```

| Input | SHA-256 |
|---|---|
| Decoding driver and task selection | `86884b172cb2f021ce37cab2b17d3b3202a4761939e6f0c7b5198b59e9354f50` |
| Dory chat template | `82753bef5cedc4932c1ed509b5c9a12be680fd86d1adb65bc3f7398d11c8eebc` |
| All ordered requests | `005132704e6bfc75fb452e7d7ca0d803f481e84e23d3df82b137a69604e1ddff` |
| Pre-inference seal | `046cc7f6483058f1ff4f0032bff581ab7697d02b81442529479b3ac9bf3524be` |
| Deterministic decoding receipts | `80ccbc8c2472d9e76f9499b1fd9c0538fc0426daefd7e6db4415c8a2264898b2` |

The two CPU grading passes matched byte for byte. We verified 16 distinct sampler seeds for four draws on each of four strata. The full suite passed 286 CPU tests and the six opt-in Metal tests passed separately.

### What the extra attempts buy

Thinking passed 9/40 versus greedy's 4/40 (six gains, one loss, p = .125). It used 52,839 emitted tokens versus 6,335 for greedy. All ten thinking-enabled workflows hit the cap before closing the thinking span. There is no evidence here about how those programs would perform with a longer allowance. Four logic responses also hit the thinking cap, one after closing the span.

The four individual draws passed **11, 6, 9 and 5** of 40, respectively. Pooling all draws yields 31 successes in 160 attempts on 40 recurring items. The first draw is the strongest of the four in this run. **Oracle pass@4 reached 18/40** with 14 gains and no losses against greedy (p = .00012207). Only two of six template clusters improved, with no losses (p = .5). No decoding mode solved a workflow. This result motivates investigating selection and verification. It does not demonstrate that a system can pick the correct script before an irreversible write.

### K4 decoding sensitivity

Each item counts once. One counterfactual program must succeed in both snapshots and one logic program must pass in both orders. Sample 1 uses the first draw. Oracle pass@4 credits any one complete success among four draws. It requires a verifier to identify that success. Combining partial successes from different scripts earns no credit.

| Stratum | Greedy | Thinking | Sample 1 | Oracle pass@4 |
|---|---:|---:|---:|---:|
| Store | 2/10 (20.0%) | 2/10 (20.0%) | 2/10 (20.0%) | 5/10 (50.0%) |
| Counterfactual | 0/10 (0.0%) | 2/10 (20.0%) | 4/10 (40.0%) | 6/10 (60.0%) |
| Workflow | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) |
| Logic | 2/10 (20.0%) | 5/10 (50.0%) | 5/10 (50.0%) | 7/10 (70.0%) |
| All | 4/40 (10.0%) | 9/40 (22.5%) | 11/40 (27.5%) | 18/40 (45.0%) |

### Paired changes against greedy K4

Wins favor the indicated method. Item p-values use two-sided exact McNemar tests. Cluster p-values use two-sided exact signs of net changes per template group. Ties contribute to N and drop out of the tests. The comparisons are exploratory and unadjusted. Each uses one realized set of draws.

The template test pools all catalog questions into one group. The final test instead groups catalog items by relation across the two store strata. Workflow templates and the set-join template are unchanged.

| Stratum | Method | Items | Item W/L, p | Templates | Template W/L, p | Groups by relation | Group W/L, p |
|---|---|---:|---:|---:|---:|---:|---:|
| Store | thinking | 10 | 1/1, 1 | 1 | 0/0, 1 | 4 | 1/1, 1 |
| Store | sample1 | 10 | 2/2, 1 | 1 | 0/0, 1 | 4 | 1/1, 1 |
| Store | pass@4 | 10 | 3/0, 0.25 | 1 | 1/0, 1 | 4 | 3/0, 0.25 |
| Counterfactual | thinking | 10 | 2/0, 0.5 | 1 | 1/0, 1 | 6 | 1/0, 1 |
| Counterfactual | sample1 | 10 | 4/0, 0.125 | 1 | 1/0, 1 | 6 | 4/0, 0.125 |
| Counterfactual | pass@4 | 10 | 6/0, 0.03125 | 1 | 1/0, 1 | 6 | 4/0, 0.125 |
| Workflow | thinking | 10 | 0/0, 1 | 4 | 0/0, 1 | 4 | 0/0, 1 |
| Workflow | sample1 | 10 | 0/0, 1 | 4 | 0/0, 1 | 4 | 0/0, 1 |
| Workflow | pass@4 | 10 | 0/0, 1 | 4 | 0/0, 1 | 4 | 0/0, 1 |
| Logic | thinking | 10 | 3/0, 0.25 | 1 | 1/0, 1 | 1 | 1/0, 1 |
| Logic | sample1 | 10 | 4/1, 0.375 | 1 | 1/0, 1 | 1 | 1/0, 1 |
| Logic | pass@4 | 10 | 5/0, 0.0625 | 1 | 1/0, 1 | 1 | 1/0, 1 |
| All | thinking | 40 | 6/1, 0.125 | 6 | 2/0, 0.5 | 13 | 2/1, 1 |
| All | sample1 | 40 | 10/3, 0.0922852 | 6 | 2/0, 0.5 | 13 | 5/1, 0.21875 |
| All | pass@4 | 40 | 14/0, 0.00012207 | 6 | 2/0, 0.5 | 13 | 6/0, 0.03125 |

### K4 generation budgets

Caps count failed generations, including any that closed their thinking span before the cap. Closure measures only whether thinking ended. Emitted tokens include EOS when present and exclude the prompt. Pass@4 charges all four generations, including sample 1. The sample 1 row is a subset. Differing token budgets and multiple attempts limit causal attribution to decoding alone.

| Stratum | Method | Caps / draws | Thinking closed | Emitted | Emitted / item |
|---|---|---:|---:|---:|---:|
| Store | greedy | 0/10 (0.0%) | — | 855 | 85.5 |
| Store | thinking | 0/10 (0.0%) | 10/10 (100.0%) | 8,494 | 849.4 |
| Store | sample1 | 0/10 (0.0%) | — | 965 | 96.5 |
| Store | pass@4 | 0/40 (0.0%) | — | 3,665 | 366.5 |
| Counterfactual | greedy | 0/10 (0.0%) | — | 879 | 87.9 |
| Counterfactual | thinking | 0/10 (0.0%) | 10/10 (100.0%) | 4,547 | 454.7 |
| Counterfactual | sample1 | 0/10 (0.0%) | — | 898 | 89.8 |
| Counterfactual | pass@4 | 0/40 (0.0%) | — | 3,547 | 354.7 |
| Workflow | greedy | 2/10 (20.0%) | — | 3,569 | 356.9 |
| Workflow | thinking | 10/10 (100.0%) | 0/10 (0.0%) | 20,480 | 2048.0 |
| Workflow | sample1 | 2/10 (20.0%) | — | 4,004 | 400.4 |
| Workflow | pass@4 | 7/40 (17.5%) | — | 15,004 | 1500.4 |
| Logic | greedy | 2/10 (20.0%) | — | 1,032 | 103.2 |
| Logic | thinking | 4/10 (40.0%) | 7/10 (70.0%) | 19,318 | 1931.8 |
| Logic | sample1 | 0/10 (0.0%) | — | 713 | 71.3 |
| Logic | pass@4 | 2/40 (5.0%) | — | 3,391 | 339.1 |
| All | greedy | 4/40 (10.0%) | — | 6,335 | 158.4 |
| All | thinking | 14/40 (35.0%) | 27/40 (67.5%) | 52,839 | 1321.0 |
| All | sample1 | 2/40 (5.0%) | — | 6,580 | 164.5 |
| All | pass@4 | 9/160 (5.6%) | — | 25,607 | 640.2 |
