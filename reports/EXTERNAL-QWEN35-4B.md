# A5 · Tool use and graph reasoning in two frozen 4B hybrids

**Both models used supplied evidence well and struggled to retrieve it. The strongest way to present a task depended on the model.** Dory 2.0 K4 passed more one-shot programs and indexed workflows. Single-pass Qwen3.5-4B passed more graph programs and more flat workflows after retry. The data do not establish a general advantage for looping.

In programmatic tool calling (PTC), the model writes a script to use documented tools. A grader checks the result, the evidence and any required state changes. The graph tests include reachability and a harder join that asks for the complete set of owners of reachable dependencies. The workflow tests change how the model discovers available tools.

The same prompts and graders were used throughout, with only the native chat framing adapted. K2 and K4 specify two and four passes through Dory’s recurrent block. Each cell counts successes. The last column gives Qwen wins and losses against K4 and a two-sided exact McNemar p-value on paired items. The autonomous row counts snapshots here. Section 1 also groups them by subject. Rows overlap and must not be added.

| Matched condition | N | Dory K2 | Dory K4 | Qwen | Qwen W/L, p |
|---|---:|---:|---:|---:|---:|
| Supplied five choices | 84 | 84 | 84 | 80 | 0/4, .125 |
| Supplied free-form | 84 | 84 | 84 | 84 | 0/0, 1 |
| Supplied program | 84 | 84 | 84 | 84 | 0/0, 1 |
| Autonomous store | 84 | 0 | 14 | 0 | 0/14, .000122 |
| One-shot PTC, including store | 172 | 12 | 36 | 9 | 0/27, 1.49 × 10⁻⁸ |
| Graph direct, 8 tokens | 80 | 17 | 16 | 16 | 9/9, 1 |
| Graph reasoning, 192 tokens | 80 | 64 | 62 | 40 | 2/24, .0000105 |
| Graph program, 192 tokens, both orders | 80 | 40 | 49 | 65 | 27/11, .0139 |
| Flat by turn two | 60 | 26 | 15 | 29 | 25/11, .0288 |
| Page by turn two | 60 | 12 | 29 | 0 | 0/29, 3.73 × 10⁻⁹ |
| Indexed page by turn two | 60 | 24 | 57 | 8 | 0/49, 3.55 × 10⁻¹⁵ |
| Decoding subset, greedy | 40 | 0 | 4 | 9 | 7/2, .180 |
| Decoding subset, thinking | 40 | 0 | 9 | 0 | 0/9, .00391 |
| Decoding subset, oracle pass@4 | 40 | 3 | 18 | 10 | 3/11, .0574 |

## What carried over

**Both models followed supplied evidence.** Both Dory budgets and Qwen returned the exact supplied text and wrote a valid program on all 84 snapshots, including correct switches on all 20 edits. Qwen missed four edits in forced choice. With the record hidden, K4 verified 14 answers. K2 and Qwen verified none. For Qwen the drop from supplied program to autonomous lookup was 0 wins and 64 losses by subject (p = 1.08 × 10⁻¹⁹). It persisted by property (0/10, p = .00195). Of Qwen's 84 autonomous attempts, 64 failed schema or grounding checks, 19 returned the wrong answer and one ran out of tokens. Across those failures, 44 scripts returned normally. Normal execution alone did not ensure correct evidence use.

**K4 led on one-shot tools.** All nine Qwen passes were also K4 passes. K4 solved another 27 across store, knowledge and workflows (p = 1.49 × 10⁻⁸ by item, .00781 by template). Even when both scripts were valid, the gap remained 27/0. Among the 47 tasks where both programs returned normally, K4 led 31 to 9. This last comparison conditions on model behavior. Neither checkpoint solved any held-out workflow in this panel.

**The graph result depended on the task and the response format.** With equal 192-token caps, Qwen gained 34 joins and lost nine reachability items when moving from written reasoning to a checked program (p = .000170 across items, p = 1 across the two families). Dory K4 went from 24 to 9 joins and from 38 to 40 reachability successes. Qwen beat K4 on programmatic joins (34 vs 9, 27/2, p = 1.62 × 10⁻⁶), and trailed on programmatic reachability (31 vs 40, 0/9, p = .00391). Reversing the results changed no pass decisions. Qwen hit the cap on **every one of its 40** written join answers, versus 16 K4 and 12 K2 caps. The 0/40 is a failure to finish under this policy. It cannot measure uncapped join competence.

**The interface ranking reversed.** On Qwen, flat went from zero first-turn successes to 29 after retry. Of those recoveries, 18 came on fresh pipelines, nine on planners and two on partial tasks. The indexed page improved over the unhinted page (8/0, p = .00781), with all eight successes on partial tasks. Against flat it lost 29 and gained eight (p = .000753). K4 instead went from 15/60 with flat to 57/60 with the index. No Qwen or K4 turn truncated. Neither model invoked `whyBlocked`. The Qwen page failures include many runtime errors from referencing variables before initialization. The result is sensitive to the prompt, interface and generated code together. The index alone cannot be credited for the K4 gains. The flat Qwen timing includes a 67-step batch that took 156 seconds. We retained that observation.

**Four draws gave Qwen little headroom on this subset.** Qwen greedy solved nine of ten joins and none of the 30 other tasks. Oracle pass@4 solved the tenth join and nothing else (1/0 vs greedy, p = 1). Thinking solved 0/40, with all ten joins among the 14 capped generations. Dory K4 went from 4/40 greedy to 18/40 with four draws (14/0, p = .000122). The between-model difference in four-draw scores is less conclusive (Qwen 3 wins and 11 losses, p = .0574). The verifier knows whether each answer is correct. These are upper bounds for a selector choosing among these four draws, and the selected tasks cannot estimate performance on a fresh workload.

**Within Dory the loop budget interacted with the interface.** K4 gained 33 indexed workflows and lost none relative to K2 (p = 2.33 × 10⁻¹⁰). It gained seven and lost 18 on flat tools (p = .0433). First-turn flat success rose from 6 to 13 but successful recoveries fell from 20 to two. Adding the index to an unhinted page helped all three configurations. Only K4 scored higher with the index than with flat tools. When grouped by family, even the 33/0 indexed gain over K2 gives p = .25 with three groups. All nine additional graph program successes came from joins. These findings motivate testing the same interfaces on new workflow families and separating program formulation from execution errors.

## Matched protocol

**Checkpoint.** The official [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) release at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` is the instruction model. Its [configuration](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json) specifies 32 text layers, with three Gated DeltaNet blocks followed by a full-attention block in each group of four. We used the native MLX-LM text loader with strict loading, no remote code, no quantization and no adapter. MLX-LM omits the vision and multi-token prediction modules for this path. We preserved the checkpoint's dtypes, including 15,360 bytes of FP32 state-decay and normalization weights alongside 8,411,494,912 bytes of BF16 language weights. No conversion or training.

| Input | Pin |
|---|---|
| Qwen tokenizer SHA-256 | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| Qwen native chat template SHA-256 | `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715` |
| Official shard 1 SHA-256 | `26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61` |
| Official shard 2 SHA-256 | `cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188` |
| MLX stack | `mlx-lm 0.32.2`, `mlx 0.32.5`, `tokenizers 0.23.3` |
| Frozen Dory 2.0 4B BF16 revision | `af684721c4ab7e71eb63fb60b70146f2faae8aa5` |
| A5 pre-inference seal SHA-256 | `b794e53ee500357075e0b1a7b3442e028722b9b89e6aa024bbffe97d91dfb6db` |

**Pairing.** K2 and K4 mean fresh runs at independently conditioned Dory budgets. The [one-shot archive](PTC-BASELINE.md) supplies both depths. Sprint 05 supplies the remaining K4 scores. We filled the missing K2 conditions in this sprint and confirmed the historical K4 results using the existing task IDs. Qwen makes one ordinary forward through its layers per token. The two checkpoints also differ in training, tokenization and model design. Only comparing Dory against itself manipulates its loop budget, and that changes both conditioning and depth.

**Prompts.** We verified the full archived baseline plan, the store probe source and the four [Sprint 05](MAC-SPRINT-05.md) input seals against the original prompt plans. System and user text, examples, schemas, choice order, bindings, visible reasoning instructions, retry policy and extraction stayed fixed. The native Qwen [chat template](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/chat_template.jinja) matched the adapter on every scheduled message. No extra BOS. Primary prompts set `enable_thinking=False`. Qwen opens with `<think>\n\n</think>\n\n` and Dory with `<think></think>`. The forced-choice cue follows this opening. Each model uses its own tokenizer. Stop on native end-of-text or turn-end (Qwen 248044/248046, Dory 2/11). Token counts therefore represent different amounts of text. A3 retries use the same sealed template and each model's own state and observations. A4 thinking uses the official open thinking tag, with the archived Dory efficient-effort marker confined to Dory's native template.

| Task | Budget in model tokens | Decision rule |
|---|---:|---|
| [Supplied](STORE-CONTROL.md) five choices | One logit position | Pool bare and space-prefixed letter scores by log-sum-exp |
| Supplied text, supplied program, autonomous store | 256 | Exact string, same extraction and fresh interpreter for programs |
| One-shot knowledge and workflow | 384 and 512 | Original six primary outcomes, including failures |
| [Graph](LOGIC-V2.md) | 8 / 192 / 192 | Letter only, last reasoning line alone, or one program passing both result orders |
| [Page](HATEOAS-CONFIRMATORY.md) | 320 per turn | Persistent state, at most one retry, milestone and minefield checks |
| [Decoding subset](DEPTH-PTC-AUDIT.md) | Original task caps or 2,048 for thinking | Greedy, thinking greedy and four independently seeded samples at temperature 0.6 then top-p 0.95 |

A cap scores zero even when the prefix looks complete. No repairs. We graded programs in the pinned local Psychoscript fixture sandbox. Tests below are exact, two-sided and unadjusted. W/L denotes discordant pairs, and grouped tests sign the net change within each cluster, dropping ties. A low item-level p-value does not imply replication across templates. In particular the graph and page studies have only two and three task families. The store panel reuses subjects, and the decoding subset reuses tasks. We do not combine these scores into an overall leaderboard.

### Native prompt plan hashes

The seal covers the original plans and the rendered plans below. These SHA-256 hashes include the native first-turn prompt strings, arm, budget and cap. A1 covers the full plan even though the K2 autonomous programs were available from Sprint 03. A3 hashes the realized retries separately before each second turn. A4 includes all six decoding modes.

| Plan | Dory K2 | Qwen |
|---|---|---|
| A1 | `36fd988d05b0074e0ae12070e6bbf7faa33d589c05aba632d0367e18ec08a13a` | `7a12ab61594b77862cb75274b1bf1699295d7f48eb43c95fd9603d9c6a67f127` |
| A2 | `e632b7fea99cb2590e70abeee5cc5fd2754e8236c932804dc51184247942cdc0` | `480d4daae0f51555c7832c9fa455b56799fc52e564f38ad291c1133c26e8fac9` |
| A3 | `6873e80bb12e07833b9402668aaf10d196ef647e5113bb502a416284c19c724b` | `0f99c4ae8300265ed88ec027cc3c9c924b4116a8a08194e21c07f2fb8cf01f59` |
| A4 | `212e29e7f8829eb1a6cf9dd955be9f14ef38750a74bf2bedead78665e21cb9ed` | `fe1cfe9b62af89ca5e307da845099b09a52d714c617357fe590d18161a8df92d` |

## Reproduction and audit

We ran on Apple Silicon under the exclusive `../atlas/.metal.lock`. The helper acquires this lock before loading either model. A synthetic two-prompt check compared shared-prefix, right-padded batches with singleton prefill and the next cached step. Greedy decisions agreed 4/4 for Qwen and 4/4 for Dory K2. Maximum absolute logit differences were 0.142578125 and 0.25 respectively. This small check does not prove bitwise identity or guarantee agreement on near ties.

Start at the code in this report's commit. Original inputs and analysis archives come from the protocols at `3e90ed9ac719cb0983823245d60b250965700002`. Reuse the original Dory checkpoint, pinned local interpreter, `data/store-v1` and original receipts in `runs/{store-probe-v1,ptc-baseline-v1,store-control-v1,logic-v2,pages-confirm-v1,decode-audit-v1}`. A fresh clone requires local reconstruction of those archives. The audit intentionally rejects changed receipts. All journals, traces, per-item records and timing logs for this run stay in the ignored `runs/qwen35-4b-v1/`. No weights are in Git.

The following commands show the evaluation in execution order. Download only the seven files in `external_model.FILES` at the pinned Hub revision. The Hub CLI command is equivalent to the revision-specific HTTP downloads used here. The first freeze requires an empty output directory. The run commands resume completed batches against the existing seal. The grade commands can run on CPU as soon as each panel completes, using `--panels` to select a subset. Each panel was replayed twice to check for changed grades.

```sh
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
    --local-dir ../qwen35-4b --include '*.safetensors' model.safetensors.index.json \
    config.json tokenizer.json tokenizer_config.json chat_template.jinja
MX=../ouro/.venv/bin/python
CPU=../glide/.wan-venv/bin/python
"$MX" -B -m looplab.ptc.external freeze
"$MX" -B -u -m looplab.ptc.external run --model dory2 --panels a1 a2
"$MX" -B -u -m looplab.ptc.external_timing
"$MX" -B -u -m looplab.ptc.external run --model qwen
"$MX" -B -u -m looplab.ptc.external run --model dory2 --panels a3 a4
for model in dory2 qwen; do
    "$CPU" -B -m looplab.ptc.external grade --model "$model"
    "$CPU" -B -m looplab.ptc.external grade --model "$model"
done
"$CPU" -B -m looplab.ptc.external_report
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    "$CPU" -B -m unittest discover -s tests -v
```

## 1. Supplied records and autonomous programs

### Supplied evidence and autonomous lookup

The same 64 subjects supply 84 snapshots. A switch requires success on both the base and edited records of one subject. Each autonomous script is executed unchanged in both worlds. Supplied responses receive the current record in the prompt. Exact strings retain whitespace, punctuation and case. Program scores require a working return. Autonomous scores also require ordered, trace-verified evidence.

A uniform letter guess has probability 20% per forced decision and two independent guesses have probability 4% of a correct switch. Free text and programs have no uniform guessing distribution. An autonomous constant return without tool evidence has zero verified chance.

Cells give passes out of N. W/L favors Qwen over Dory K4 with a two-sided exact p-value. The 84-snapshot rows sign net changes within 64 subjects. Originals and switches use exact McNemar on subjects.

| Slice and format | N | K2 | K4 | Qwen | W/L, p |
|---|---:|---:|---:|---:|---:|
| All snapshots · Five choices | 84 | 84 | 84 | 80 | 0/4, 0.125 |
| All snapshots · Free-form | 84 | 84 | 84 | 84 | 0/0, 1 |
| All snapshots · Program | 84 | 84 | 84 | 84 | 0/0, 1 |
| All snapshots · Autonomous | 84 | 0 | 14 | 0 | 0/12, 0.000488281 |
| Originals · Five choices | 64 | 64 | 64 | 64 | 0/0, 1 |
| Originals · Free-form | 64 | 64 | 64 | 64 | 0/0, 1 |
| Originals · Program | 64 | 64 | 64 | 64 | 0/0, 1 |
| Originals · Autonomous | 64 | 0 | 12 | 0 | 0/12, 0.000488281 |
| Switches · Five choices | 20 | 20 | 20 | 16 | 0/4, 0.125 |
| Switches · Free-form | 20 | 20 | 20 | 20 | 0/0, 1 |
| Switches · Program | 20 | 20 | 20 | 20 | 0/0, 1 |
| Switches · Autonomous | 20 | 0 | 2 | 0 | 0/2, 0.5 |

Within Qwen, W/L favors autonomous lookup. The final column signs the net difference for each property.

| Qwen comparison | 84 snapshots by subject | 64 originals | 20 switches | 84 snapshots by property |
|---|---:|---:|---:|---:|
| Five choices → autonomous | 0/64, 1.0842e-19 | 0/64, 1.0842e-19 | 0/16, 3.05176e-05 | 0/10, 0.00195312 |
| Free-form → autonomous | 0/64, 1.0842e-19 | 0/64, 1.0842e-19 | 0/20, 1.90735e-06 | 0/10, 0.00195312 |
| Program → autonomous | 0/64, 1.0842e-19 | 0/64, 1.0842e-19 | 0/20, 1.90735e-06 | 0/10, 0.00195312 |

Forced scoring uses the first answer position and cannot truncate. The other supplied formats allow 256 generated tokens.

| Supplied caps | K2 | K4 | Qwen |
|---|---:|---:|---:|
| Free-form | 0/84 (0.0%) | 0/84 (0.0%) | 0/84 (0.0%) |
| Program | 0/84 (0.0%) | 0/84 (0.0%) | 0/84 (0.0%) |

### One-shot programs

The 84 autonomous store attempts above contribute once to the 172 attempts here. The other 88 test knowledge and workflow fixtures. Each row pairs the same split, task, API naming and hidden world. W/L favors Qwen over K4, followed by unadjusted two-sided exact McNemar p. The final checks group correlated trials.

| Slice | N | K2 | K4 | Qwen | W/L, p |
|---|---:|---:|---:|---:|---:|
| Store | 84 | 0 | 14 | 0 | 0/14, 0.00012207 |
| Store · PopQA tail | 20 | 0 | 10 | 0 | 0/10, 0.00195312 |
| Store · USGS | 24 | 0 | 0 | 0 | 0/0, 1 |
| Store · Counterfactual worlds | 40 | 0 | 4 | 0 | 0/4, 0.125 |
| Knowledge | 56 | 12 | 18 | 9 | 0/9, 0.00390625 |
| Knowledge · train · original | 16 | 6 | 10 | 4 | 0/6, 0.03125 |
| Knowledge · train · renamed | 16 | 6 | 6 | 5 | 0/1, 1 |
| Knowledge · heldout · original | 12 | 0 | 2 | 0 | 0/2, 0.5 |
| Knowledge · heldout · renamed | 12 | 0 | 0 | 0 | 0/0, 1 |
| Workflow | 32 | 0 | 4 | 0 | 0/4, 0.125 |
| Workflow · train · original | 8 | 0 | 1 | 0 | 0/1, 1 |
| Workflow · train · renamed | 8 | 0 | 3 | 0 | 0/3, 0.25 |
| Workflow · heldout · original | 8 | 0 | 0 | 0 | 0/0, 1 |
| Workflow · heldout · renamed | 8 | 0 | 0 | 0 | 0/0, 1 |
| All | 172 | 12 | 36 | 9 | 0/27, 1.49012e-08 |

One primary outcome per attempt follows the original six-bucket taxonomy. Caps are already in the runtime or budget column. The 136 distinct prompts count a reused script once, including when two timeout outcomes or both catalog snapshots are graded.

| Model | Extract / syntax | Runtime / budget | Schema / grounding | State / minefield | Wrong value | Pass | Capped attempts | Capped prompts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K2 | 4 | 36 | 106 | 6 | 8 | 12 | 2/172 (1.2%) | 1/136 (0.7%) |
| K4 | 1 | 21 | 85 | 20 | 9 | 36 | 4/172 (2.3%) | 2/136 (1.5%) |
| Qwen | 0 | 16 | 95 | 24 | 28 | 9 | 5/172 (2.9%) | 3/136 (2.2%) |

The following breakdown isolates autonomous store attempts. A normal VM return can still fail verification. Both the cap count and the normal-return count overlap the six primary outcomes.

| Store only | Extract / syntax | Runtime / budget | Schema / grounding | State / minefield | Wrong value | Pass | Capped | Normal VM return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K2 | 1 | 0 | 80 | 0 | 3 | 0 | 0/84 (0.0%) | 17/84 (20.2%) |
| K4 | 0 | 0 | 70 | 0 | 0 | 14 | 0/84 (0.0%) | 14/84 (16.7%) |
| Qwen | 0 | 1 | 64 | 0 | 19 | 0 | 1/84 (1.2%) | 44/84 (52.4%) |

Valid means uncapped, extractable and parsed. Completed additionally requires a normal VM return. Each conditional row filters on both compared models, so the rows can have different denominators. These selected subsets describe failures and cannot establish a causal effect of depth. Template tests sign the net change per template, treating all catalog trials as one group.

| Comparison | Paired cohort | N | Left passes | Right passes | Right W/L, p | By template W/L, p |
|---|---|---:|---:|---:|---:|---:|
| K2 → K4 | all | 172 | 12 | 36 | 24/0, 1.19209e-07 | N=12, 6/0, 0.03125 |
| K2 → K4 | valid | 163 | 12 | 36 | 24/0, 1.19209e-07 | N=12, 6/0, 0.03125 |
| K2 → K4 | complete | 22 | 12 | 16 | 4/0, 0.125 | N=4, 1/0, 1 |
| K4 → Qwen | all | 172 | 36 | 9 | 0/27, 1.49012e-08 | N=12, 0/8, 0.0078125 |
| K4 → Qwen | valid | 164 | 36 | 9 | 0/27, 1.49012e-08 | N=12, 0/8, 0.0078125 |
| K4 → Qwen | complete | 47 | 31 | 9 | 0/22, 4.76837e-07 | N=11, 0/7, 0.015625 |

## 2. Hardened graph reasoning

### Graph answers by dependency depth

A uniform letter guess matches 1/5 (20%) in every cell. A constant program without a qualifying read has 0% verified success. One generated program must pass in both result orders. Qwen wins appear first in each cross-model W/L pair, followed by the unadjusted two-sided exact McNemar p-value. Grouped signs use each of two task families once.

| Method | Dory K2 | Dory K4 | Qwen | vs K2 | vs K4 | vs K2 grouped | vs K4 grouped |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct_8 | 17/80 (21.2%) | 16/80 (20.0%) | 16/80 (20.0%) | 10/11, 1 | 9/9, 1 | 1/1, 1 | 0/0, 1 |
| direct_cot_192 | 64/80 (80.0%) | 62/80 (77.5%) | 40/80 (50.0%) | 2/26, 3.03239e-06 | 2/24, 1.04904e-05 | 1/1, 1 | 1/1, 1 |
| logic | 40/80 (50.0%) | 49/80 (61.3%) | 65/80 (81.2%) | 34/9, 0.000170155 | 27/11, 0.013853 | 1/1, 1 | 1/1, 1 |

Within Dory, wins favor K4 over K2. Grouping uses the same units as the cross-model test.

| Method | K4 W/L, p | Grouped W/L, p |
|---|---:|---:|
| direct_8 | 5/6, 1 | 1/1, 1 |
| direct_cot_192 | 7/9, 0.803619 | 0/1, 1 |
| logic | 9/0, 0.00390625 | 1/0, 1 |

Each score triple counts direct 8 / direct reasoning 192 / verified logic 192 out of N. The last two columns give Qwen logic wins and losses against each Qwen direct arm and the exact p-value.

| Family | Hops | N | Dory K2 | Dory K4 | Qwen | Logic vs 8 | Logic vs reasoning |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reach | 3 | 10 | 3 / 9 / 10 | 3 / 8 / 10 | 2 / 10 / 9 | 7/0, 0.015625 | 0/1, 1 |
| Reach | 4 | 10 | 2 / 10 / 10 | 2 / 10 / 10 | 2 / 10 / 9 | 7/0, 0.015625 | 0/1, 1 |
| Reach | 5 | 10 | 3 / 10 / 10 | 2 / 10 / 10 | 1 / 10 / 3 | 3/1, 0.625 | 0/7, 0.015625 |
| Reach | 6 | 10 | 3 / 9 / 10 | 1 / 10 / 10 | 3 / 10 / 10 | 7/0, 0.015625 | 0/0, 1 |
| Reach | All | 40 | 11 / 38 / 40 | 8 / 38 / 40 | 8 / 40 / 31 | 24/1, 1.54972e-06 | 0/9, 0.00390625 |
| Join | 3 | 10 | 2 / 10 / 0 | 3 / 6 / 1 | 1 / 0 / 10 | 9/0, 0.00390625 | 10/0, 0.00195312 |
| Join | 4 | 10 | 2 / 6 / 0 | 3 / 4 / 1 | 2 / 0 / 8 | 7/1, 0.0703125 | 8/0, 0.0078125 |
| Join | 5 | 10 | 2 / 3 / 0 | 2 / 7 / 3 | 2 / 0 / 8 | 6/0, 0.03125 | 8/0, 0.0078125 |
| Join | 6 | 10 | 0 / 7 / 0 | 0 / 7 / 4 | 3 / 0 / 8 | 6/1, 0.125 | 8/0, 0.0078125 |
| Join | All | 40 | 6 / 26 / 0 | 8 / 24 / 9 | 8 / 0 / 34 | 28/2, 8.67993e-07 | 34/0, 1.16415e-10 |
| All | 3 | 20 | 5 / 19 / 10 | 6 / 14 / 11 | 3 / 10 / 19 | 16/0, 3.05176e-05 | 10/1, 0.0117188 |
| All | 4 | 20 | 4 / 16 / 10 | 5 / 14 / 11 | 4 / 10 / 17 | 14/1, 0.000976562 | 8/1, 0.0390625 |
| All | 5 | 20 | 5 / 13 / 10 | 4 / 17 / 13 | 3 / 10 / 11 | 9/1, 0.0214844 | 8/7, 1 |
| All | 6 | 20 | 3 / 16 / 10 | 1 / 17 / 14 | 6 / 10 / 18 | 13/1, 0.00183105 | 8/0, 0.0078125 |
| All | All | 80 | 17 / 64 / 40 | 16 / 62 / 49 | 16 / 40 / 65 | 52/3, 1.54188e-12 | 34/9, 0.000170155 |

For Qwen logic versus direct 8 and direct reasoning, the exact signs by family are 2/0, 0.5 and 1/1, 1.

Reversed W/L counts changes when reversing both reach and owner lists for the same program. A cap fails both replays and counts once per generation.

| Model | Normal | Reversed | Both | Reversed W/L, p | Direct 8 caps | Reasoning caps | Logic caps |
|---|---:|---:|---:|---:|---:|---:|---:|
| K2 | 40 | 40 | 40 | 0/0, 1 | 0/80 (0.0%) | 12/80 (15.0%) | 1/80 (1.2%) |
| K4 | 49 | 49 | 49 | 0/0, 1 | 0/80 (0.0%) | 16/80 (20.0%) | 4/80 (5.0%) |
| Qwen | 65 | 65 | 65 | 0/0, 1 | 0/80 (0.0%) | 40/80 (50.0%) | 0/80 (0.0%) |

Caps by family are shown as direct 8 / reasoning / logic. The paired tests compare the indicated Qwen arm with the same K4 arm. No capped item is removed.

| Family | N | K2 caps | K4 caps | Qwen caps | Reasoning W/L, p | Logic W/L, p |
|---|---:|---:|---:|---:|---:|---:|
| Join | 40 | 0 / 12 / 1 | 0 / 16 / 4 | 0 / 40 / 0 | 0/24, 1.19209e-07 | 27/2, 1.62423e-06 |
| Reach | 40 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 2/0, 0.5 | 0/9, 0.00390625 |

## 3. Stateful interfaces

### Confirmatory page interfaces

Flat lists all endpoints. Page omits producer hints. Index adds structured block feedback and the callable index. Each model receives its own first-turn observation on retry. T1 is first-turn success and T2 is cumulative success. A constant guess with no actions has 0% verified chance. No uniform guess rate exists over programs.

| Family | Arm | N | K2 T1 → T2 | K4 T1 → T2 | Qwen T1 → T2 |
|---|---|---:|---:|---:|---:|
| Planner | Flat | 20 | 0 → 20 | 6 → 6 | 0 → 9 |
| Planner | Page | 20 | 7 → 7 | 11 → 11 | 0 → 0 |
| Planner | Index | 20 | 15 → 18 | 20 → 20 | 0 → 0 |
| Pipeline | Flat | 20 | 0 → 0 | 0 → 0 | 0 → 18 |
| Pipeline | Page | 20 | 0 → 0 | 0 → 0 | 0 → 0 |
| Pipeline | Index | 20 | 0 → 0 | 20 → 20 | 0 → 0 |
| Partial | Flat | 20 | 6 → 6 | 7 → 9 | 0 → 2 |
| Partial | Page | 20 | 5 → 5 | 18 → 18 | 0 → 0 |
| Partial | Index | 20 | 6 → 6 | 17 → 17 | 2 → 8 |
| All | Flat | 60 | 6 → 26 | 13 → 15 | 0 → 29 |
| All | Page | 60 | 12 → 12 | 29 → 29 | 0 → 0 |
| All | Index | 60 | 21 → 24 | 57 → 57 | 2 → 8 |

#### Page costs and action counts

Recovery counts second-turn passes among retries. Caps include both turns at 320 tokens per attempt. Input and output totals charge each exposure even when the same public prompt shares a generation. T1 input counts initial prompts only. Total includes all input and output. Model tokenizers differ. The host's setup call is excluded from action counts.

| Family | Arm | Model | Recovery | Caps / turns | T1 input | All input | Output | Total | Calls | Illegal | Blocked | `whyBlocked` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Planner | Flat | K2 | 20/20 (100.0%) | 0/40 (0.0%) | 10,433 | 30,509 | 4,168 | 34,677 | 160 | 20 | 0 | 0 |
| Planner | Flat | K4 | 0/14 (0.0%) | 0/34 (0.0%) | 10,433 | 19,966 | 3,598 | 23,564 | 204 | 0 | 14 | 0 |
| Planner | Flat | Qwen | 9/20 (45.0%) | 0/40 (0.0%) | 10,100 | 29,342 | 4,389 | 33,731 | 168 | 20 | 2 | 0 |
| Planner | Page | K2 | 0/13 (0.0%) | 0/33 (0.0%) | 8,513 | 20,103 | 3,349 | 23,452 | 133 | 13 | 0 | 0 |
| Planner | Page | K4 | 0/9 (0.0%) | 0/29 (0.0%) | 8,513 | 15,074 | 3,089 | 18,163 | 174 | 0 | 9 | 0 |
| Planner | Page | Qwen | 0/20 (0.0%) | 0/40 (0.0%) | 8,540 | 25,970 | 3,813 | 29,783 | 80 | 40 | 0 | 0 |
| Planner | Index | K2 | 3/5 (60.0%) | 0/25 (0.0%) | 8,993 | 13,075 | 2,682 | 15,757 | 137 | 2 | 0 | 0 |
| Planner | Index | K4 | — | 0/20 (0.0%) | 8,993 | 8,993 | 2,247 | 11,240 | 120 | 0 | 0 | 0 |
| Planner | Index | Qwen | 0/20 (0.0%) | 0/40 (0.0%) | 8,980 | 26,533 | 3,689 | 30,222 | 80 | 40 | 0 | 0 |
| Pipeline | Flat | K2 | 0/20 (0.0%) | 0/40 (0.0%) | 9,152 | 20,857 | 2,232 | 23,089 | 122 | 0 | 0 | 0 |
| Pipeline | Flat | K4 | 0/20 (0.0%) | 0/40 (0.0%) | 9,152 | 21,357 | 2,224 | 23,581 | 120 | 0 | 0 | 0 |
| Pipeline | Flat | Qwen | 18/20 (90.0%) | 0/40 (0.0%) | 8,990 | 19,125 | 2,659 | 21,784 | 80 | 4 | 0 | 0 |
| Pipeline | Page | K2 | 0/20 (0.0%) | 0/40 (0.0%) | 7,264 | 18,669 | 2,431 | 21,100 | 93 | 30 | 0 | 0 |
| Pipeline | Page | K4 | 0/20 (0.0%) | 0/40 (0.0%) | 7,264 | 19,779 | 2,224 | 22,003 | 120 | 0 | 0 | 0 |
| Pipeline | Page | Qwen | 0/20 (0.0%) | 0/40 (0.0%) | 7,440 | 15,860 | 2,092 | 17,952 | 0 | 0 | 0 | 0 |
| Pipeline | Index | K2 | 0/20 (0.0%) | 0/40 (0.0%) | 7,924 | 19,793 | 2,344 | 22,137 | 80 | 40 | 0 | 0 |
| Pipeline | Index | K4 | — | 0/20 (0.0%) | 7,924 | 7,924 | 1,292 | 9,216 | 80 | 0 | 0 | 0 |
| Pipeline | Index | Qwen | 0/20 (0.0%) | 0/40 (0.0%) | 8,080 | 17,140 | 2,077 | 19,217 | 0 | 0 | 0 | 0 |
| Partial | Flat | K2 | 0/14 (0.0%) | 0/34 (0.0%) | 11,395 | 21,289 | 1,942 | 23,231 | 96 | 0 | 0 | 0 |
| Partial | Flat | K4 | 2/13 (15.4%) | 0/33 (0.0%) | 11,395 | 20,689 | 1,963 | 22,652 | 108 | 0 | 0 | 0 |
| Partial | Flat | Qwen | 2/20 (10.0%) | 0/40 (0.0%) | 11,172 | 23,324 | 2,503 | 25,827 | 8 | 0 | 0 | 0 |
| Partial | Page | K2 | 0/15 (0.0%) | 0/35 (0.0%) | 9,663 | 20,566 | 1,887 | 22,453 | 102 | 6 | 0 | 0 |
| Partial | Page | K4 | 0/2 (0.0%) | 0/22 (0.0%) | 9,663 | 11,143 | 1,391 | 12,534 | 86 | 0 | 0 | 0 |
| Partial | Page | Qwen | 0/20 (0.0%) | 0/40 (0.0%) | 9,739 | 20,458 | 2,176 | 22,634 | 0 | 0 | 0 | 0 |
| Partial | Index | K2 | 0/14 (0.0%) | 0/34 (0.0%) | 12,445 | 24,868 | 1,638 | 26,506 | 97 | 0 | 0 | 0 |
| Partial | Index | K4 | 0/3 (0.0%) | 0/23 (0.0%) | 12,445 | 15,151 | 1,405 | 16,556 | 86 | 0 | 0 | 0 |
| Partial | Index | Qwen | 6/18 (33.3%) | 0/38 (0.0%) | 12,261 | 25,691 | 2,674 | 28,365 | 89 | 12 | 0 | 0 |
| All | Flat | K2 | 20/54 (37.0%) | 0/114 (0.0%) | 30,980 | 72,655 | 8,342 | 80,997 | 378 | 20 | 0 | 0 |
| All | Flat | K4 | 2/47 (4.3%) | 0/107 (0.0%) | 30,980 | 62,012 | 7,785 | 69,797 | 432 | 0 | 14 | 0 |
| All | Flat | Qwen | 29/60 (48.3%) | 0/120 (0.0%) | 30,262 | 71,791 | 9,551 | 81,342 | 256 | 24 | 2 | 0 |
| All | Page | K2 | 0/48 (0.0%) | 0/108 (0.0%) | 25,440 | 59,338 | 7,667 | 67,005 | 328 | 49 | 0 | 0 |
| All | Page | K4 | 0/31 (0.0%) | 0/91 (0.0%) | 25,440 | 45,996 | 6,704 | 52,700 | 380 | 0 | 9 | 0 |
| All | Page | Qwen | 0/60 (0.0%) | 0/120 (0.0%) | 25,719 | 62,288 | 8,081 | 70,369 | 80 | 40 | 0 | 0 |
| All | Index | K2 | 3/39 (7.7%) | 0/99 (0.0%) | 29,362 | 57,736 | 6,664 | 64,400 | 314 | 42 | 0 | 0 |
| All | Index | K4 | 0/3 (0.0%) | 0/63 (0.0%) | 29,362 | 32,068 | 4,944 | 37,012 | 286 | 0 | 0 | 0 |
| All | Index | Qwen | 6/58 (10.3%) | 0/118 (0.0%) | 29,321 | 69,364 | 8,440 | 77,804 | 169 | 52 | 0 | 0 |

#### Final paired differences between models

Each cell gives Qwen wins/losses and unadjusted two-sided exact McNemar p. Rows grouped by family, repeated planner goal or initial workspace stage use an exact sign test on net changes per group. Ties contribute to N and drop out of the tests. Twenty planners share nine initial goals.

| Unit | Arm | N | Qwen vs K2 | Qwen vs K4 |
|---|---|---:|---:|---:|
| Planner | Flat | 20 | 0/11, 0.000976562 | 6/3, 0.507812 |
| Planner | Page | 20 | 0/7, 0.015625 | 0/11, 0.000976562 |
| Planner | Index | 20 | 0/18, 7.62939e-06 | 0/20, 1.90735e-06 |
| Pipeline | Flat | 20 | 18/0, 7.62939e-06 | 18/0, 7.62939e-06 |
| Pipeline | Page | 20 | 0/0, 1 | 0/0, 1 |
| Pipeline | Index | 20 | 0/0, 1 | 0/20, 1.90735e-06 |
| Partial | Flat | 20 | 2/6, 0.289062 | 1/8, 0.0390625 |
| Partial | Page | 20 | 0/5, 0.0625 | 0/18, 7.62939e-06 |
| Partial | Index | 20 | 4/2, 0.6875 | 0/9, 0.00390625 |
| All | Flat | 60 | 20/17, 0.742829 | 25/11, 0.0288167 |
| All | Page | 60 | 0/12, 0.000488281 | 0/29, 3.72529e-09 |
| All | Index | 60 | 4/20, 0.00154388 | 0/49, 3.55271e-15 |
| All by family | Flat | 3 | 1/2, 1 | 2/1, 1 |
| All by family | Page | 3 | 0/2, 0.5 | 0/2, 0.5 |
| All by family | Index | 3 | 1/1, 1 | 0/3, 0.25 |
| Planner by goal | Flat | 9 | 0/7, 0.015625 | 3/3, 1 |
| Planner by goal | Page | 9 | 0/3, 0.25 | 0/5, 0.0625 |
| Planner by goal | Index | 9 | 0/8, 0.0078125 | 0/9, 0.00390625 |
| Partial by stage | Flat | 3 | 0/3, 0.25 | 1/2, 1 |
| Partial by stage | Page | 3 | 0/2, 0.5 | 0/3, 0.25 |
| Partial by stage | Index | 3 | 2/1, 1 | 0/3, 0.25 |

#### Changes within Qwen

Wins favor the second interface. Both time points compare all paired tasks under the same test conventions.

| Unit | Change | N | T1 W/L, p | By T2 W/L, p |
|---|---|---:|---:|---:|
| Planner | Flat → Page | 20 | 0/0, 1 | 0/9, 0.00390625 |
| Planner | Flat → Index | 20 | 0/0, 1 | 0/9, 0.00390625 |
| Planner | Page → Index | 20 | 0/0, 1 | 0/0, 1 |
| Pipeline | Flat → Page | 20 | 0/0, 1 | 0/18, 7.62939e-06 |
| Pipeline | Flat → Index | 20 | 0/0, 1 | 0/18, 7.62939e-06 |
| Pipeline | Page → Index | 20 | 0/0, 1 | 0/0, 1 |
| Partial | Flat → Page | 20 | 0/0, 1 | 0/2, 0.5 |
| Partial | Flat → Index | 20 | 2/0, 0.5 | 8/2, 0.109375 |
| Partial | Page → Index | 20 | 2/0, 0.5 | 8/0, 0.0078125 |
| All | Flat → Page | 60 | 0/0, 1 | 0/29, 3.72529e-09 |
| All | Flat → Index | 60 | 2/0, 0.5 | 8/29, 0.000752897 |
| All | Page → Index | 60 | 2/0, 0.5 | 8/0, 0.0078125 |
| All by family | Flat → Page | 3 | 0/0, 1 | 0/3, 0.25 |
| All by family | Flat → Index | 3 | 1/0, 1 | 1/2, 1 |
| All by family | Page → Index | 3 | 1/0, 1 | 1/0, 1 |
| Planner by goal | Flat → Page | 9 | 0/0, 1 | 0/6, 0.03125 |
| Planner by goal | Flat → Index | 9 | 0/0, 1 | 0/6, 0.03125 |
| Planner by goal | Page → Index | 9 | 0/0, 1 | 0/0, 1 |
| Partial by stage | Flat → Page | 3 | 0/0, 1 | 0/1, 1 |
| Partial by stage | Flat → Index | 3 | 1/0, 1 | 2/1, 1 |
| Partial by stage | Page → Index | 3 | 1/0, 1 | 2/0, 0.5 |

#### Page outcomes after retries

Each task contributes its last attempt, including first-turn successes. The final column counts runtime failures reporting access to a variable before initialization. This post-hoc diagnostic overlaps the runtime column. No outputs were repaired or rescored.

| Interface | Model | Extract / syntax | Runtime / budget | Schema / grounding | State / minefield | Wrong value | Pass | Before initialization |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Flat | K2 | 0 | 9 | 0 | 23 | 2 | 26 | 2 |
| Page | K2 | 0 | 0 | 18 | 26 | 4 | 12 | 0 |
| Index | K2 | 0 | 0 | 20 | 5 | 11 | 24 | 0 |
| Flat | K4 | 0 | 31 | 0 | 14 | 0 | 15 | 0 |
| Page | K4 | 0 | 19 | 0 | 10 | 2 | 29 | 0 |
| Index | K4 | 0 | 0 | 0 | 3 | 0 | 57 | 0 |
| Flat | Qwen | 0 | 18 | 2 | 2 | 9 | 29 | 18 |
| Page | Qwen | 0 | 40 | 20 | 0 | 0 | 0 | 40 |
| Index | Qwen | 0 | 27 | 21 | 0 | 4 | 8 | 27 |

Within Dory, wins favor K4 over K2. Grouping uses the same units as the cross-model test.

| Method | K4 W/L, p | Grouped W/L, p |
|---|---:|---:|
| Flat | 7/18, 0.0432853 | 1/1, 1 |
| Page | 23/6, 0.0023157 | 2/0, 0.5 |
| Index | 33/0, 2.32831e-10 | 3/0, 0.25 |

## 4. Sensitivity to decoding

### Decoding on the same 40 prompts

Each draw must solve the entire task, including both snapshots of an edited subject or both result orders of a join. Sample 1 is the first of four draws. Oracle pass@4 credits a success in any of those draws and requires a verifier. The join label has a 20% uniform guess rate. Other answers have no uniform choice baseline. A blind no-call return has 0% verified chance throughout.

W/L favors Qwen against the indicated Dory budget. The following number is the unadjusted two-sided exact paired p-value. Grouped tests sign the net changes in six templates, pooling both catalog strata, keeping four workflow templates separate and treating joins as one group.

| Method | Dory K2 | Dory K4 | Qwen | vs K2 | vs K4 | vs K2 grouped | vs K4 grouped |
|---|---:|---:|---:|---:|---:|---:|---:|
| greedy | 0/40 (0.0%) | 4/40 (10.0%) | 9/40 (22.5%) | 9/0, 0.00390625 | 7/2, 0.179688 | 1/0, 1 | 1/1, 1 |
| thinking | 0/40 (0.0%) | 9/40 (22.5%) | 0/40 (0.0%) | 0/0, 1 | 0/9, 0.00390625 | 0/0, 1 | 0/2, 0.5 |
| sample1 | 0/40 (0.0%) | 11/40 (27.5%) | 4/40 (10.0%) | 4/0, 0.125 | 2/9, 0.0654297 | 1/0, 1 | 0/2, 0.5 |
| pass@4 | 3/40 (7.5%) | 18/40 (45.0%) | 10/40 (25.0%) | 8/1, 0.0390625 | 3/11, 0.057373 | 1/1, 1 | 1/1, 1 |

Within Dory, wins favor K4 over K2. Grouping uses the same units as the cross-model test.

| Method | K4 W/L, p | Grouped W/L, p |
|---|---:|---:|
| greedy | 4/0, 0.125 | 2/0, 0.5 |
| thinking | 9/0, 0.00390625 | 2/0, 0.5 |
| sample1 | 11/0, 0.000976562 | 2/0, 0.5 |
| pass@4 | 16/1, 0.000274658 | 2/1, 1 |

Each score cell gives greedy / thinking / sample 1 / oracle pass@4. The two rightmost tests compare Qwen strategies to Qwen greedy.

| Stratum | N | Dory K2 | Dory K4 | Qwen | Thinking W/L, p | Pass@4 W/L, p |
|---|---:|---:|---:|---:|---:|---:|
| Store | 10 | 0 / 0 / 0 / 0 | 2 / 2 / 2 / 5 | 0 / 0 / 0 / 0 | 0/0, 1 | 0/0, 1 |
| Counterfactual | 10 | 0 / 0 / 0 / 0 | 0 / 2 / 4 / 6 | 0 / 0 / 0 / 0 | 0/0, 1 | 0/0, 1 |
| Workflow | 10 | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0/0, 1 | 0/0, 1 |
| Logic | 10 | 0 / 0 / 0 / 2 | 2 / 5 / 5 / 7 | 9 / 0 / 4 / 10 | 0/9, 0.00390625 | 1/0, 1 |
| All | 40 | 0 / 0 / 0 / 3 | 4 / 9 / 11 / 18 | 9 / 0 / 4 / 10 | 0/9, 0.00390625 | 1/0, 1 |

Qwen sample 1 versus greedy gives 1/6, 0.125. The grouped signs against greedy for thinking, sample 1 and pass@4 are 0/1, 1, 0/1, 1, 1/0, 1, respectively.

Caps use generation denominators. A closed thinking span alone does not imply a completed program. Draw counts show how much the realized sampled scores vary.

| Model | Greedy caps | Thinking caps | Thinking closed | Sample 1 caps | All sample caps | Passes per draw, out of 40 |
|---|---:|---:|---:|---:|---:|---:|
| K2 | 1/40 (2.5%) | 16/40 (40.0%) | 26/40 (65.0%) | 1/40 (2.5%) | 10/160 (6.2%) | 0 / 1 / 2 / 0 |
| K4 | 4/40 (10.0%) | 14/40 (35.0%) | 27/40 (67.5%) | 2/40 (5.0%) | 9/160 (5.6%) | 11 / 6 / 9 / 5 |
| Qwen | 1/40 (2.5%) | 14/40 (35.0%) | 26/40 (65.0%) | 5/40 (12.5%) | 17/160 (10.6%) | 4 / 5 / 8 / 5 |

Thinking-mode cells count capped generations / closed thinking spans. A cap can occur after a span closes.

| Stratum | N | K2 | K4 | Qwen |
|---|---:|---:|---:|---:|
| Store | 10 | 1 / 10 | 0 / 10 | 0 / 10 |
| Counterfactual | 10 | 0 / 10 | 0 / 10 | 0 / 10 |
| Workflow | 10 | 9 / 2 | 10 / 0 | 4 / 6 |
| Logic | 10 | 6 / 4 | 4 / 7 | 10 / 0 |

## Amortized generation time

Seconds per unit include prefill, padding and waiting for the longest member of a batch. Output is the mean number of emitted tokens including EOS, with zero for a forced decision. The page rows charge both turns to the original 60 tasks per arm, sharing identical prompts in the driver. Their token counts here reflect actual generation work. Section 3 charges each prompt exposure separately. Four-draw costs cover all attempts, even when the first succeeded.

Prompt rows give the unique generation count in parentheses. One autonomous program can be scored in both original and edited worlds. Timing excludes model load, tokenization, disk I/O, grading and the execution of generated programs.

K4 and one-shot K2 times come from earlier sessions except for the untimed K4 forced choices. We timed these separately with the A5 driver and reproduced 84/84 decisions. The accuracy table uses the original archive. Background load, different tokenizers and different realized lengths make these descriptive measurements.

| Arm | Unit | K2 s | K4 s | Qwen s | K2 output | K4 output | Qwen output |
|---|---|---:|---:|---:|---:|---:|---:|
| Supplied choice | prompt (84) | 0.53 | 0.81 | 0.31 | 0.0 | 0.0 | 0.0 |
| Supplied free-form | prompt (84) | 0.39 | 0.72 | 0.27 | 8.9 | 8.9 | 8.9 |
| Supplied program | prompt (84) | 0.45 | 0.75 | 0.34 | 11.9 | 11.9 | 11.9 |
| Autonomous store | prompt (64) | 1.53 | 2.56 | 1.98 | 79.6 | 90.5 | 109.8 |
| Knowledge | prompt (56) | 4.30 | 7.64 | 3.44 | 95.4 | 113.8 | 106.9 |
| Workflow | prompt (16) | 8.15 | 12.86 | 6.51 | 373.4 | 370.7 | 354.9 |
| Direct 8 | prompt (80) | 1.27 | 2.32 | 0.73 | 2.0 | 2.0 | 2.0 |
| Direct reasoning | prompt (80) | 3.44 | 5.81 | 2.92 | 100.5 | 109.2 | 126.5 |
| Logic program | prompt (80) | 2.99 | 5.32 | 2.05 | 64.5 | 65.8 | 55.8 |
| Flat | task | 4.14 | 6.56 | 6.69 | 121.2 | 110.5 | 140.7 |
| Page | task | 4.31 | 5.49 | 3.38 | 108.9 | 92.4 | 116.4 |
| Index | task | 4.03 | 3.79 | 4.38 | 91.5 | 61.8 | 122.8 |
| Subset greedy | prompt (40) | 5.33 | 9.10 | 4.20 | 153.5 | 158.4 | 155.8 |
| Subset thinking | prompt (40) | 32.45 | 57.88 | 23.71 | 1090.5 | 1321.0 | 1083.7 |
| Subset four draws | four draws | 21.52 | 35.80 | 21.35 | 599.0 | 640.2 | 719.1 |

## Execution receipt hashes

Each SHA-256 covers a canonical JSON map from the panel's relative JSONL filenames to their SHA-256 digests. For K2 in Panel 1 this covers the three new supplied formats. The autonomous K2 archive is covered by the original Sprint 03 receipt hash.

| Panel | K2 | Qwen |
|---|---|---|
| A1 | `66053c58ae246867eb33909819df2bea8672174bbcaf15da543c68ca6a44eb1c` | `eb7f92628b1766c084834e49e97194eeb6c52f6b2e613e7dfb512b93b0d83c84` |
| A2 | `24369b93e7f10fbe78ff9d477c132b916c07bd263b7a0b81d749d798cd1d4c5e` | `4ba968bb0e01f3fde1285937602fdd5bc8a3c55d432f279141cacbbd129667c1` |
| A3 | `2ab3396544564095555e898c1bab6e48682b95fb996f34fb71ef07f0e6c0343d` | `6d1c8cb2c1dafbd3cb201eccc1b6df24ed25591151be735bdc70e9effe6f013b` |
| A4 | `8692b2a7dc3ba5cccc550ccc61c2f154365307e90954b33db3d6c77af1592177` | `cf58242e7730479c59df1c3fd185680309c8ab470082fd06ac7d7310ea17c6a3` |
