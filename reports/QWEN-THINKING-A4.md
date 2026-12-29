# Paper A · Frozen Qwen3.5-4B thinking on the 40 A4 tasks

**The greedy 0/40 result understates Qwen’s performance on joins.** At the same 8,192-token cutoff, the general preset solved four tasks and precise coding solved two. At 32,768 the scores were **6/40 and 2/40**. Every success was a join. Neither preset solved a Store, Counterfactual or Workflow task. Sprint 07 Dory K4 thinking still led with **13/40** at 8,192 tokens.

For Paper A, report the greedy score with its decoding policy and cap. The general preset finished every task, including all ten joins, by 16,384 tokens. Precise coding left five joins unfinished even at 32,768. One draw per policy on ten joins cannot establish how often this happens under other seeds.

## Verified outcomes at 32,768

Passes, caps and closures count tasks. A repetitive tail is a subset of caps. At least 63 of the 125 overlapping four-token sequences in the last 128 tokens must duplicate an earlier occurrence within that tail. Output counts include a terminating token when present and exclude padding and post-EOS work. Wall seconds include prefill, graph capture, padding and the time waiting for the longer response in each pair.

| Preset | Stratum | Pass | Cap | Closed | Repetitive | Input | Output | Wall s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| General | Store /10 | 0 | 0 | 10 | 0 | 4,400 | 15,008 | 215.07 |
| General | Counterfactual /10 | 0 | 0 | 10 | 0 | 4,226 | 22,388 | 362.48 |
| General | Workflow /10 | 0 | 0 | 10 | 0 | 5,694 | 33,596 | 653.45 |
| General | Logic joins /10 | 6 | 0 | 10 | 0 | 6,431 | 75,549 | 1,012.42 |
| **General** | **All /40** | **6** | **0** | **40** | **0** | **20,751** | **146,541** | **2,243.42** |
| Precise coding | Store /10 | 0 | 0 | 10 | 0 | 4,400 | 11,240 | 222.84 |
| Precise coding | Counterfactual /10 | 0 | 0 | 10 | 0 | 4,226 | 17,838 | 368.82 |
| Precise coding | Workflow /10 | 0 | 0 | 10 | 0 | 5,694 | 17,190 | 235.11 |
| Precise coding | Logic joins /10 | 2 | 5 | 5 | 3 | 6,431 | 197,703 | 4,423.19 |
| **Precise coding** | **All /40** | **2** | **5** | **35** | **3** | **20,751** | **243,971** | **5,249.96** |

**What failed after thinking closed?** Three joins per preset failed parsing. General also lost one completed join to a runtime or budget error. Precise coding had fewer extraction or syntax failures across the panel (3 vs 6), but it finished only five joins. The five coding caps accounted for 163,840 output tokens. Three had repetitive tails. The rule leaves the other two unclassified as to cause.

| Primary outcome per task | General | Precise coding |
| --- | ---: | ---: |
| Pass | 6 | 2 |
| Generation cap | 0 | 5 |
| Extraction or syntax | 6 | 3 |
| Other runtime or budget | 2 | 4 |
| Schema or grounding | 19 | 20 |
| State or minefield | 3 | 2 |
| Wrong answer | 4 | 4 |

Both snapshots of every counterfactual and both result orders of every join agreed on the primary outcome. The table therefore counts each pair once. Schema or grounding errors dominate the 30 non-join tasks under both policies.

## Virtual budgets

Each cell gives **passes / caps / closed thinking spans** out of 40. Each column reuses its own archived responses. The Mac experiments stopped at 8,192, so they do not support larger cutoffs.

| New tokens | Qwen general | Qwen precise coding | Sprint 07 Qwen greedy thinking | Sprint 07 Dory K4 thinking |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 0 / 21 / 20 | 0 / 19 / 23 | 0 / 14 / 26 | 9 / 14 / 27 |
| 4,096 | 0 / 17 / 23 | 0 / 14 / 26 | 0 / 14 / 26 | 13 / 4 / 39 |
| 8,192 | **4 / 5 / 37** | **2 / 6 / 34** | **0 / 14 / 26** | **13 / 0 / 40** |
| 16,384 | 6 / 0 / 40 | 2 / 5 / 35 | — | — |
| 32,768 | 6 / 0 / 40 | 2 / 5 / 35 | — | — |

At 8,192 tokens, greedy thinking capped on ten joins and four workflows. Seven join tails met the repetition rule. General capped on three joins and two workflows, with no repetitive tails. Both workflows had already closed thinking. Precise coding capped on six joins, two with repetitive tails.

Beyond 8,192, general recovered two correct joins. Its three other late completions failed one runtime check and two workflow state checks. Precise coding completed one more join but its program failed parsing. **No pass status changed between 16,384 and 32,768** in either arm.

## Paired comparisons

W/L counts tasks passed only by the named preset / only by its comparator. Both historical comparators use the same 40 items at 8,192. Sprint 07 Qwen greedy thinking passed 0 in each stratum. Dory K4 passed 2 Store, 2 Counterfactual, 0 Workflow and 9 Logic. Exact two-sided McNemar p-values are exploratory and unadjusted. The tasks share templates and the gains over greedy all come from one family.

| Qwen preset | Cutoff | vs Qwen greedy W/L | p | vs Dory K4 W/L | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| General | 8,192 | 4/0 | .125 | 0/9 | .00391 |
| Precise coding | 8,192 | 2/0 | .500 | 0/11 | .000977 |
| General | 32,768 | 6/0 | .03125 | 1/8 | .03906 |
| Precise coding | 32,768 | 2/0 | .500 | 0/11 | .000977 |

General gained five and lost one against precise coding at 32,768 (p = .21875), compared with three and one at 8,192 (p = .625). At the full budget, five of general’s six successes overlapped K4. Its other success was the one join K4 missed.

## Cost and hardware

The two CUDA jobs ran serially, batch two, on one **RTX 4090 Laptop GPU** with 16,376 MiB. The full KV cache was allocated on device, with the attention window growing as needed. Each arm peaked at 10.24 GiB allocated and 10.42 GiB reserved by PyTorch. Sampling `nvidia-smi` every 500 ms recorded a peak of **10,994 MiB (10.74 GiB)** in both runs, with at least 5,055 MiB free. No cache offload or host fallback was used.

| Preset | Process wall s | Inference wall s | Steady wall s | Emitted tokens/s | Decode steps/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| General | 2,260.41 | 2,243.42 | 2,196.39 | 65.73 | 41.80 |
| Precise coding | 5,267.07 | 5,249.96 | 5,173.47 | 46.49 | 33.44 |

Process time includes verification and model loading. Steady time and both rates exclude each arm’s first batch. Emitted tokens/s includes prefill in the denominator. Decode steps/s counts one step per batch iteration and excludes prefill. The Mac baselines used MLX and batch ten. The Mac recorded heavy swapping on the Qwen workflow batch. The matched cutoff compares outcomes across stacks and cannot separate sampling from backend differences. Cross-machine timing ratios would be misleading.

## Protocol and reproduction

[The Qwen model card](https://huggingface.co/Qwen/Qwen3.5-4B#using-qwen35-via-the-chat-completions-api) recommends both presets. Each response had a 32,768-token allowance, top-p 0.95, top-k 20, min-p 0 and repetition penalty 1. General used temperature 1.0 and presence penalty 1.5. Precise coding used temperature 0.6 and presence penalty 0. Both settings change together, so their separate causal effects are unidentified.

- The [Sprint 07 protocol](https://github.com/macshonle/dory-loop-lab/blob/a5099e9ba6f312d45ea314774c9c121a3f1878de/reports/LIFTED-CAPS-V1.md) supplies both archived baselines. The [A4 selector](../looplab/ptc/decode_panel.py) used seed 50421. All 40 prompts matched the original plan hash. We checked the native template (`enable_thinking=True`) against the Sprint 07 assistant opening on every input. Qwen received the same 20,751 tokens per arm.
- [Frozen text weights](../looplab/qwen_fetch.py) came from `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. The loader verified all seven file hashes. It retained 378 BF16 tensors and 48 FP32 decay and normalization tensors. No adapters, optimization, repair turns or additional panels.
- The [sampler](../looplab/qwen_sampling.py) drew one response per task. Both arms used the same CPU-generated FP32 uniform table from seed 421, indexed by selection order and generation step. Early exits cannot shift subsequent draws. Presence costs apply once per distinct generated token ID and exclude the prompt. We applied the penalty before temperature scaling and nucleus sampling over the top 20, retaining the token that crosses 0.95. Determinism is scoped to this stack and batch grouping.
- The [grader](../looplab/qwen_thinking_grade.py) decoded the prefix at each cutoff. Exactly one `</think>` and no additional opening tag expose the answer. Only EOS or turn-end by that token, inclusive, permits a pass. A response can close thinking but cap during the answer. The unchanged [A4 evaluator](../looplab/ptc/decode_scores.py) requires both snapshots for counterfactuals and both list orders for joins. One draw per item gives 60 world checks per arm. Each replay started a fresh CPU process with separate Psychoscript VMs. No correction was applied to generated code.

### Reproduce locally

Source `c79af6423b70cdea6feb0d2c067dd3638fbfa020`, based on `4584afcbddbe529c39a2aa4f14f86ac523bae8a3`. Python 3.11.8, PyTorch 2.14.1+cu130, CUDA 13.0, NVIDIA driver 621.47, tokenizers 0.21.4, Node 26.15.1 and Psychoscript 0.21.0. Use the verified local `data/store-v1` and `checkpoints/qwen`, with Node on PATH and the locked PTC dependencies installed. On Windows, set `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `PYTHONHASHSEED=37`, `PYTHONUTF8=1`, and `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 1. The two CPU replays used Python hash seeds 37 and 59 respectively.

```powershell
python -B -m looplab.qwen_fetch --check
python -B -m looplab.qwen_thinking freeze
python -B -u -m looplab.qwen_thinking run --arm general
python -B -u -m looplab.qwen_thinking run --arm coding
$env:CUDA_VISIBLE_DEVICES = ""
python -B -m looplab.qwen_thinking grade --replay 1
$env:PYTHONHASHSEED = "59"
python -B -m looplab.qwen_thinking grade --replay 2
python -B -m looplab.qwen_thinking report
python -B -m looplab.qwen_thinking_pairs --k4 runs/a4-k4.json
$env:CUDA_VISIBLE_DEVICES = "0"
$env:PYTHONHASHSEED = "37"
python -B -m unittest discover -s tests -v
```

Freeze once in a fresh output directory. To resume, repeat the run command against the sealed journal. All batches, generated token IDs, replay receipts and K4 flags stay under ignored `runs/`. For the optional `--k4` input, map each Sprint 07 A4 K4 trial's `id` to `thinking.passed`. One mistyped ID in the supplied map was the sole unmatched negative and was aligned to the sole missing task. All 13 positive IDs matched directly. The corrected map reproduces 2, 2, 0 and 9 passes by stratum. Without the map the [pairing script](../looplab/qwen_thinking_pairs.py) returns the range permitted by those counts.

| Integrity check | SHA-256 |
| --- | --- |
| Sprint 07 A4 plan | `005132704e6bfc75fb452e7d7ca0d803f481e84e23d3df82b137a69604e1ddff` |
| Qwen tokenizer | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| Ordered tokenized prompts | `261392e9a688ff8661fb3fc1e8dcc16aa15f3c49814d677e40514ca905c0be2b` |
| A4 inference seal | `6fd299e8101a8320164af83d2ee2fc9934f0921b15d2a3aa6548d6b4bed60867` |
| K4 flags, canonical JSON | `f743de7272d65a4cb18a98d6bd81c1c89ea1fcadc4d745b06d8ef8c2ad16e4d8` |
| General journal manifest | `2d46cf2aa2a70bf78adc497ae2c09788b87b3a854e1db81a0ae75d4ccd9549d6` |
| Precise coding journal manifest | `b615973beb57de5341431321016a79d83c2a5bcd28f31479d9836237e0f075be` |
| General replay 1 = replay 2 | `6be978d0e11a71dbe120e050962ca551372c1f8208568c6e41c577deb83c396a` |
| Precise coding replay 1 = replay 2 | `0c28b409d4e9cb40b8488834f247211b03b2dcf75ab5694aae6bee17a581dcb2` |

**Both replay pairs matched byte for byte.** These hashes identify this run. Journals and replay files carry original generation timings, so fresh inference will produce different file hashes even for the same tokens.

The full suite ran 393 tests in 130.38 s, with 387 passed and six Mac Metal tests skipped. The sampling test checks 96 seeded draws against a scalar implementation. A frozen CUDA smoke check on two synthetic inputs produced identical token IDs in eager and graph mode for eight steps under each preset. The experiment used only the frozen Qwen text model on A4. No training, HATEOAS or A3 evaluation ran.
