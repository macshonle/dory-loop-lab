# Razer update 01 · What changed at 64k?

**Keep static LoRA as the default. Finish the existing comparison and test the training recipe before extending to 1M.** The separate router nearly caught up on later predictions, but most of its last 16k of relative progress came from static getting worse. Static took about half the time. The result leaves room for a different outcome on mixed tasks or with attention adapters.

**Cutoff, 27 December 2026 at 19:01 UTC.** Ten of twelve fits finished. Static and separate have all three seeds. Pool and shared have seeds 421 and 422. Pool 423 was running and shared 423 was queued. We left the queue unchanged. This is the original FFN-only, no-BOS experiment. It does not test the Mac's C and D attention updates, mixed tasks or meta-training.

## What the RTX measured

The [primary comparison](PROTOCOL.md#1-does-routing-help-beyond-the-first-few-tokens) uses mean validation negative log likelihood on predictions 5–64. Lower is better. Each row averages the same 128 windows over seeds 421–423. We retained all input context. Positive gaps favor static.

| Training targets | Static rank 8 | Separate 16 × rank 4, top two | Separate minus static, nats |
|---:|---:|---:|---:|
| Frozen | 3.15004 | 3.15004 | 0 |
| 16,000 | 3.00046 | 3.02143 | +0.02097 |
| 32,000 | 2.97593 | 2.98354 | +0.00761 |
| 48,000 | 2.96169 | 2.96512 | +0.00343 |
| 64,000 | 2.96622 | 2.96547 | −0.00076 |

**The sign change is fragile.** From 48k to 64k, static loss rose by 0.00453 on average and worsened in all three seeds. Separate loss rose by 0.00034 on average. At 64k the individual gaps were +0.00002, −0.00273 and +0.00043. Separate won on 61 of 128 windows after averaging seeds. On the 116 interior windows its mean gap was −0.00029. All windows still start with a reset. Neither a persistent crossover nor its cause is established.

| 64k endpoint | Seeds | NLL all | NLL 1–4 | NLL 5–64 | Gap to paired static on 5–64 [95%] |
|---|---|---:|---:|---:|---:|
| Frozen K4 | Same scores throughout | 3.38443 | 6.90031 | 3.15004 | — |
| Static | 421–423 | 3.12020 | 5.42976 | 2.96622 | — |
| Separate | 421–423 | 3.11708 | 5.39138 | 2.96547 | −0.00076 [−0.00469, +0.00315] |
| Pool, 64 experts | 421–422 | 3.12198 | 5.38646 | 2.97101 | +0.00480 [−0.00056, +0.01021] |
| Shared, 16 experts | 421–422 | 3.11553 | 5.39144 | 2.96380 | −0.00241 [−0.00638, +0.00152] |

For each contrast, subtract static on the same window and seed, average over the available paired seeds, then resample the 128 window means together. The intervals use 20,000 percentile bootstrap draws with NumPy `default_rng(421)`. They cover window sampling only. The seeds share one training order and development set. The trainer saves aggregate curves and overwrites the endpoint, so these intervals apply only to 64k.

Separate's all-position advantage is 0.00311 nats. Its advantage on the first four predictions is 0.03838. Weighting by 4/64, **77% of the overall edge comes from the first four**. We cannot isolate prediction one from these summaries. Shared is the most interesting follow-up among the incomplete arms. Its two gaps were −0.00217 and −0.00265. No current mean clears the original 0.005-nat screen, and separate wins only one seed. We have no 64k QA, BOS or 33–64 scores yet. The [earlier QA results](RTX.md) apply only to short fits.

## What sped up and what still costs time

**Measured against the original PyTorch implementation.** In warmed K4 forwards the 56 GDP calls occupied 853–889 ms of 955–1,130 ms, including launch gaps. The optional CUDA path gives each state row to one warp. It keeps FP32 state, decay and three sequential updates per token, matches the reduction order and disables multiply-add contraction. Forward saves one incoming state per token. Backward recomputes the three updates. The original trainer and backbone remain intact.

The four seed-421 32-step fits with two full validations took **2,449.1 s before and 381.8 s after**, a 6.41× wall speedup. By mode it was 9.48× static, 6.74× separate, 4.78× pool and 6.38× shared. No extra CUDA toolkit installation or WSL was needed. Runtime compilation uses a private PyTorch API, `torch.cuda._compile_kernel`.

* Isolated FP32 outputs and all five input gradients matched bitwise. Three full BF16 steps per mode matched logits, clipped gradients, trainables and AdamW moments bitwise. At 32 steps all saved adapter and optimizer tensors matched byte for byte. Loss traces, routing statistics and validation scores agreed exactly. A two-step smoke resumed to step three matched. All 40 tests passed.
* Every completed 64k fit passed the initial K4 logit check and reproduced the frozen validation scores. The four seed-421 traces matched the corresponding 32-step pilots through step 32, excluding timing. There is no full 1,000-step unfused comparison. Recheck on any new device, software stack or shape.
* Two implementation attempts exposed rounding differences. Combining key-gradient terms before reduction changes the sum. Vectorizing decay gradients over time changed the reduction tree on small heads. We kept the two key reductions separate and use per-token decay reductions for small heads. A zero-gate fixture also caught signed zero. [Megatron](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/ssm/gated_delta_product.py) offers no verified drop-in here. [cuDNN GDP](https://docs.nvidia.com/cudnn/operations/LinearAttention) excludes SM89. [FLA GDP](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_product/chunk.py) rejects FP32 queries and changes operation order. These are compatibility findings. We did not benchmark those backends.

**Measured 64k cost per fit.** Rates divide total completed work by total optimization time. Wall minutes are means including startup, validation, saves and exit. Memory columns are maxima across completed fits for PyTorch allocated, reserved and total device use sampled at 0.5 s. Sampling can miss peaks.

| Mode | Fits | Steps/s | Targets/s | Wall min | Wall targets/s | Peak GiB allocated / reserved / device |
|---|---:|---:|---:|---:|---:|---:|
| Static | 3 | 1.898 | 121.5 | 10.3 | 103.3 | 8.31 / 8.44 / 8.71 |
| Separate | 3 | 0.948 | 60.7 | 19.9 | 53.6 | 9.35 / 9.47 / 9.74 |
| Pool | 2 | 0.592 | 37.9 | 31.4 | 34.0 | 9.39 / 9.47 / 9.75 |
| Shared | 2 | 0.948 | 60.7 | 19.9 | 53.5 | 8.49 / 8.58 / 8.85 |

The smallest sampled headroom was 5.92 GiB. Separate and pool both train 80,609,280 values. Pool costs 58% more wall time. In [the dispatcher](../looplab/updates.py), `counts.tolist()` synchronizes with the host, then Python loops over nonempty experts. On the final training window of seeds 421–422, across 40 FFN visits per fit, pool used 42.7 experts per visit versus 15.2 for separate. Of nonempty groups, 57.5% versus 17.0% had only one or two assignments. This snapshot motivates profiling dispatch. It cannot establish long-run collapse or assign the entire time difference to Python.

**Engineering hypothesis.** First time sorting, synchronization, expert products, backward and optimizer separately. Try grouping equal-size expert products and keeping routing metadata on device. Padding every expert to the largest load in its visit would process 6.68× the actual pooled rows on the sampled window. Preserve token order, both nonlinear paths, BF16 rounding and checkpoint recomputation. Check gradients, losses, assignments and optimizer state again. Any change in numerics starts a fresh comparison.

## Feasibility estimates

**Measured** time summed across ten completed processes was 3.22 hours, including 2.72 hours for the first two full four-mode sweeps. **Projected** time for the twelve is 4.08 hours at the observed per-mode means. The [reference pilot](RTX.md#speed-and-next-decision) projected about 32 hours. Only the short 6.41× comparison above has paired timings for both backends.

| Mode | 1M training only, hours | 1M with validation, hours | 10M days | 100M days | 1B days |
|---|---:|---:|---:|---:|---:|
| Static | 2.29 | 2.62 | 1.09 | 10.9 | 109 |
| Separate | 4.58 | 5.07 | 2.11 | 21.1 | 211 |
| Pool | 7.33 | 8.02 | 3.34 | 33.4 | 334 |
| Shared | 4.58 | 5.08 | 2.12 | 21.2 | 212 |

These are **one fit, one GPU** estimates from scratch. Multiply measured 64k optimization time by 15.625 for 15,625 steps. Multiply remaining wall time by 64/5 for frozen validation, 62 periodic evaluations and the final evaluation. This also scales one-time startup, so it may overstate fixed costs. Multiply that 1M total linearly for the larger columns. A static/separate pair across three seeds at 1M costs about 23 hours from scratch or roughly 21.6 additional hours from 64k. All twelve at 1M cost about 62 hours from scratch.

Budget here means more independent 64-target windows, with the same activation shapes. A longer context, different balance or dispatch, extra attention adapters, tuning, QA and data preparation need fresh timings. Only the nested 1M stream is prepared. Beyond 1M the table illustrates the cost of keeping this exact loop running continuously. No larger corpus or distributed speedup is assumed. A 10M pilot needs a replicated benefit on fresh data first.

## What Review 02 changes

1. **Keep D as the attention control.** In the [Mac study](ATTENTION.md), attention helped the routed FFNs 0.00337 nats more, yet C still trailed D by 0.01302 on 5–64. These are different contrasts. The FFN-only RTX gap changed markedly after 16k, so extrapolating the 32-step C/D ranking would be risky. The extra 1,966,080 attention parameters also buy exactly 64 FFN rank units at 30,720 values per unit. A useful placement control is rank 10 at six FFN sites and rank 9 at four, repeated over all four visits. That matches D's 11,796,480 values. Preselect sites and rotate the allocation in a sensitivity check. D64 answers a different question about matching C's stored expert factors.
2. **Separate router startup from long-run learning.** The [Mac probe](STARTUP.md) measured a 4.05–57.04× balance/task gradient norm ratio on steps 2–8. Norms alone give neither direction nor the AdamW update. The fixed-weight first/rest median fell from 1.520 to 0.112 with BOS. BOS also changes position and recurrent history. Calling either intervention a fix assumes its outcome. Here the global preclip norm exceeded one on 97.9% of static and 89.9% of separate steps in the final quarter, versus 48.5% and 2.7% in the first. Those norms combine all trainables and the routed penalty. They cannot diagnose the router. Test matched learning-rate schedules and another stream order before attributing the late reversal to specialization or overfitting.
3. **Keep the few-shot claim narrow.** The [independent review](EXTERNAL-REVIEW-02.md) rightly questions the task mix. The [Mac response](RESPONSE-02.md) also refutes the near-interpolation premise with 44–56% relative residual and nonzero feature gradients. The [eight-label gain](REVIEW-02.md) fell from 9.24 to 0.87 points without color mapping and reversed at 64 labels across all families. Loss of relational information remains a hypothesis. A new field order at fixed rule, then a new rule at matched overlap, would separate layout dependence from rule transfer. Compare literal fields, ridge, a converged linear head and matched in-context examples. Defer further two-step expert sweeps.

## Priorities and division of work

| Priority | Razer | Mac in parallel |
|---|---|---|
| 1. Finish the reference | Archive every 64k endpoint. Compare equal budgets, opening/interior, 1 vs 2–4 vs 5–64 and 33–64. Score QA flips against frozen K2 and K4, including recovered losses and newly broken stable answers. Keep each depth independently conditioned. | Keep A–D on the same MLX stack. Run short C/D pairs for original history, BOS and first-target masking separately. Add a four-target mask as sensitivity. Keep context and report processed and supervised counts. Score both histories. |
| 2. Isolate causes | Profile expert dispatch. Port the history diagnostic to the optimized path only after 65-input parity. Compare penalty 0.01, zero and past-load selection bias at fixed history. Log task/balance alignment, actual updates, cumulative loads, top-two support and expert-output similarity. | Test D8, D64 and the FFN-only placement control with equal tuning effort. Vary rank scaling and factor learning rates separately. Supply aggregate effect sizes, throughput and a locked recipe. |
| 3. Test a new claim | Replicate the most informative static/routed pair on the RTX at 16k and 64k after implementing attention hooks. Include frozen random routing. Reserve a fresh source for confirmation. | Freeze a licensed prose, math, code and tool mixture, domain weights, exclusions and held-out sources. Share a versioned generator and hashes. Separately check field-order transfer and a query-first multi-hop benchmark at native K1, K2 and K4 on Dory 2.0. |

Selection bias should affect selection only, stay fixed through checkpoint recomputation, update once per training batch, persist across resume and freeze at evaluation. Orthogonal factors alone leave the first router task gradient zero when all experts have identical outputs. Nonzero expert starts need a separate initialization control. Two equally weighted experts can yield maximal support while always choosing the same pair.

**Where CUDA helps.** Repeated full-model training and multi-backward probes through GDP are the best targets. Cached P33 to P35 adaptation contains no GDP. The current fused trainer supports first-order, batch-one, checkpointed 64-input K4 fits. BOS comparisons require 65 positions and masking of the extra position in load statistics. Use the reference path until that works. Attention updates require new intervention hooks. Before routing GDP, try the native gate alone and a learned initial state separately. The current kernel starts at zero and lacks an initial-state gradient. Test reset, continuation, memory traffic and zero-state parity before timing that proposal.

**Decision rule.** Preserve the original FineWeb-Edu threshold of 0.005 nats on average and wins on at least two of three seeds. Flag a mean QA deficit greater than four of 384 answers against either static or frozen. Keep shared provisional until seed 423.

For a new mixture, predeclare the reviewer's stricter 0.01-nat target against tuned D64 in at least two seeds, a paired retention check at each depth and domain-level limits before looking. A one-percentage-point margin is fewer than four answers on 384 questions. Passing the small QA screen alone cannot establish noninferiority. A K4 adapter scored against frozen K2 is also insufficient to claim adapted K2 retention. Specify how to map the adapters to native K2 and test it directly. Do not advance on a domain picked after seeing its curve.

## Reproduction and provenance

* Mac research snapshot `921803f`, including [review brief](REVIEW-02.md), [external note](EXTERNAL-REVIEW-02.md) and [response](RESPONSE-02.md). The RTX used the [curve-v1 recipe](BOUNDARY.md) and position analysis from `c292847`, reference trainer `e6fc409` and the [BF16 pilot report](RTX.md) at `a189ca1`. The status of the kernel in that report predates this validation.
* Local Razer commits `91a1211` (parity notes), `4f3c63a` (CUDA) and `7acc510` (parity tests and frozen training source). This branch carries only the report. The commands using `train_gdp` and `check_gdp` require the Razer source. The standard trainer remains available as `looplab.train` for reference fits in distinct directories.
* Native Windows 11, RTX 4090 Laptop GPU, 16,376 MiB, driver 621.47, Python 3.11.8, PyTorch 2.14.1+cu130, CUDA 13.0. Original unquantized BF16 base at pinned revision `af684721c4ab7e71eb63fb60b70146f2faae8aa5`. FP32 adapter parameters, recurrence, loss and AdamW state. All six content checks passed. Preserve the exact local manifest for resume. The Razer manifest SHA-256 is `601dec52a1756a0304e2eba1f02a179469725ac4e972dc2eafb2cb83edec8c94`.
* Fresh directories, one fit at a time, K4, 1,000 steps of 64 targets, all 128 validation rows at initialization and every 250 steps. AdamW learning rate 0.0001, betas (0.9, 0.95), epsilon 1e−8, decay 0.1, global clipping at 1, routed penalty 0.01. Use identical rows for every fit. Example for one arm follows. Repeat in order static, separate, pool, shared for each seed 421–423. Preserve each summary before any continuation.

```sh
python -m looplab.curve --check --out data/curve-v1
python -m unittest discover -s tests -v
python -m looplab.check_gdp --steps 3
python -m looplab.train_gdp --mode static --data data/curve-v1 --steps 1000 --eval-every 250 --checkpoint --seed 421 --batch 1 --out runs/gdp-64k/static-421
python -m looplab.compare runs/gdp-64k/static-421 runs/gdp-64k/separate-421
python -m looplab.positions --data data/curve-v1 runs/gdp-64k/static-421 runs/gdp-64k/separate-421
```

Use the Mac tree for `curve` and `positions`. For the 32-step parity check, run both trainers at 32 steps with the same options and separate output folders, then run `python -m looplab.check_gdp --saved REFERENCE FUSED`. The queue logs wall time in fresh processes and checks the source hashes, manifest, frozen scores, evaluation steps and finite positive gradient norms before archiving.
