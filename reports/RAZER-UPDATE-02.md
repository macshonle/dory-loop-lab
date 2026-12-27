# Razer update 02 · What happened after 48k?

**Shared overtook static because its validation loss rose less.** Both got worse after 48k in all three seeds. Lower constant learning rates stopped the rebound for static at seed 421, but cost more than they saved by 64k. Static had the highest mean QA score among the four original arms.

**Per-pass routers are worth retesting.** At 64k, `pass_router` had the lowest mean loss on positions 5–64. It beat static by 0.003437 nats per target across three seeds, short of the [proposed 0.005 threshold](PROTOCOL.md#which-model-advances-to-1m). Replaying routes was faster and lost to shared on all three seeds. These are development results on the original FineWeb-Edu recipe. **No 1M runs have started.** We are holding for the Mac's Sprint 01 merge.

## The original four arms

All 12 fits in the [original screen](RAZER-UPDATE-01.md) finished. These are K4 validation losses on predictions 5–64 of the same 128 FineWeb-Edu windows. Nats per target, lower is better. The frozen BF16 baseline was 3.150039. Every fit trained on predictions 1–64 with no BOS and a constant learning rate of 0.0001.

| Arm | Seed | 16k | 32k | 48k | 64k |
|---|---:|---:|---:|---:|---:|
| Static | 421 | 3.000927 | 2.975365 | 2.961419 | 2.966230 |
| Static | 422 | 3.000264 | 2.976216 | 2.961945 | 2.966193 |
| Static | 423 | 3.000190 | 2.976211 | 2.961709 | 2.966250 |
| **Static** | **Mean** | **3.000460** | **2.975931** | **2.961691** | **2.966224** |
| Separate | 421 | 3.019945 | 2.983450 | 2.965920 | 2.966251 |
| Separate | 422 | 3.022440 | 2.983326 | 2.964137 | 2.963467 |
| Separate | 423 | 3.021914 | 2.983843 | 2.965310 | 2.966677 |
| **Separate** | **Mean** | **3.021433** | **2.983540** | **2.965122** | **2.965465** |
| Shared | 421 | 3.014536 | 2.979914 | 2.962104 | 2.964055 |
| Shared | 422 | 3.012322 | 2.978239 | 2.962947 | 2.963545 |
| Shared | 423 | 3.014341 | 2.980028 | 2.963903 | 2.964730 |
| **Shared** | **Mean** | **3.013733** | **2.979394** | **2.962985** | **2.964110** |
| Pool | 421 | 3.026879 | 2.986441 | 2.970709 | 2.972033 |
| Pool | 422 | 3.026779 | 2.987480 | 2.970132 | 2.969990 |
| Pool | 423 | 3.026743 | 2.985456 | 2.968398 | 2.968041 |
| **Pool** | **Mean** | **3.026801** | **2.986459** | **2.969746** | **2.970021** |

**Shared also got worse in all three seeds.** From 48k to 64k, mean loss rose by 0.001125 for shared and 0.004533 for static. Shared went from trailing by 0.001294 to leading by 0.002114. That relative reversal does not demonstrate sustained improvement. Static at 48k still had the lowest mean among the original four at any measured budget. Selecting a stopping point on these same windows is exploratory.

| 64k arm | All | 1–4 | 5–64 | Paired difference from static on 5–64 [95%] | Seeds ahead |
|---|---:|---:|---:|---:|---:|
| Frozen K4 | 3.384431 | 6.900310 | 3.150039 | — | — |
| Static | 3.120196 | 5.429763 | 2.966224 | Reference | — |
| Separate | 3.117085 | 5.391383 | 2.965465 | −0.000759 [−0.004690, +0.003151] | 1/3 |
| Shared | 3.115818 | 5.391442 | 2.964110 | −0.002114 [−0.006080, +0.001852] | 3/3 |
| Pool | 3.121000 | 5.385671 | 2.970021 | +0.003797 [−0.001432, +0.009112] | 0/3 |

Shared beat static on 68 of 128 windows after averaging seeds. The 5–64 gap was −0.001241 [−0.005503, +0.002971] on 116 interior windows and −0.010555 [−0.019256, −0.001621] on 12 openings. Openings contributed about 47% of the aggregate edge despite making up 9% of the sample. This small subgroup deserves confirmation. All windows reset model state, including those starting inside a document.

## How much of the difference comes from the first prediction?

We rescored all 12 endpoints and frozen K4 with [the Mac boundary test](BOUNDARY.md). Both conditions used batch 16, 65 inputs and the same 64 targets. The ordinary condition adds a trailing pad beyond the scored positions. The other prepends BOS (ID 1). Compare within this table. The batch-one training readouts above use 64 inputs and have slightly different rounding. Each entry is mean NLL over 128 windows and the available three seeds.

| History | Model | 1 | 2–4 | 5–64 | All |
|---|---|---:|---:|---:|---:|
| Ordinary | Frozen | 13.58718 | 4.72863 | 3.15028 | 3.38734 |
| Ordinary | Static | 8.34490 | 4.45811 | 2.96599 | 3.11998 |
| Ordinary | Separate | 8.19956 | 4.45365 | 2.96495 | 3.11653 |
| Ordinary | Shared | 8.20208 | 4.45244 | 2.96413 | 3.11573 |
| Ordinary | Pool | 8.16629 | 4.45720 | 2.97025 | 3.12114 |
| BOS | Frozen | 7.13649 | 4.83062 | 3.16615 | 3.30621 |
| BOS | Static | 6.48855 | 4.51815 | 2.97397 | 3.10126 |
| BOS | Separate | 6.45194 | 4.51462 | 2.97262 | 3.09927 |
| BOS | Shared | 6.45490 | 4.51566 | 2.97251 | 3.09926 |
| BOS | Pool | 6.42359 | 4.52085 | 2.97741 | 3.10361 |

Prediction one accounts for 30.6–31.8% of each model's ordinary gain over frozen, calculated as the first gain divided by 64 times the all-position gain. It accounts for about 53% of shared's smaller advantage over static. For shared minus static, BOS moved the first gap from −0.142825 to −0.033647, a shift of +0.109178 [0.053355, 0.165193]. On 5–64 the shift was only +0.000405 [−0.001375, +0.002162]. Separate showed the same pattern with shifts of +0.108728 and −0.000309.

On the 116 interior windows, shared's first-prediction gain over frozen fell from 5.38478 to 0.60442 with BOS. Its 5–64 gap to static was −0.00105 without BOS and −0.00056 with it. The marker changed the predecessor, recurrent state and position. These scores cannot predict the effect of training with BOS or restoring actual document history.

## QA retention on the original 12 endpoints

**Static led on mean accuracy.** All 12 adapted models beat the best frozen score here. The [384 forced-choice items](../QA.md) include 96 each from ARC-Easy, ARC-Challenge, BoolQ and PIQA. We ran frozen K1, K2, K3 and K4 independently, scoring 310, 333, 339 and 336. The frozen predictions matched the earlier RTX pilot exactly. Adapters were evaluated at K4 only. These comparisons cannot establish retention when running an adapted model at K2.

| Arm | Correct, seeds 421 / 422 / 423 | Mean / 384 | ARC-Easy | ARC-Challenge | BoolQ | PIQA | Accuracy change vs frozen K4, points [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| Frozen K2 | — | 333 | 87 | 89 | 83 | 74 | — |
| Frozen K3 | — | 339 | 88 | 89 | 86 | 76 | — |
| Frozen K4 | — | 336 | 88 | 86 | 86 | 76 | — |
| Static | 346 / 348 / 348 | 347.33 | 91.00 | 85.67 | 90.00 | 80.67 | +2.95 [+0.69, +5.30] |
| Separate | 344 / 345 / 343 | 344.00 | 90.00 | 86.67 | 90.67 | 76.67 | +2.08 [+0.17, +4.08] |
| Shared | 346 / 345 / 340 | 343.67 | 89.33 | 86.33 | 90.33 | 77.67 | +2.00 [+0.09, +3.99] |
| Pool | 346 / 347 / 347 | 346.67 | 89.67 | 88.33 | 90.00 | 78.67 | +2.78 [+0.69, +4.95] |

Frozen K4 corrected six K2 mistakes and lost three K2 successes. We call those three eligible for recovery. Another 330 were correct at both depths. The table gives counts in seed order. Each pair is corrections / losses against the indicated frozen baseline. The last two columns count recovered eligible items and newly missed stable items.

| Arm | Seed | vs K2 | vs K4 | Recovered / 3 | Broken / 330 |
|---|---:|---:|---:|---:|---:|
| Static | 421 | 21 / 8 | 16 / 6 | 1 | 6 |
| Static | 422 | 22 / 7 | 17 / 5 | 1 | 5 |
| Static | 423 | 21 / 6 | 16 / 4 | 1 | 4 |
| Separate | 421 | 17 / 6 | 13 / 5 | 1 | 4 |
| Separate | 422 | 16 / 4 | 13 / 4 | 1 | 2 |
| Separate | 423 | 14 / 4 | 11 / 4 | 1 | 2 |
| Shared | 421 | 18 / 5 | 14 / 4 | 2 | 4 |
| Shared | 422 | 18 / 6 | 14 / 5 | 2 | 5 |
| Shared | 423 | 13 / 6 | 9 / 5 | 1 | 4 |
| Pool | 421 | 18 / 5 | 15 / 5 | 2 | 4 |
| Pool | 422 | 19 / 5 | 15 / 4 | 1 | 3 |
| Pool | 423 | 19 / 5 | 15 / 4 | 2 | 4 |

Across the 12 fits, two of the three eligible items were recovered at least once, and eight distinct stable items were missed at least once. Three eligible items are too few to rank rescue ability. No mean deficit exceeded the [protocol](PROTOCOL.md#which-model-advances-to-1m) warning threshold of four answers relative to static or frozen K4. Shared trailed static by 3.67 questions on average, or −0.95 percentage points [−2.69, +0.78]. Most of the net difference was on PIQA. The range allows a deficit larger than one percentage point, so a claim of equivalent retention would be premature.

## Lower constant learning rates

**Both lower rates eliminated the late rebound. Neither beat the original static fit or shared at 64k.** We used seed 421 throughout this check. The comparison to shared uses its matching seed, whose endpoint was 2.964055. The three-seed mean of 2.964110 gives the same ordering. All figures below concern positions 5–64.

| Arm, constant LR | 16k | 32k | 48k | 64k | 64k minus 48k | Paired gap to shared at 64k [95%] | Wall min |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shared 1e-4 | 3.014536 | 2.979914 | 2.962104 | 2.964055 | +0.001951 | Reference | 20.04 |
| Static 1e-4 | 3.000927 | 2.975365 | 2.961419 | 2.966230 | +0.004811 | +0.002175 [−0.001855, +0.006266] | 10.54 |
| Static 5e-5 | 3.029236 | 2.991295 | 2.973579 | 2.970392 | −0.003186 | +0.006337 [+0.002834, +0.009843] | 10.46 |
| Static 3e-5 | 3.062815 | 3.012388 | 2.990165 | 2.981368 | −0.008797 | +0.017312 [+0.013072, +0.021638] | 11.16 |

At 64k the lower rates cost 0.004162 and 0.015137 nats relative to static at 1e-4. Both started slower. The two fresh fits took 21.62 minutes total and each peaked at 8.31 GiB allocated, 8.44 GiB reserved and 8.71 GiB sampled device usage. The result motivates testing a faster start with late decay in Sprint 01. This single-seed check cannot establish that a cosine schedule will help.

## Shared-bank ablations

All three routed designs here share one bank of 16 rank-4 experts per physical FFN. Every token uses two experts. The original `shared` also shares a router, calling it again on each pass. `pass_router` gives each pass its own router. `replay` reuses the first pass's choices **and mixture weights** for all four passes. It accrues one balancing penalty per site instead of four. Gradients from later passes can flow back through the original mixture. This tests the package of changes associated with reuse.

**Matched 64k endpoints.** Compare arms within each seed. All use the same stream and LR of 1e-4. Wall time includes startup, parity checks inside the trainer, frozen and periodic validation, saves and exit. Device peaks are sampled with `nvidia-smi` every 0.5 seconds and can miss short spikes.

| Arm | Seed | 5–64 | 1–4 | All | Wall s | Peak device MiB |
|---|---:|---:|---:|---:|---:|---:|
| Static | 421 | 2.966230 | 5.428657 | 3.120132 | 632.4 | 8,918 |
| Shared | 421 | 2.964055 | 5.391857 | 3.115793 | 1,202.1 | 9,066 |
| `pass_router` | 421 | 2.964687 | 5.399505 | 3.116863 | 1,270.6 | 9,084 |
| `replay` | 421 | 2.965926 | 5.395025 | 3.117745 | 768.4 | 12,998 |
| Static | 422 | 2.966193 | 5.428142 | 3.120065 | 615.3 | 8,918 |
| Shared | 422 | 2.963545 | 5.391027 | 3.115262 | 1,190.8 | 9,066 |
| `pass_router` | 422 | 2.962444 | 5.394664 | 3.114458 | 1,274.4 | 9,084 |
| `replay` | 422 | 2.966738 | 5.392554 | 3.118352 | 779.4 | 13,022 |
| Static | 423 | 2.966250 | 5.432490 | 3.120390 | 610.6 | 8,918 |
| Shared | 423 | 2.964730 | 5.391443 | 3.116400 | 1,328.6 | 9,066 |
| `pass_router` | 423 | 2.961232 | 5.396340 | 3.113426 | 1,270.7 | 9,086 |
| `replay` | 423 | 2.965808 | 5.389999 | 3.117320 | 761.1 | 13,004 |

| Mean over seeds | 16k 5–64 | 32k 5–64 | 48k 5–64 | 64k 5–64 | 64k 1–4 | 64k all |
|---|---:|---:|---:|---:|---:|---:|
| Static | 3.000460 | 2.975931 | 2.961691 | 2.966224 | 5.429763 | 3.120196 |
| Shared | 3.013733 | 2.979394 | 2.962985 | 2.964110 | 5.391442 | 3.115818 |
| `pass_router` | 3.013272 | 2.979619 | 2.962013 | **2.962788** | 5.396836 | 3.114916 |
| `replay` | 3.021111 | 2.983561 | 2.966949 | 2.966158 | 5.392526 | 3.117806 |

Negative differences favor the first arm. Wins count seeds with lower loss on positions 5–64. The 95% intervals resample windows, holding the three seeds fixed.

| First minus second | 5–64 [95%] | Wins | 1–4 [95%] |
|---|---:|---:|---:|
| Shared − static | −0.002114 [−0.006080, +0.001852] | 3/3 | −0.038321 [−0.054891, −0.021865] |
| `pass_router` − static | −0.003437 [−0.006874, −0.000040] | 3/3 | −0.032927 [−0.047204, −0.018462] |
| `replay` − static | −0.000067 [−0.004579, +0.004410] | 2/3 | −0.037236 [−0.055099, −0.019287] |
| `pass_router` − shared | −0.001323 [−0.002876, +0.000216] | 2/3 | +0.005394 [−0.001375, +0.012198] |
| `replay` − shared | +0.002048 [+0.000522, +0.003568] | 0/3 | +0.001084 [−0.004593, +0.006841] |
| `replay` − `pass_router` | +0.003370 [+0.001241, +0.005478] | 0/3 | −0.004310 [−0.012730, +0.004251] |

Per-pass routers beat static on 70 of 128 windows after averaging seeds. Their margin against shared varied substantially by seed (+0.000631, −0.001101, −0.003498). On the 116 interior windows, the gap to shared was −0.001552 [−0.003197, +0.000075]. Replay trailed shared there by +0.002363 [+0.000802, +0.003945]. Route reuse looks costly on later predictions, while the extra benefit of a different router for each pass remains uncertain.

On the final training window, the fractions of selected expert IDs also selected on pass one were 53.5%, 47.1% and 48.8% on passes two through four for shared. With separate routers these fell to 16.1%, 15.5% and 14.9%. Replay retained 100% by construction. This snapshot averages ten sites and three seeds. It cannot show whether switching experts caused the loss difference.

### Measured cost of the 64k fits

Throughput divides total steps or targets by total optimization seconds, excluding validation. Wall minutes are means across the three seeds. Memory figures are maxima over seeds in GiB. The first two memory figures come from PyTorch and the third covers the device.

| Arm | Trainable values | Steps/s | Targets/s | Wall min | Peak allocated / reserved / device GiB |
|---|---:|---:|---:|---:|---:|
| Static | 9,830,400 | 1.898 | 121.49 | 10.32 | 8.31 / 8.44 / 8.71 |
| Separate | 80,609,280 | 0.948 | 60.69 | 19.90 | 9.35 / 9.47 / 9.74 |
| Shared | 20,152,320 | 0.914 | 58.49 | 20.67 | 8.49 / 8.58 / 8.85 |
| Pool | 80,609,280 | 0.580 | 37.10 | 32.03 | 9.39 / 9.47 / 9.94 |
| `pass_router` | 21,626,880 | 0.891 | 57.03 | 21.20 | 8.51 / 8.60 / 8.87 |
| `replay` | 20,152,320 | 1.616 | 103.40 | 12.83 | 12.29 / 12.45 / 12.72 |

Replay fit on all seeds, leaving at least 2.96 GiB free at sampled times. Its mean wall time was 38% lower than shared's, at a cost of 3.86 GiB more peak device memory. Only replay ran without activation checkpointing, so that speed difference includes avoided recomputation. Per-pass routers added 1,474,560 parameters to shared and averaged 31 seconds more per fit. Shared used exactly one quarter of separate's trainable parameters but took slightly longer.

**Recommendation for Sprint 01.** Keep static as the reference. No original routed arm cleared the proposed FineWeb-Edu threshold. The exploratory per-pass arm also fell short. After the merge, verify 65-input CUDA parity and the target mask, then repeat the matched 64k static, shared and per-pass comparison with cosine decay, BOS and masking, bias balancing for routed arms and `mix-v1`. Track QA and split validation by source and document position. Keep that study separate from the present series. If the goal is to isolate the runtime benefit of reuse, first time shared without checkpointing at a small budget.

## Methods and reproduction

**Comparisons.** Compute one paired difference per window and seed. Average matched seeds within window, then bootstrap 128 whole windows with replacement, or the indicated subset. For QA, resample within each of four tasks and keep paired responses together. We used 20,000 percentile draws with NumPy `default_rng(421)`. Intervals cover sampling of the reused development windows or questions only. They omit uncertainty about initialization, training order, data selection and multiple comparisons. All seeds saw identical rows. Earlier checkpoints retain means, so paired window intervals apply to 64k only. Small differences in the last decimal reflect rounding after subtraction.

**Hardware and provenance.** Windows 11, one RTX 4090 Laptop GPU with 16,376 MiB, driver 621.47, Python 3.11.8, PyTorch 2.14.1+cu130, CUDA 13.0. The original series and LR checks used [7acc510](https://github.com/macshonle/dory-loop-lab/commit/7acc5100947f0fbfaea4c02b78196dcc12fa7627), including the CUDA GDP implementation from `4f3c63a`. [Boundary scoring and positions](BOUNDARY.md) used `c292847`. The original trainer, backbone and updates have identical hashes across those trees. Use these sources to load these checkpoints. The [Sprint 01 controls](https://github.com/macshonle/dory-loop-lab/blob/10a00cec0e7349f901943fb7071d820c1ba17e09/reports/RECIPES.md) were kept separate.

All fits use the same unquantized BF16 checkpoint, FP32 recurrence, adapter and optimizer state, and the [verified curve-v1 prefix](BOUNDARY.md#build-the-development-stream). The exact local manifest SHA-256 is `601dec52a1756a0304e2eba1f02a179469725ac4e972dc2eafb2cb83edec8c94`. Fresh runs, one GPU job at a time, K4, batch one, 1,000 steps, 64 targets per window. AdamW betas (0.9, 0.95), epsilon 1e−8, decay 0.1, global norm clip 1, routed penalty coefficient 0.01. We checked the initial frozen scores and zero-update parity. Each endpoint kept a checkpoint and an archived summary. We also checked the original checkpoint hashes against both scoring outputs and recomputed aggregates and QA flips from the local records.

**Scoring and LR check.** Use the original 12 directories in seed order 421, 422, 423 and within each seed static, separate, pool, shared. The following PowerShell example assumes paths relative to the repository root. Use the boundary module from `c292847` for the first command and the QA and training modules from `7acc510` thereafter. Use fresh output names. No training took place during scoring.

```powershell
$fits = foreach ($s in 421,422,423) {
    foreach ($m in 'static','separate','pool','shared') { "runs/gdp-64k/$m-$s" }
}
python -m looplab.boundary --data data/curve-v1 --batch 16 --runs @fits --out runs/followup02/boundary.json
python -m looplab.qa --questions data/qa/questions.jsonl --batch 12 --runs @fits --out runs/followup02/qa.json
foreach ($lr in '5e-5','3e-5') {
    python -m looplab.train_gdp --mode static --data data/curve-v1 --steps 1000 --eval-every 250 --batch 1 --seed 421 --checkpoint --lr $lr --out "runs/followup02/static-421-$lr"
}
```

Both scorers used the reference path. Boundary scoring took 6.99 minutes and peaked at 10.66 GiB sampled device memory. QA took 21.50 minutes and peaked at 13.67 GiB. The QA and BOS findings cover only the original 12 endpoints.

**Ablation launcher.** The two modes already exist in `updates.py`. Only the mode and checkpoint guard in a separate copy of `looplab/train_gdp.py` needed widening for training. Replace the original four-mode check inside `check_args` with the following block. The resulting launcher SHA-256 is `78c0237036ac00766d9575eee11279510ab6a9cd221a74c32d2a43889568599a` with LF endings. The CUDA kernels, recurrence wrapper, optimizer, model and update code are unchanged.

```python
    if args.mode == "replay":
        if args.checkpoint:
            raise ValueError("Replay requires an uncheckpointed forward")
    elif not args.checkpoint or args.mode not in ("static", "separate", "pool", "shared", "pass_router"):
        raise ValueError("Unsupported GDP mode or checkpoint flag")
```

Before fitting, we extended the local `check_gdp` mode list and used `checkpoint=update.mode != "replay"` for both sides of the comparison. For unfused replay verification alone, PyTorch saved-tensor hooks copied FP32 states of shape (1, 96, 32, 64) to host memory and back without casting. The actual replay fits used no offload. Both modes matched the reference over two full steps at seed 421, including bytewise logits, clipped gradients, trained weights and AdamW moments, identical routes, losses and gradient norms, and identical validation on two rows. The checks took 90 seconds combined. These are short parity checks. We did not train unfused replicas to 64k.

```powershell
foreach ($s in 421,422,423) {
    python -m looplab.train_gdp --mode replay --data data/curve-v1 --steps 1000 --eval-every 250 --batch 1 --seed $s --lr 1e-4 --out "runs/followup02/replay-$s"
    python -m looplab.train_gdp --mode pass_router --data data/curve-v1 --steps 1000 --eval-every 250 --batch 1 --seed $s --lr 1e-4 --checkpoint --out "runs/followup02/pass_router-$s"
}
```
