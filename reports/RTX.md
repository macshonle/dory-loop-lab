# Dory 2.0 4B on an RTX 4090 Laptop GPU

**Static LoRA led on positions 5–64 in both pilots.** In the matched boundary checks a single prediction accounted for 64–73% of each router's total improvement on Cosmopedia and 93–97% on the FineWeb-Edu interior windows. Adding BOS nearly eliminated that first-prediction gain. The original pilot's best forced-choice score came from frozen three-pass Dory. These are small development samples.

## Handoff to the Mac session

* The RTX session trained with the original source at `e6fc409`. The additions at `mac/curve-v1` commit `c292847` worked unchanged. All six curve token and provenance hashes matched. The first 32 training rows include eight openings. The 64k and 1M streams are ready locally. **No 64k training has started.** The 32-step fits are a separate pilot. Keep the exact manifest with each local series.
* The boundary effect replicated on BF16. In 116 interior windows the pool gained 1.82432 nats on prediction one, falling to 0.00857 with BOS. Static gained 0.01748 on positions 5–64 without BOS and 0.01747 with BOS. An informative Mac follow-up would hold shape and targets fixed while comparing BOS training, first-target masking and the original training loss. Keep the unchanged pilot as a control. The RTX check used reset windows and BOS. It did not test the true preceding token or a continued prefix.
* Across all 15 fits only one distinct K2 success lost at K4 was recovered. No adapter broke a K2/K4 stable success. Three regressions are too few to choose a router. The mixed 6-bit Mac and BF16 RTX runs differ in both base precision and implementation. Pair scores within each series.
* A [local CUDA optimization](#gdp-validation-on-the-rtx) reproduced all four 32-step FineWeb-Edu fits, including every adapter and optimizer tensor. It cut combined wall time by a factor of 6.41. These repeats check the implementation and add no independent evidence about routing. Keep the Mac reference unchanged. The CUDA source remains local to the RTX machine. All quality results below come from the original PyTorch path.
* The later [Mac startup probe](https://github.com/macshonle/dory-loop-lab/blob/82dfffb5b9fdb4569abda437243d3d4932ec0947/reports/STARTUP.md) measures router gradients. The RTX boundary check measures losses at fixed weights. The startup probe still needs an independent RTX replication. Use the reference path for its paired histories and for BOS controls. Those require 65 input positions, beyond the 64 supported by this kernel. Keep the BOS and masking experiments separate from the original 64k screen.

## Environment and checks

The experiment uses the PyTorch implementation at `e6fc409c4826c3606b9d8cb151f3f4df1a018c4a` on native Windows 11 Home. One RTX 4090 Laptop GPU (compute capability 8.9, WDDM) ran one fit at a time. Initial memory was 16,048 MiB free of 16,376 MiB VRAM, 19.2 GiB available of 31.6 GiB system RAM and 614.8 GiB free on disk. Windows was on AC power with the Balanced plan. The observed GPU power ceiling was 133.13 W at setup (115 W default, 175 W maximum). Instantaneous readings sometimes exceeded that maximum even at idle, so energy estimates would be unreliable.

Driver 621.47 reported CUDA support through 13.5. The isolated Python 3.11.8 environment used PyTorch 2.14.1+cu130, CUDA 13.0, tokenizers 0.21.4, NumPy 2.4.6 and safetensors 0.8.0. A BF16 matrix product and backward pass returned the exact expected values on device 0. No driver changes, WSL, local CUDA compilation or remote model code were needed. The machine's system Python had PyTorch 2.2.1+cu121, below the project's required version. Use the virtual environment explicitly.

**CPU fixtures only.** All 33 offline tests passed. The separate tiny static and routed checks also completed two steps each. These synthetic checks contribute no model scores.

**Inputs.** All eight files in the [BF16 manifest](../looplab/checkpoint.json) passed download and offline checks at `af684721c4ab7e71eb63fb60b70146f2faae8aa5`. Both [Cosmopedia pilot](../DATA.md) arrays matched the pinned token hashes. All five [QA](../QA.md) sources, the normalized sample and the tokenized questions matched their pins. The data, environment freeze, logs, states and predictions stay local.

**Precision and capacity.** [NVIDIA's source revision](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be) and both local NetProjects shard headers agree on 4,116,202,816 BF16 values. The 774 local tensors occupy 7.67 GiB. The port restores convolution layout, freezes the base and uses FP32 for GDP state, adapter parameters, AdamW state and loss. All 11 pilot checkpoints were checked for FP32 trainables and optimizer tensors. At the sampled peaks dense training left 5.69 GiB free and batch-12 QA left 2.51 GiB. A hypothetical FP32 base alone would use 15.33 GiB and leave 0.34 GiB of the initially free memory before context and training allocations.

NVIDIA describes [Megatron-LM pretraining](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) and [Dory's mixed-depth schedule, supervised training, GRPO and depth distillation](https://research.nvidia.com/labs/nemotron/dory2.0/). The [ELR appendix](https://arxiv.org/html/2610.12582v1#A1) reports BF16 training and describes AdamW for related Koi-4B. The exact production kernel and per-operation precision choices for this release remain unverified.

## Real BF16 checks

The CUDA probe passed at K1 and K4. Maximum absolute errors against the three MLX anchors were 0.0625 and 0.1875 logits respectively. IDs 1010 and 11 tied at 14.9375 at K1. At K4 they scored 16.0 and 13.9375.

On two validation rows, frozen NLL was 1.857196 nats per target. Every smoke run passed bitwise zero-update parity and had finite positive gradient norms. Static reloaded both the update and optimizer, retained the two-step history and changed the validation loss again on step three. The resumed row shows the extra invocation alone.

| Smoke | Gradient norms | End NLL | Wall s | Peak GiB A / R / D |
|---|---|---:|---:|---:|
| Static, 2 steps | 0.375, 0.253 | 1.853746 | 33.8 | 8.07 / 8.30 / 8.57 |
| Static, resume to 3 | 0.353 | 1.854038 | 27.8 | 8.07 / 8.30 / 8.57 |
| Separate, 2 | 0.178, 0.134 | 1.853384 | 37.2 | 9.11 / 9.34 / 9.61 |
| Pool, 2 | 0.207, 0.154 | 1.856094 | 40.7 | 9.15 / 9.32 / 9.59 |

Wall times include Python startup, verification, model load, evaluation and saving. A and R are peak PyTorch allocated and reserved GiB after the trainer resets its counters following initialization. D is peak device usage from `nvidia-smi` sampled every 0.5 s throughout the process. Sampling can miss short peaks. Optimization rates exclude validation and I/O.

## Original pilot at four passes

All four fits saw the same 32 Cosmopedia openings (2,048 training targets) and all 20 validation openings (1,280 targets). Seed 421, batch one, activation checkpointing and the all-BF16 base were fixed. FP32 updates used AdamW. The frozen loss matched exactly across fits. Gain is frozen minus adapted mean loss, so positive values favor adaptation. Intervals throughout use 95% percentile limits from 20,000 paired document resamples with seed 421. They omit seed and training-sample uncertainty and have no multiplicity adjustment.

| Update | NLL all | Gain all | Gain 1–4 | Gain 5–64 | Steps/s | Targets/s | Median s/step | Wall s | GiB A / R / D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 2.29995 | — | — | — | — | — | — | — | — |
| Static rank 8 | 2.22703 | .07291 | .41019 | .05043 | .109 | 6.99 | 7.97 | 354.2 | 8.07 / 8.30 / 8.57 |
| Separate 16 × 4 | 2.26565 | .03430 | .41871 | .00867 | .105 | 6.71 | 9.20 | 371.7 | 9.11 / 9.34 / 9.61 |
| Pool 64 × 4 | 2.26551 | .03444 | .45045 | .00671 | .096 | 6.16 | 10.07 | 403.5 | 9.15 / 9.33 / 9.80 |
| Shared 16 × 4 | 2.26838 | .03157 | .38062 | .00830 | .110 | 7.04 | 8.75 | 356.0 | 8.25 / 8.44 / 8.71 |

Frozen NLL was 6.03518 on positions 1–4 and 2.05093 on 5–64. Pool narrowly led on the first four. It trailed static by 0.04372 [0.03743, 0.04968] nats per target on 5–64. Pool minus separate across all positions was −0.00014 [−0.00325, 0.00309]. This replicates the direction of the [Mac pilot](MAC.md) under changed numerics.

Static step 32 took 42.23 s during a 34.08 s gap in device sampling. Both are retained in the measured timing. The system's idle sleep timer was five minutes on AC. Later runs requested wakefulness during active work on AC without changing the Windows power plan. After the first two steps the four throughputs were 6.95, 6.68, 6.14 and 7.01 targets/s respectively.

## P37 at 16 steps

Each partial method trains 3,932,160 values and targets an estimated first-step RMS change of 0.00001 before BF16 rounding. Here rank is 128, sparse is 640 paired channels, and hybrid is rank 64 plus 320 channels. Each fit used the first 1,024 targets and the same 20 held-out openings. Dense trains 75,497,472 values once at LR 0.00001, with decay on FP32 deltas. All start from the same frozen BF16 NLL of 2.29995.

| Method, seed | NLL all | Gain all | Gain 5–64 | Steps/s | Targets/s | Wall s | GiB A / R / D |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rank 421 | 2.28786 | .01208 | .00508 | .145 | 9.31 | 175.9 | 8.34 / 8.75 / 9.02 |
| Rank 422 | 2.28651 | .01343 | .00413 | .160 | 10.22 | 158.9 | 8.34 / 8.75 / 9.02 |
| Sparse 421 | 2.29495 | .00499 | .00243 | .152 | 9.75 | 163.9 | 8.20 / 8.61 / 8.88 |
| Sparse 422 | 2.29397 | .00598 | .00397 | .154 | 9.85 | 163.2 | 8.20 / 8.61 / 8.88 |
| Hybrid 421 | 2.29318 | .00677 | .00305 | .154 | 9.88 | 160.7 | 8.34 / 8.76 / 9.03 |
| Hybrid 422 | 2.29355 | .00640 | .00196 | .154 | 9.85 | 163.0 | 8.34 / 8.76 / 9.03 |
| Dense 421 | 2.28402 | .01593 | .01128 | .157 | 10.02 | 159.3 | 9.41 / 9.72 / 9.99 |

Rank captured 80% of dense's gain overall and 41% on positions 5–64 with 5.2% of its trainable values. After averaging the two seeds within each row, sparse minus rank was +0.00727 [0.00505, 0.00949] overall and +0.00140 [−0.00044, 0.00333] after position four. The later-position comparison with sparse is inconclusive. Dense gained 0.00668 [0.00445, 0.00897] more than rank on those positions. This single-site comparison has half the routing pilot's training budget.

## Boundary check on the same targets

The [Mac follow-up](https://github.com/macshonle/dory-loop-lab/blob/c292847516ae1513df902d5b2578c11793d6b897/reports/BOUNDARY.md) motivated this post hoc check. With the original weights and adapters, the ordinary condition adds a right pad beyond scored queries. The other prepends BOS (ID 1). Each feeds 65 tokens per row at batch 10 and scores the same 64 targets. Compare within these matched shapes. The original training readout above used batch one and 64 inputs. Adding BOS changes both position and context, so this experiment cannot isolate the mechanism.

The frozen row gives NLL. Other rows give **gain** against the matching frozen condition. Share is the first prediction's fraction of total ordinary gain.

| Model | First | 2–4 | 5–64 | All | Share | BOS first | BOS 2–4 | BOS 5–64 | BOS all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 10.61138 | 4.54665 | 2.05140 | 2.30211 | — | 5.03753 | 4.34024 | 2.05073 | 2.20472 |
| Static | 1.50468 | .05033 | .05247 | .07506 | 31.3% | .03506 | .05215 | .05828 | .05763 |
| Separate | 1.53125 | .04823 | .00787 | .03356 | 71.3% | .00852 | .01871 | .00914 | .00958 |
| Pool | 1.68480 | .05252 | .00757 | .03589 | 73.4% | .01836 | .02230 | .00557 | .00655 |
| Shared | 1.36814 | .04890 | .01038 | .03340 | 64.0% | .01336 | .01679 | .01034 | .01069 |
| P37 rank, mean | .43906 | .00562 | .00326 | .01018 | 67.4% | .01642 | .00183 | .00459 | .00465 |
| P37 sparse, mean | .08186 | .00890 | .00217 | .00373 | 34.3% | .01381 | −.00385 | .00302 | .00286 |
| P37 hybrid, mean | .23932 | .01107 | .00177 | .00591 | 63.2% | .00456 | .00541 | .00182 | .00203 |
| P37 dense | .27092 | .02829 | .01085 | .01573 | 26.9% | .04738 | .01685 | .01076 | .01162 |

With BOS, pool's first-prediction gain shrank by 1.66643 [1.43676, 1.90973] nats. Its 5–64 gain changed by only 0.00201 [−0.00197, 0.00602] in the same ordinary-minus-BOS direction. Static retained the largest later-position gain under both conditions. The RTX scores here are for the original 20 openings, distinct from the Mac's interior restart sample.

## Forced-choice transfer on 384 questions

Each pass count was a separate model call with its own conditioning. The sample contains 96 questions per task. All configurations used length-sorted batches of 12 and the same candidate letter readout. Entries under K2 and K4 are corrections / losses relative to that frozen budget. Recovered counts the three K2 successes lost at K4. All counts were independently checked against local predictions by task and in aggregate.

| Configuration | Correct | vs K2 | vs K4 | Recovered |
|---|---:|---:|---:|---:|
| Frozen K1 | 310 | 6 / 29 | 6 / 32 | 2 |
| Frozen K2 | 333 | 0 / 0 | 3 / 6 | 3 |
| Frozen K3 | 339 | 6 / 0 | 3 / 0 | 3 |
| Frozen K4 | 336 | 6 / 3 | 0 / 0 | 0 |
| Static K4 | 337 | 6 / 2 | 1 / 0 | 1 |
| Separate K4 | 337 | 6 / 2 | 1 / 0 | 1 |
| Pool K4 | 338 | 7 / 2 | 2 / 0 | 1 |
| Shared K4 | 337 | 7 / 3 | 1 / 0 | 0 |
| P37 rank 421, hybrid 422 | 337 each | 6 / 2 | 1 / 0 | 1 |
| P37 hybrid 421 | 337 | 7 / 3 | 1 / 0 | 0 |
| P37 rank 422, sparse 421 and 422, dense 421 | 338 each | 7 / 2 | 2 / 0 | 1 |
| FineWeb-Edu static and shared K4 | 337 each | 6 / 2 | 1 / 0 | 1 |
| FineWeb-Edu separate K4 | 337 | 7 / 3 | 1 / 0 | 0 |
| FineWeb-Edu pool K4 | 336 | 6 / 3 | 0 / 0 | 0 |

K4 lost three K2 successes on ARC-Challenge. Every adapter that recovered one recovered the same item. All retained the 330 answers correct at both K2 and K4. On Cosmopedia, pool fixed one more question than static. On FineWeb-Edu, it fixed one fewer. Three opportunities for recovery give little evidence of a routing advantage. This repeated sample measures restricted answer letters and cannot establish general reasoning or noninferiority.

Full QA took 1,151.5 s for the original pilots and 587.2 s for the FineWeb-Edu pilots, including the four frozen baselines each time. All 1,536 frozen predictions matched across the two evaluations. Both peaked at 10.85 / 12.90 / 13.16 GiB A / R / D. The eight-item timing sample (batch eight, 44.9 s) was excluded. The Cosmopedia boundary check took 77.5 s and peaked at 9.09 / 9.42 / 9.68 GiB. A preliminary routing-only boundary pass matched exactly.

## Screened stream

The [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) sample by Lozhkov, Ben Allal, von Werra and Wolf (2024, ODC-By 1.0) was streamed from revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` in an isolated CPU environment. All token and provenance checks passed again offline. The new screen removed 24 overlapping candidates. There are 122 openings in the first 1,000 training windows (64k targets), 2,007 in all 15,625 (1M) and 12 in 128 validation windows. The exclusion covers only the selected QA sample and cannot rule out paraphrases or pretraining overlap.

**These are fresh 32-step pilots, with 2,048 targets per fit.** The first 32 training windows contained eight openings. The four seed-421 models saw the same prefix. Frozen NLL was 3.38443 across all 128 validation windows. This cohort is separate from Cosmopedia. The longer budgets describe prepared data only.

| Method | NLL all | Gain all | Gain 5–64 | Opening 1–4 | Opening 5–64 | Interior 1–4 | Interior 5–64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static | 3.34015 | .04428 | .01719 | .39221 | .01833 | .45659 | .01707 |
| Separate | 3.35850 | .02593 | .00078 | .34422 | .00265 | .40940 | .00058 |
| Pool | 3.35547 | .02896 | .00045 | .39827 | .00222 | .46267 | .00027 |
| Shared | 3.35839 | .02604 | .00191 | .32711 | .00194 | .39437 | .00191 |

On the 116 interior rows, shared was the strongest router on positions 5–64. Static beat it by 0.01517 [0.01352, 0.01691] nats per target. Each router improved early predictions even when the window started inside a document. All four intervals for the difference in early advantage between openings and interiors included zero. Twelve openings give limited power to distinguish the groups.

**Matched boundary check on interior windows.** The same 128-row validation split was scored twice at batch 16 and grouped afterward. Here are the 116 interior rows alone. As before, the frozen row gives NLL, and the fitted rows show gains. The first share uses the unrounded ordinary total.

| Model | First | 2–4 | 5–64 | All | Share | BOS first | BOS 2–4 | BOS 5–64 | BOS all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 13.52442 | 4.76863 | 3.17410 | 3.41057 | — | 7.19576 | 4.88568 | 3.18901 | 3.33115 |
| Static | 1.77384 | .01016 | .01748 | .04458 | 62.2% | .02449 | .01833 | .01747 | .01762 |
| Separate | 1.63748 | .00095 | .00205 | .02756 | 92.9% | .00270 | .00495 | .00127 | .00146 |
| Pool | 1.82432 | .00172 | .00095 | .02948 | 96.7% | .00857 | .00117 | .00054 | .00070 |
| Shared | 1.53370 | .00190 | .00184 | .02578 | 93.0% | −.00013 | .00506 | .00143 | .00158 |

Pool's first-prediction gain shrank by 1.81575 [1.65394, 1.98109] with BOS. Static retained essentially the same 5–64 gain in both conditions. These are gains against each condition's own frozen loss. BOS also changed the absolute frozen loss. Both conditions still start without the preceding document history. The check took 169.3 s and peaked at 9.74 / 10.40 / 10.66 GiB.

## Speed and next decision

| Stream pilot | Steps/s | Targets/s | After 2 steps, targets/s | Wall s | GiB A / R / D | Estimated 64k hours |
|---|---:|---:|---:|---:|---:|---:|
| Static | .121 | 7.72 | 7.72 | 586.5 | 8.07 / 8.30 / 8.57 | 2.52 |
| Separate | .112 | 7.15 | 7.14 | 631.0 | 9.11 / 9.34 / 9.61 | 2.73 |
| Pool | .110 | 7.04 | 7.02 | 633.2 | 9.15 / 9.33 / 9.60 | 2.77 |
| Shared | .115 | 7.39 | 7.43 | 598.3 | 8.25 / 8.44 / 8.71 | 2.61 |

The 64k estimate takes 1,000 warm steps plus 2.5 times the pilot's non-optimization time to approximate five full validations instead of two. It scales setup and I/O with evaluation, a rough approximation. Allow about 10.6 hours per four-arm seed or 32 hours for seeds 421–423, plus QA and boundary checks. All four 32-step summaries were archived before any extension.

A separate profile measured three warmed K4 hidden-state forwards per original adapter at batch one, 64 tokens. Each output matched its uninstrumented reference exactly. Median wall times in table order were 955, 1,005, 1,130 and 1,043 ms. CUDA event spans across the 56 GDP calls summed to 887, 853, 870 and 889 ms. The 42 intervention calls including the two flanks took 23, 107, 202 and 106 ms. These include ordinary FFN work and dispatch. Stream intervals include launch gaps. This profile excludes backward and cannot separate pure kernel time from Python stalls.

Keep static as the control. The routers have yet to justify scaling on later-token loss or QA retention. Test BOS training or first-target masking only in a fresh comparison. Hold out independent sources before drawing conclusions about transfer.

## GDP validation on the RTX

The [Megatron training code](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/ssm/gated_delta_product.py) calls cuDNN or Flash Linear Attention. [cuDNN GDP](https://docs.nvidia.com/cudnn/operations/LinearAttention) requires SM100, SM103 or SM107. This laptop is SM89. [FLA GDP](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_product/chunk.py) rejects FP32 queries and its [chunked forward pass](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_product/chunk_fwd.py) changes arithmetic order. Neither was used for these measurements.

On top of the unmodified reference at `e6fc409`, a local CUDA kernel runs each state row in one warp. It keeps the serial FP32 decay and three updates per token, matches the reduction order and disables multiply-add contraction. The backward pass recomputes the three updates from the saved state at each token. This adds runtime compilation through PyTorch's private `torch.cuda._compile_kernel` API on native Windows. The base weights remain BF16.

| Mode | Steps/s | Targets/s | Wall s | Speedup with validation | GiB A / R / D | Estimated 64k minutes |
|---|---:|---:|---:|---:|---:|---:|
| Static | 1.876 | 120.07 | 61.9 | 9.48× | 8.31 / 8.44 / 8.71 | 10.5 |
| Separate | .939 | 60.12 | 93.6 | 6.74× | 9.35 / 9.47 / 9.74 | 19.9 |
| Pool | .560 | 35.85 | 132.6 | 4.78× | 9.39 / 9.47 / 9.74 | 32.8 |
| Shared | .936 | 59.90 | 93.7 | 6.38× | 8.49 / 8.58 / 8.85 | 20.1 |

Each mode used fresh output, seed 421, 32 steps, batch one, checkpointing, 64 targets per window and all 128 validation rows before and after training. Wall time fell from 2,449.1 to 381.8 seconds across the four processes. The lowest sampled free memory was 5.93 GiB. Applying the same projection as above gives about **4.2 hours for all four modes and three seeds** at 64k targets per fit, excluding QA and boundary checks. Sustained clock speeds and routing loads may change. No 64k fit was run.

The isolated recurrence matched output and all five input gradients bit for bit. Three real steps per mode matched full logits, clipped gradients, adapter weights and AdamW moments bit for bit. In the 32-step fits, all saved adapter and optimizer tensors matched byte for byte. Loss traces, routing statistics and per-row validation values matched exactly. A separate two-step static fit resumed to step three also matched. These checks cover the tested environment and inputs. Repeat them after changing hardware or software. Use fresh directories for a longer matched series and keep the same backend across all arms. The trainer saves the CUDA source hashes under `hardware.gdp_cuda` and checks them on resume.

These commands require the local CUDA files on the RTX machine and the reference fits from the reproduction steps below. They are included to identify the runs. The documentation commits contain no kernel code.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest discover -s tests -v
& $py -m looplab.check_gdp --steps 3
foreach ($m in "static","separate","pool","shared") {
    $out = "runs/gdp-curve-$m-421"
    & $py -m looplab.train_gdp --mode $m --data data/curve-v1 --steps 32 --eval-every 250 --checkpoint --seed 421 --batch 1 --out $out
    & $py -m looplab.check_gdp --saved "runs/curve-$m-421" $out
}
```

## Reproduction on Windows

Run from the repository root in PowerShell with fresh output paths. The [official Windows CUDA wheel](https://pytorch.org/get-started/previous-versions/) is installed inside the environment. The fetcher may also run in a separate downloader environment while the wheel installs.

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force runs
& $py -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
& $py -m pip install -r requirements.txt pyarrow
& $py -m pip freeze | Set-Content -Encoding utf8 runs/pip-freeze.txt
& $py -m unittest discover -s tests -v
foreach ($m in "static","separate") {
    & $py -m looplab.train --tiny --mode $m --steps 2 --checkpoint --out "runs/test-$m"
}
& $py -m looplab.compare runs/test-static runs/test-separate
& $py -m looplab.fetch
& $py -m looplab.fetch --check
& $py -m looplab.data pilot --model checkpoints/dory --out data/pilot
& $py -m looplab.questions --model checkpoints/dory --out data/qa --fetch
& $py -m looplab.probe
```

After a successful probe, use the same batch, data, seed and activation checkpointing throughout the routing comparison. The commands below reproduce the fits. For timing, each module ran via Python's `runpy` in a fresh process so the CUDA counters could also be read at exit.

```powershell
$common = @("--data","data/pilot","--batch","1","--checkpoint")
$smoke = @("--valid-windows","2","--seed","421")
& $py -m looplab.train @common @smoke --mode static --steps 2 --out runs/smoke
& $py -m looplab.train @common @smoke --mode static --steps 3 --out runs/smoke --resume
foreach ($m in "separate","pool") {
    & $py -m looplab.train @common @smoke --mode $m --steps 2 --out "runs/smoke-$m"
}
$routing = @("runs/static","runs/separate","runs/pool","runs/shared")
foreach ($m in "static","separate","pool","shared") {
    & $py -m looplab.train @common --mode $m --steps 32 --seed 421 --out "runs/$m"
}
& $py -m looplab.compare @routing
& $py -m looplab.qa --batch 8 --runs @routing --per-task 2 --out runs/qa-timing.json
$single = @()
foreach ($seed in 421,422) {
    foreach ($m in "rank","sparse","hybrid") {
        $single += "runs/$m-$seed"
        & $py -m looplab.train @common --mode $m --steps 16 --site 37 --rank 128 --match-rms --seed $seed --out "runs/$m-$seed"
    }
}
& $py -m looplab.train @common --mode dense --steps 16 --site 37 --seed 421 --out runs/dense-421
$single += "runs/dense-421"
& $py -m looplab.compare @single
$fits = $routing + $single
& $py -m looplab.qa --batch 12 --runs @fits --out runs/qa.json
```

The [Mac additions](https://github.com/macshonle/dory-loop-lab/commit/c292847516ae1513df902d5b2578c11793d6b897) were isolated in a second worktree. They add files only. All 10 new CPU tests passed. The following commands use that tree and the same training interpreter. The data build alone uses an isolated CPU environment. Build only once and retain the exact local manifest for resume.

```powershell
git fetch origin mac/curve-v1
git worktree add --detach runs/curve-src c292847516ae1513df902d5b2578c11793d6b897
Push-Location runs/curve-src
$trainPy = "../../.venv/Scripts/python.exe"
& $trainPy -m unittest tests.test_boundary tests.test_curve tests.test_positions -v
uv run --no-project --isolated --python 3.11 --with-requirements requirements-curve.txt python -m looplab.curve --model ../../checkpoints/dory --out ../../data/curve-v1
& $trainPy -m looplab.curve --check --out ../../data/curve-v1
$paths = $fits | ForEach-Object { "../../$_" }
& $trainPy -m looplab.boundary --model ../../checkpoints/dory --data ../../data/pilot --batch 10 --runs @paths --out ../boundary.json
Pop-Location

$curves = @()
foreach ($m in "static","separate","pool","shared") {
    $curves += "runs/curve-$m-421"
    & $py -m looplab.train --mode $m --data data/curve-v1 --steps 32 --eval-every 250 --checkpoint --seed 421 --batch 1 --out "runs/curve-$m-421"
}
& $py -m looplab.compare @curves
Push-Location runs/curve-src
$paths = $curves | ForEach-Object { "../../$_" }
& $trainPy -m looplab.positions --data ../../data/curve-v1 @paths
& $trainPy -m looplab.boundary --model ../../checkpoints/dory --data ../../data/curve-v1 --batch 16 --runs @paths --out ../curve-boundary.json
Pop-Location
& $py -m looplab.qa --batch 12 --runs @curves --out runs/curve-qa.json
```
