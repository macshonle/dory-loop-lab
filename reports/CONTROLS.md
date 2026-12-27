# Milestone 3 · What changed after 32 updates

**The strongest short-run effect came from learning the GDP starting state.** With the original, unmarked input, S0 reached 3.05051 nats on positions 5–64, compared with 3.12249 for static D and 3.15029 frozen. Its advantage over D was 0.07198 nats [0.06439, 0.07987]. On positions 33–64 it retained an advantage of 0.05852 [0.04876, 0.06918]. With BOS added at evaluation the later-position advantage over D was 0.07580 on 5–64. S0 also changed the first prediction substantially. This is evidence to replicate on separate text, longer contexts and tasks before interpreting it as an increase in reasoning ability.

* Static D led routed C on positions 5–64 across all three matched training histories. With BOS in training and evaluation the gap was 0.01811 nats. With the first four losses masked and unmarked evaluation it was 0.01361. Both differences favored D across the paired intervals.
* Training with BOS helped later tokens in both scoring contexts. D improved by 0.01170 on 5–64 with BOS evaluation, compared with unmarked D evaluated with BOS. Removing BOS at evaluation cost the BOS-trained D roughly 2.52 nats at position 1 relative to unmarked D on the same inputs. Masking reduced the incentive to learn the boundary but gave no later-token advantage here.
* With equal parameter count on the unmarked task, allocating some capacity to attention improved 5–64 by 0.00469 [0.00349, 0.00588] over FFN-only placement. The gate-only update improved 5–64 by 0.00633 over frozen and trailed D by 0.02147.

The isolated milestone tree passed 87 CPU tests, and all four opt-in Metal tests passed separately. All seven runs passed the two zero-change checks, first-gradient and reload tests. All 48 native gate tensors and 11 S0 states received nonzero gradients. A fresh S0 evaluation reproduced both histories on the first eight documents exactly. Differentiable and native prefill logits agreed exactly on those batches. Single-row rechecks of rows 0 and 7 differed from the batched mean loss per row by at most 0.00454 nats. Keep batch shape fixed.

## Cost on this Mac

| Fit | Training s | Steps/s | Supervised targets/s | MLX peak GiB |
| --- | ---: | ---: | ---: | ---: |
| C-bos | 197.75 | 0.16 | 10.36 | 10.66 |
| D-bos | 75.47 | 0.42 | 27.14 | 9.44 |
| C-mask4 | 66.01 | 0.48 | 29.09 | 10.62 |
| D-mask4 | 56.83 | 0.56 | 33.78 | 9.47 |
| placement | 53.43 | 0.60 | 38.33 | 9.24 |
| gate | 32.61 | 0.98 | 62.80 | 8.84 |
| s0 | 32.33 | 0.99 | 63.34 | 8.81 |

Times exclude loading, initial checks and validation. Other work on the machine varied. In particular, do not attribute the large C timing difference to BOS. Peaks are MLX allocator measurements through training.

## What changed in training

Starting tree `acfa8c92745a3c6251d6152b570d65633321c224`. We ran seven new short fits on the [Mac pilot](ATTENTION.md) setup. All used K4, seed 421 and the same first 32 windows of [curve-v1](../DATA.md). AdamW used a constant 0.0001 rate, β₁ 0.9, β₂ 0.95, ε 1e-8, decay 0.1 and global gradient norm clipping at 1. Each step processed one window. The base checkpoint was BF16, revision `af684721c4ab7e71eb63fb60b70146f2faae8aa5`. Trainable parameters and optimizer state were FP32.

| Arm | Trainable scalars | Intervention |
| --- | ---: | --- |
| C | 82,575,360 | Separate banks of 16 rank-4 experts per FFN visit, top two per token, auxiliary coefficient 0.01, plus static rank-8 attention |
| D | 11,796,480 | Static rank-8 FFN and attention per visit |
| placement | 11,796,480 | Static FFN only, rank 9 at P18, P23, P30 and P35 and rank 10 at P16, P21, P25, P28, P32 and P37 on every pass |
| gate | 1,579,008 | Only the original adapter_gate weight and bias at P15–38. Recompute the gate with each pass's conditioning code and cast back to the native dtype. No added deployed parameters |
| s0 | 2,162,688 | One learned, zero-initialized FP32 GDP state per recurrent GDP site. Each of four visits and each row starts afresh from the same site parameter. Convolution state starts empty |

The two attention arms update Q, K, V and O at P20, P27 and P34. The placement comparison holds total parameter count fixed. It also changes ranks and initial factors, and does not match latency. C versus D changes both routing and capacity. The gate and initial-state probes use the same optimizer as LoRA with no arm-specific tuning.

`-bos` prepends token 1, drops its logit and removes its assignment and probability from the auxiliary averages. It keeps all 2,048 targets. `-mask4` preserves the unmarked input and omits the first four losses, leaving 1,920 supervised targets. Routing still sees that context. The three architectural controls use unmarked training and all 2,048 targets. Losses below cover every prediction, including those masked in training.

We used the archived frozen, C and D evaluations after verifying hashes, reloading weights for C and D and reproducing all 512 losses in the first batch per history and arm exactly. The harness checks zero-change logits on one training window against both native inference and differentiable prefill, first-step gradients and an exact save/reload round trip for each new fit. The [Metal tests](../tests/test_mac_s0.py) include gradients of nonzero initial states against the reference recurrence. The [history tests](../tests/test_mac_history.py) check prediction alignment and routing.

## Reproduction

Use MLX 0.32.5 and mlx-lm 0.32.2 on Apple silicon with the reviewed MLX module as in [Milestone 1](POINTERS.md). These runs use the [short MLX driver](../looplab/mac_controls.py). The Razer uses the separate PyTorch trainer. Keep comparisons within a numerical backend.

```sh
python -m unittest discover -s tests -v
DORY_TEST_METAL=1 DORY_MLX_DIR=../dory2/bf16 python -B -m unittest tests.test_mac_s0 tests.test_mac_history -v
python -B -u -m looplab.mac_controls --model ../dory2/bf16 --lock ../atlas/.metal.lock --reference ../dory2/loop_moe/attention --bos C D
python -B -u -m looplab.mac_controls --model ../dory2/bf16 --lock ../atlas/.metal.lock --mask-first 4 C D
python -B -u -m looplab.mac_controls --model ../dory2/bf16 --lock ../atlas/.metal.lock placement gate s0
python -B -m looplab.mac_summary --out runs/sprint-03
```

On a clean machine without the original archives, omit `--reference` and its path. Obtain fresh reference evaluations with `python -B -u -m looplab.mac_controls --model ../dory2/bf16 frozen C D` in the same output directory. The lock path can be omitted for the default repository lock.

## Validation

Each evaluation uses the same 128 distinct development documents, 64 targets per document, batch eight, input length 65. Original evaluation pads on the right after the last scored position. BOS evaluation adds token 1 on the left. Read each training contrast within a fixed evaluation history. Positions 33–64 are a subset of 5–64.

Mean NLL in nats per prediction. Lower is better. Suffixes describe training.
Positive differences favor the second arm. Paired 95% percentile intervals
use 20,000 draws of 128 windows with seed 421. They cover
window sampling only, with no adjustment for multiple comparisons.

### Original evaluation

| Training arm | 1 | 2–4 | 5–64 | 33–64 | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| frozen | 13.39030 | 4.73057 | 3.15029 | 2.88622 | 3.38436 |
| C | 11.14488 | 4.71397 | 3.13551 | 2.87355 | 3.33464 |
| D | 10.84422 | 4.70681 | 3.12249 | 2.86139 | 3.31741 |
| C-bos | 13.36627 | 4.71015 | 3.13232 | 2.87065 | 3.36618 |
| D-bos | 13.36490 | 4.69557 | 3.11474 | 2.85414 | 3.34900 |
| C-mask4 | 13.38456 | 4.71965 | 3.13779 | 2.87495 | 3.37204 |
| D-mask4 | 13.37353 | 4.71184 | 3.12418 | 2.86239 | 3.35874 |
| placement | 11.07973 | 4.71550 | 3.12718 | 2.86460 | 3.32589 |
| gate | 11.47896 | 4.72268 | 3.14396 | 2.88027 | 3.34820 |
| s0 | 8.70829 | 4.53753 | 3.05051 | 2.80287 | 3.20862 |

| Difference [95% interval] | 1 | 2–4 | 5–64 | 33–64 | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| C − D | +0.30066 [+0.25856, +0.34280] | +0.00716 [+0.00301, +0.01126] | +0.01302 [+0.01136, +0.01471] | +0.01217 [+0.00982, +0.01464] | +0.01724 [+0.01550, +0.01901] |
| C-bos − D-bos | +0.00137 [-0.03605, +0.03889] | +0.01459 [+0.00988, +0.01947] | +0.01758 [+0.01556, +0.01969] | +0.01651 [+0.01384, +0.01943] | +0.01718 [+0.01513, +0.01929] |
| C-mask4 − D-mask4 | +0.01103 [-0.02359, +0.04798] | +0.00781 [+0.00289, +0.01261] | +0.01361 [+0.01200, +0.01527] | +0.01256 [+0.01018, +0.01505] | +0.01330 [+0.01163, +0.01498] |
| C-bos − C | +2.22139 [+2.04144, +2.39522] | -0.00382 [-0.00859, +0.00091] | -0.00319 [-0.00446, -0.00196] | -0.00291 [-0.00472, -0.00119] | +0.03154 [+0.02827, +0.03476] |
| C-mask4 − C | +2.23968 [+2.06027, +2.41163] | +0.00568 [+0.00165, +0.00970] | +0.00228 [+0.00120, +0.00338] | +0.00139 [-0.00013, +0.00297] | +0.03740 [+0.03437, +0.04026] |
| D-bos − D | +2.52068 [+2.32705, +2.70715] | -0.01125 [-0.01616, -0.00630] | -0.00775 [-0.00954, -0.00596] | -0.00725 [-0.00980, -0.00483] | +0.03159 [+0.02790, +0.03519] |
| D-mask4 − D | +2.52931 [+2.33092, +2.71922] | +0.00502 [+0.00073, +0.00929] | +0.00169 [+0.00060, +0.00276] | +0.00100 [-0.00047, +0.00249] | +0.04134 [+0.03807, +0.04454] |
| placement − D | +0.23551 [+0.20142, +0.26979] | +0.00869 [+0.00471, +0.01266] | +0.00469 [+0.00349, +0.00588] | +0.00322 [+0.00163, +0.00484] | +0.00849 [+0.00718, +0.00975] |
| placement − frozen | -2.31057 [-2.48894, -2.12519] | -0.01507 [-0.02049, -0.00989] | -0.02310 [-0.02544, -0.02087] | -0.02161 [-0.02490, -0.01849] | -0.05847 [-0.06188, -0.05500] |
| gate − D | +0.63474 [+0.54287, +0.72692] | +0.01587 [+0.01031, +0.02151] | +0.02147 [+0.01919, +0.02381] | +0.01889 [+0.01566, +0.02238] | +0.03079 [+0.02816, +0.03350] |
| gate − frozen | -1.91134 [-2.07340, -1.74877] | -0.00789 [-0.01264, -0.00308] | -0.00633 [-0.00766, -0.00497] | -0.00595 [-0.00772, -0.00418] | -0.03617 [-0.03887, -0.03345] |
| s0 − D | -2.13593 [-2.47402, -1.77606] | -0.16928 [-0.21863, -0.12215] | -0.07198 [-0.07987, -0.06439] | -0.05852 [-0.06918, -0.04876] | -0.10879 [-0.11784, -0.09986] |
| s0 − frozen | -4.68201 [-5.15937, -4.17627] | -0.19304 [-0.24656, -0.14200] | -0.09977 [-0.10990, -0.08995] | -0.08335 [-0.09751, -0.07054] | -0.17574 [-0.18761, -0.16388] |


### BOS evaluation

| Training arm | 1 | 2–4 | 5–64 | 33–64 | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| frozen | 7.15408 | 4.83203 | 3.16741 | 2.89636 | 3.30773 |
| C | 7.11769 | 4.81305 | 3.15169 | 2.88316 | 3.29153 |
| D | 7.09692 | 4.80148 | 3.13739 | 2.87004 | 3.27727 |
| C-bos | 7.05240 | 4.79023 | 3.14380 | 2.87761 | 3.28205 |
| D-bos | 7.02951 | 4.76919 | 3.12569 | 2.86160 | 3.26373 |
| C-mask4 | 7.12746 | 4.82062 | 3.15365 | 2.88397 | 3.29388 |
| D-mask4 | 7.11860 | 4.80712 | 3.13971 | 2.87145 | 3.28004 |
| placement | 7.12364 | 4.81200 | 3.14385 | 2.87495 | 3.28422 |
| gate | 7.14367 | 4.82926 | 3.16135 | 2.89049 | 3.30175 |
| s0 | 6.70423 | 4.61842 | 3.06159 | 2.81017 | 3.19149 |

| Difference [95% interval] | 1 | 2–4 | 5–64 | 33–64 | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| C − D | +0.02077 [+0.01313, +0.02856] | +0.01157 [+0.00689, +0.01641] | +0.01430 [+0.01272, +0.01588] | +0.01312 [+0.01099, +0.01536] | +0.01427 [+0.01278, +0.01576] |
| C-bos − D-bos | +0.02289 [+0.01414, +0.03170] | +0.02104 [+0.01541, +0.02679] | +0.01811 [+0.01621, +0.02003] | +0.01601 [+0.01333, +0.01880] | +0.01832 [+0.01657, +0.02008] |
| C-mask4 − D-mask4 | +0.00886 [+0.00111, +0.01649] | +0.01350 [+0.00849, +0.01863] | +0.01394 [+0.01244, +0.01545] | +0.01252 [+0.01032, +0.01471] | +0.01384 [+0.01244, +0.01525] |
| C-bos − C | -0.06529 [-0.08270, -0.04841] | -0.02282 [-0.02908, -0.01672] | -0.00789 [-0.00908, -0.00669] | -0.00554 [-0.00732, -0.00383] | -0.00948 [-0.01064, -0.00831] |
| C-mask4 − C | +0.00977 [+0.00142, +0.01815] | +0.00756 [+0.00349, +0.01164] | +0.00196 [+0.00095, +0.00298] | +0.00081 [-0.00050, +0.00210] | +0.00234 [+0.00137, +0.00333] |
| D-bos − D | -0.06741 [-0.08537, -0.05007] | -0.03229 [-0.03966, -0.02499] | -0.01170 [-0.01363, -0.00983] | -0.00844 [-0.01122, -0.00583] | -0.01354 [-0.01541, -0.01174] |
| D-mask4 − D | +0.02168 [+0.01408, +0.02956] | +0.00563 [+0.00177, +0.00970] | +0.00231 [+0.00129, +0.00332] | +0.00141 [+0.00018, +0.00268] | +0.00277 [+0.00182, +0.00372] |
| placement − D | +0.02673 [+0.01779, +0.03589] | +0.01052 [+0.00607, +0.01500] | +0.00645 [+0.00518, +0.00771] | +0.00491 [+0.00328, +0.00654] | +0.00696 [+0.00578, +0.00814] |
| placement − frozen | -0.03044 [-0.03847, -0.02248] | -0.02003 [-0.02646, -0.01381] | -0.02357 [-0.02591, -0.02127] | -0.02141 [-0.02458, -0.01840] | -0.02351 [-0.02563, -0.02142] |
| gate − D | +0.04675 [+0.03506, +0.05836] | +0.02778 [+0.02062, +0.03517] | +0.02395 [+0.02164, +0.02633] | +0.02045 [+0.01733, +0.02368] | +0.02449 [+0.02240, +0.02664] |
| gate − frozen | -0.01042 [-0.01856, -0.00261] | -0.00277 [-0.00739, +0.00187] | -0.00607 [-0.00732, -0.00485] | -0.00587 [-0.00763, -0.00413] | -0.00598 [-0.00718, -0.00482] |
| s0 − D | -0.39268 [-0.51606, -0.27099] | -0.18306 [-0.23705, -0.13006] | -0.07580 [-0.08343, -0.06824] | -0.05987 [-0.06986, -0.05032] | -0.08578 [-0.09298, -0.07861] |
| s0 − frozen | -0.44985 [-0.58065, -0.32026] | -0.21361 [-0.27344, -0.15498] | -0.10582 [-0.11564, -0.09618] | -0.08619 [-0.09939, -0.07360] | -0.11625 [-0.12515, -0.10744] |
