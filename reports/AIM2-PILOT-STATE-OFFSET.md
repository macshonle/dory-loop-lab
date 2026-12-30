# Aim 2, Pilot 1 · State-offset tuning on Dory and Qwen

**Stage A only.** The readout offset improved short-text loss over Frozen on all three systems. **S0 beat the equally sized offset on all three.** The best evidence for an offset is as a second parameter set on Dory, particularly after short-context training. That gain depended on the task and came with retention costs on program fits.

| Question | Measured result | Interpretation |
| --- | --- | --- |
| Does the offset replace S0? | Offset minus S0 on positions 5–64 was +0.01119 nats on Dory K4, +0.00554 on K1 and +0.00703 on Qwen. All three paired intervals exclude zero. | Keep S0 as the primary state baseline. Qwen's lowest tested rate still won. |
| Does its benefit fade less? | In contiguous K4 training the offset lost 0.02170 fewer nats of benefit by 257–512. It began 0.02424 behind S0 and ended 0.00254 behind. | A flatter curve can come from a weaker start. None of the four conditions showed a clear late advantage of the standalone offset over S0. |
| Does it complement S0 or LoRA? | K4 S0 + offset reached 79/80 on LOGIC-V2, up from 71, but PTC fell from 48 to 39 of 172. K4 offset + LoRA failed all 40 joins in both seeds. | The gains depend on the evaluation. No tested Dory program offset cleared the text gate. |
| Does it avoid Qwen's high-rate instability? | At 1e-4, masked program tuning raised bare 512-label loss by 3.60179 nats and lost every A1 program. At 3e-6, drift was +0.02469 and A1 was 84/84. | The lower rate passed the specified screen. LOGIC-V2 and pointer margins still declined. |

Jump to [short text](#a1--short-text-and-rate-sensitivity), [persistence](#a2--persistence-through-512-and-beyond), [the full rate ladder](#how-much-execution-did-the-retention-ladder-cost), [K4](#dory-k4), [Qwen](#qwen35-4b), [K1](#dory-k1), [runtime](#runtime-and-verification) or [reproduction](#reproduction). Expand the tables under each model for exact paired tests and failure counts.

## Notation and controls

**O** means `S_offset`, **SO** is S0 + O, **D** is rank-8 LoRA, **OD** is O + D and **J** is Joint (S0 + D). Dory uses visit-specific FFN and attention LoRA. Qwen uses all 32 MLPs. K1 is an independent one-pass Dory forward and fit with its own pass conditioning. It uses only the first visit's LoRA parameters. The stage names A1–A3 below refer to this pilot. The **A1 /84** column refers to the supplied-record program control.

| Backbone | State sites × heads × key × value | S0 or O | D | SO | J or OD |
| --- | --- | ---: | ---: | ---: | ---: |
| Dory K4 | 11 × 96 × 64 × 32 | 2,162,688 | 11,796,480 | 4,325,376 | 13,959,168 |
| Dory K1 | 11 × 96 × 64 × 32 | 2,162,688 | 2,949,120 | 4,325,376 | 5,111,808 |
| Qwen3.5-4B | 24 × 32 × 128 × 128 | 12,582,912 | 9,043,968 | 25,165,824 | 21,626,880 |

The intervention follows the state-offset idea of [Kang et al. (2025)](https://aclanthology.org/2025.acl-short.36/). Each zero-initialized FP32 offset has S0's storage order `[head, value, key]`. Dory shares all 11 across visits. Immediately after the fused read, the implementation computes `readout + q @ offset.transpose(-2, -1)` in FP32 before the output cast and gate. It passes the identical query tensor to both reads. Dory uses RMS normalization with epsilon 1e-6/64, BF16 rounding, division by 64 and expansion from 8 to 96 heads. Qwen uses its normalized 32-head query scaled by 1/√128. The offset never enters the recurrent write or carried cache directly. It adds a matrix-vector product per token per site per visit. Later hidden activations can still change. All CUDA kernels are unchanged.

### Mandatory preflight

Both real-weight gates completed before the first sweep. Frozen and zero-offset logits matched bitwise at K4, K1 and on bare Qwen. A one-token identity transition with zero writes tested the S0 layout independently. The asymmetric sparse check was exact. Dense products can differ in their reduction order.

| Gate | Dory K4 and K1 | Qwen |
| --- | ---: | ---: |
| Max absolute dense identity error | 5.96e-8 | 4.47e-8 |
| FP64 directional finite-difference error, query | 8.03e-10 | 9.61e-11 |
| FP64 directional finite-difference error, O | 1.81e-11 | 3.03e-10 |
| Nonzero offset gradients on each step | 11/11 per depth | 24/24 |
| Two-step fused vs explicit recurrence | SO, OD exact per depth | O, SO, OD exact |

The finite differences test the extra read. Full-model parity used the first two curve windows and a third-window readout, including fingerprints of logits, raw and clipped gradients, parameters and both AdamW moments. The comparison paths share the offset operation, hence the separate layout and derivative tests. The Qwen cache audit matched all 270 greedy choices across three updated arms. Cached and full-prefix logits differed in low precision.

### Text protocol and uncertainty

Lower NLL is better. Entries are nats per target under each backbone's own tokenizer. Compare arms within a backbone. The new fits use deterministic CUDA, batch one, AdamW (β₁ 0.9, β₂ 0.95, ε 1e-8, weight decay 0.1), global norm clipping at 1 and a cosine schedule from each group's peak to zero. Dory text has BOS. Qwen text is bare without EOT. Boundary tokens are never extra labels.

For main text comparisons, average the three matched seed differences within each validation window or document, then resample those units with replacement 20,000 times (NumPy `default_rng(421)`, percentile 2.5 and 97.5). A1 has 128 windows. A2 has 32 documents through position 512. Intervals condition on the fitted models and the development sample. They exclude uncertainty from rate selection and use no multiplicity correction. Repeated deterministic state-only fits with identical weights are reproducibility checks. LoRA initialization supplies actual seed variation. The data order stays fixed.

## A1 · Short text and rate sensitivity

Following B1 and B5.4a, selection used 16,000 targets (250 steps, seed 421) on `curve-v1` and minimum positions 5–64 validation loss. Each selected arm then ran for 64,000 targets (1,000 steps) on seeds 421, 422 and 423. All rates completed with finite losses. Both Dory depths chose **3e-5**. Qwen chose **3e-6** after the single allowed extension below 1e-5. Its optimum remains unbracketed. Qwen O at 1e-4 scored 3.40654 after the **text** screen. The matched high-rate **program** stress test appears in A3.

| Model | Rate | 5–64 | 33–64 | Selection |
| --- | ---: | ---: | ---: | ---: |
| K4 | 1e-5 | 3.02841 | 2.77739 |  |
| K4 | 3e-5 | 3.00056 | 2.75335 | selected |
| K4 | 1e-4 | 3.01086 | 2.76419 |  |
| K4 | 3e-4 | 3.10094 | 2.86475 |  |
| K4 | 1e-3 | 3.30553 | 3.09524 |  |
| Qwen | 3e-6 | 2.93730 | 2.66116 | selected |
| Qwen | 1e-5 | 2.95465 | 2.68473 |  |
| Qwen | 3e-5 | 3.04175 | 2.79035 |  |
| Qwen | 1e-4 | 3.40654 | 3.16521 |  |
| Qwen | 3e-4 | 4.37769 | 4.24897 |  |
| Qwen | 1e-3 | 5.35086 | 5.26776 |  |
| K1 | 1e-5 | 3.10267 | 2.85260 |  |
| K1 | 3e-5 | 3.06965 | 2.82025 | selected |
| K1 | 1e-4 | 3.07233 | 2.82203 |  |
| K1 | 3e-4 | 3.14378 | 2.90784 |  |
| K1 | 1e-3 | 3.35082 | 3.14410 |  |

Dory controls use S0 3e-4, D 1e-3 and J 3e-4 for both components. Qwen uses S0 1e-5, D 3e-4 and J at those two rates. K4 uses the archived B1 reference runs, Qwen the archived bare B5.4a runs, and K1 fresh fits for all controls. Checkpoint hashes and budgets were checked. The original K4 trainer and the deterministic Stage A trainer are distinct implementations of the same B1 recipe.

| Model | Arm | 5–64 | 33–64 |
| --- | ---: | ---: | ---: |
| K4 | Frozen | 3.16958 | 2.89833 |
| K4 | S0 | 2.95636 | 2.70818 |
| K4 | D | 2.95874 | 2.70916 |
| K4 | J | 2.95249 | 2.70427 |
| K4 | O | 2.96755 | 2.72156 |
| Qwen | Frozen | 3.00772 | 2.70638 |
| Qwen | S0 | 2.91435 | 2.64690 |
| Qwen | D | 2.92031 | 2.65023 |
| Qwen | J | 2.91744 | 2.64751 |
| Qwen | O | 2.92138 | 2.65002 |
| K1 | Frozen | 3.22629 | 2.95931 |
| K1 | S0 | 3.03037 | 2.78814 |
| K1 | D | 3.02851 | 2.78177 |
| K1 | J | 3.02401 | 2.78106 |
| K1 | O | 3.03591 | 2.79223 |

| Model | Contrast | 5–64 [95%] | 33–64 [95%] |
| --- | ---: | ---: | ---: |
| K4 | O − Frozen | -0.20203 [-0.22217, -0.18242] | -0.17678 [-0.20590, -0.14950] |
| K4 | O − S0 | +0.01119 [+0.00438, +0.01791] | +0.01338 [+0.00466, +0.02212] |
| K4 | O − D | +0.00881 [+0.00155, +0.01607] | +0.01240 [+0.00238, +0.02267] |
| K4 | O − J | +0.01505 [+0.00841, +0.02169] | +0.01729 [+0.00854, +0.02603] |
| Qwen | O − Frozen | -0.08635 [-0.09770, -0.07491] | -0.05636 [-0.07234, -0.04068] |
| Qwen | O − S0 | +0.00703 [+0.00159, +0.01278] | +0.00313 [-0.00329, +0.00966] |
| Qwen | O − D | +0.00107 [-0.00457, +0.00680] | -0.00021 [-0.00659, +0.00620] |
| Qwen | O − J | +0.00394 [-0.00212, +0.01039] | +0.00252 [-0.00444, +0.00984] |
| K1 | O − Frozen | -0.19038 [-0.20877, -0.17259] | -0.16708 [-0.19271, -0.14300] |
| K1 | O − S0 | +0.00554 [+0.00018, +0.01091] | +0.00409 [-0.00332, +0.01142] |
| K1 | O − D | +0.00741 [+0.00097, +0.01367] | +0.01046 [+0.00208, +0.01896] |
| K1 | O − J | +0.01190 [+0.00632, +0.01734] | +0.01117 [+0.00393, +0.01844] |

<details>
<summary>A1 losses by seed and band</summary>

| Model | Arm | 5+ 421 | 422 | 423 | 33+ 421 | 422 | 423 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K4 | S0 | 2.95636 | 2.95636 | 2.95636 | 2.70818 | 2.70818 | 2.70818 |
| K4 | D | 2.95830 | 2.95815 | 2.95978 | 2.70777 | 2.70831 | 2.71140 |
| K4 | J | 2.95212 | 2.95205 | 2.95331 | 2.70379 | 2.70392 | 2.70510 |
| K4 | O | 2.96755 | 2.96755 | 2.96755 | 2.72156 | 2.72156 | 2.72156 |
| Qwen | S0 | 2.91435 | 2.91435 | 2.91435 | 2.64690 | 2.64690 | 2.64690 |
| Qwen | D | 2.92155 | 2.91994 | 2.91944 | 2.65193 | 2.64948 | 2.64928 |
| Qwen | J | 2.91862 | 2.91623 | 2.91746 | 2.64923 | 2.64622 | 2.64708 |
| Qwen | O | 2.92138 | 2.92138 | 2.92138 | 2.65002 | 2.65002 | 2.65002 |
| K1 | S0 | 3.03037 | 3.03037 | 3.03037 | 2.78814 | 2.78814 | 2.78814 |
| K1 | D | 3.02789 | 3.02784 | 3.02979 | 2.77953 | 2.78255 | 2.78322 |
| K1 | J | 3.02365 | 3.02405 | 3.02433 | 2.78105 | 2.78040 | 2.78174 |
| K1 | O | 3.03591 | 3.03591 | 3.03591 | 2.79223 | 2.79223 | 2.79223 |

</details>

## A2 · Persistence through 512 and beyond

Both conditions train on the same 64,000 labels in 125 updates per seed. **Long** uses one contiguous 512-label window. **Reset** partitions that window into eight 64-label sequences with aligned input tokens and fresh states. Gradients average before a single clip and optimizer step. Every arm is evaluated continuously on the same long documents. Three seeds per arm include newly fitted K4 controls and hash-verified bare Qwen controls from Update 08.

Each component uses its text rate. For K4, O uses 3e-5, S0 3e-4 and D 1e-3. **J\*** uses the latter two rates and is the primary K4 Joint comparator. **J** retains the B1 common rate of 3e-4 for comparison. For Qwen, O uses 3e-6, S0 1e-5 and D 3e-4 throughout. Qwen J already uses the component rates.

### Does eliminating direct decay flatten the benefit?

Define benefit as Frozen NLL minus adapted NLL on each document. Drop is benefit at 5–64 minus benefit at 257–512. The last column directly bootstraps O drop minus S0 drop, equivalently late minus early O − S0. Negative favors a flatter O benefit.

| Model | O drop | S0 drop | O drop − S0 drop |
| --- | ---: | ---: | ---: |
| K4 long | +0.06050 [+0.02888, +0.09205] | +0.08220 [+0.04213, +0.12280] | -0.02170 [-0.03711, -0.00723] |
| K4 reset | +0.08491 [+0.05360, +0.11588] | +0.09162 [+0.05473, +0.12861] | -0.00671 [-0.02087, +0.00708] |
| Qwen long | +0.03055 [+0.01926, +0.04253] | +0.03836 [+0.02282, +0.05450] | -0.00781 [-0.01727, +0.00206] |
| Qwen reset | +0.04953 [+0.03102, +0.06851] | +0.04996 [+0.03115, +0.06881] | -0.00043 [-0.00805, +0.00759] |

Only the K4 long interval excludes zero. The absolute K4 long O − S0 gap at 257–512 was +0.00254 [−0.00189, +0.00707]. On Qwen reset, O was still worse by +0.00460 [+0.00060, +0.00859]. An extra read that bypasses direct state decay does not guarantee a more useful late representation.

**The stronger K4 result came from combining O with S0 after short resets.** At 257–512, SO − S0 was −0.00976 [−0.01395, −0.00560] after reset and −0.00175 [−0.00597, +0.00279] after long training. The post hoc paired difference of these contrasts (long minus reset) was +0.00800 [+0.00458, +0.01154] on K4 and +0.00102 [−0.00201, +0.00402] on Qwen. SO doubles the trainable state count.

K4 reset OD beat D at 257–512 by 0.00439 nats. Against the matched-rate J\*, its difference was −0.00160 [−0.00511, +0.00200]. K4 long OD − D was −0.00054 [−0.00336, +0.00234]. Qwen OD worsened late loss versus D in both conditions (+0.00266 long and +0.00334 reset).

### Absolute loss by band

The optional 513–1,024 column is a read-only continuation on **11 documents** (5,632 labels) from the same pinned FineWeb-Edu sample. Twelve of 32 documents had the original unshifted starts and adequate length in both tokenizations. Training and QA overlap checks left eleven. The first 512 losses reproduced the saved validation means for the corresponding documents. Dory used cached prefill for the longer BOS input after verifying bitwise logit equality on each original 512-label prefix. Avoid interpreting a jump between the last two columns as a within-document trend.

| Model | Arm | 5–64 | 65–128 | 129–256 | 257–512 | 513–1,024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| K4 | Frozen | 3.07448 | 2.77328 | 2.66952 | 2.66004 | 2.74985 |
| K4 long | S0 | 2.89404 | 2.64749 | 2.57516 | 2.56180 | 2.67807 |
| K4 long | D | 2.89228 | 2.64764 | 2.57254 | 2.55785 | 2.67118 |
| K4 long | J | 2.88567 | 2.64350 | 2.57089 | 2.55761 | 2.66987 |
| K4 long | J* | 2.87896 | 2.64225 | 2.57022 | 2.55598 | 2.66842 |
| K4 long | O | 2.91828 | 2.66389 | 2.57919 | 2.56433 | 2.67613 |
| K4 long | SO | 2.89402 | 2.64906 | 2.57401 | 2.56004 | 2.67130 |
| K4 long | OD | 2.88835 | 2.64987 | 2.57242 | 2.55732 | 2.67287 |
| K4 reset | S0 | 2.89676 | 2.65236 | 2.58186 | 2.57393 | 2.69742 |
| K4 reset | D | 2.88437 | 2.64766 | 2.57937 | 2.56597 | 2.68576 |
| K4 reset | J | 2.89148 | 2.64682 | 2.57491 | 2.56593 | 2.68833 |
| K4 reset | J* | 2.88400 | 2.64363 | 2.57324 | 2.56318 | 2.68427 |
| K4 reset | O | 2.90302 | 2.66555 | 2.58640 | 2.57349 | 2.69326 |
| K4 reset | SO | 2.89259 | 2.65223 | 2.57521 | 2.56418 | 2.68440 |
| K4 reset | OD | 2.88307 | 2.64908 | 2.57665 | 2.56158 | 2.68334 |
| Qwen | Frozen | 2.90727 | 2.60206 | 2.50256 | 2.52432 | 2.64318 |
| Qwen long | S0 | 2.85280 | 2.56341 | 2.48790 | 2.50821 | 2.62802 |
| Qwen long | D | 2.85635 | 2.56153 | 2.48800 | 2.50527 | 2.62631 |
| Qwen long | J | 2.85311 | 2.56054 | 2.48778 | 2.50475 | 2.62604 |
| Qwen long | O | 2.86298 | 2.57226 | 2.48884 | 2.51058 | 2.62843 |
| Qwen long | SO | 2.85490 | 2.56620 | 2.49045 | 2.50930 | 2.62764 |
| Qwen long | OD | 2.85396 | 2.56630 | 2.49002 | 2.50793 | 2.62829 |
| Qwen reset | S0 | 2.84462 | 2.56144 | 2.48672 | 2.51163 | 2.63058 |
| Qwen reset | D | 2.85069 | 2.55960 | 2.48678 | 2.50926 | 2.62976 |
| Qwen reset | J | 2.84445 | 2.55885 | 2.48613 | 2.50909 | 2.62773 |
| Qwen reset | O | 2.84965 | 2.56620 | 2.49099 | 2.51623 | 2.63345 |
| Qwen reset | SO | 2.84040 | 2.56144 | 2.48805 | 2.51170 | 2.62909 |
| Qwen reset | OD | 2.84730 | 2.56235 | 2.49122 | 2.51260 | 2.63106 |

At 513–1,024 every O − S0 interval includes zero. K4 SO − S0 was −0.00677 [−0.01176, −0.00251] long and −0.01302 [−0.02046, −0.00531] reset. The small length-selected panel makes these exploratory.

<details>
<summary>Dory K4 paired arm differences and 95% document intervals</summary>

| Train | Contrast | 5–64 | 65–128 | 129–256 | 257–512 | 513–1,024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| long | O − S0 | +0.02424 [+0.01235, +0.03722] | +0.01640 [+0.00671, +0.02639] | +0.00404 [-0.00126, +0.00947] | +0.00254 [-0.00189, +0.00707] | -0.00195 [-0.00860, +0.00440] |
| long | O − D | +0.02600 [+0.01484, +0.03748] | +0.01625 [+0.00561, +0.02730] | +0.00666 [+0.00022, +0.01317] | +0.00648 [+0.00171, +0.01158] | +0.00495 [+0.00004, +0.00992] |
| long | OD − D | -0.00392 [-0.00919, +0.00113] | +0.00222 [-0.00288, +0.00734] | -0.00012 [-0.00388, +0.00371] | -0.00054 [-0.00336, +0.00234] | +0.00169 [-0.00362, +0.00736] |
| long | OD − J | +0.00269 [-0.00738, +0.01310] | +0.00636 [-0.00187, +0.01461] | +0.00153 [-0.00262, +0.00589] | -0.00030 [-0.00439, +0.00398] | +0.00300 [-0.00272, +0.00885] |
| long | SO − S0 | -0.00002 [-0.00760, +0.00729] | +0.00157 [-0.00485, +0.00821] | -0.00114 [-0.00619, +0.00413] | -0.00175 [-0.00597, +0.00279] | -0.00677 [-0.01176, -0.00251] |
| long | SO − O | -0.02426 [-0.03818, -0.01087] | -0.01483 [-0.02417, -0.00560] | -0.00518 [-0.01062, +0.00038] | -0.00429 [-0.00696, -0.00170] | -0.00482 [-0.00881, -0.00062] |
| long | OD − O | -0.02992 [-0.03900, -0.02173] | -0.01402 [-0.02445, -0.00438] | -0.00678 [-0.01211, -0.00169] | -0.00701 [-0.01133, -0.00305] | -0.00325 [-0.00751, +0.00057] |
| long | OD − J* | +0.00940 [+0.00102, +0.01791] | +0.00762 [+0.00124, +0.01413] | +0.00220 [-0.00047, +0.00490] | +0.00133 [-0.00142, +0.00422] | +0.00445 [-0.00045, +0.00954] |
| reset | O − S0 | +0.00626 [-0.00463, +0.01799] | +0.01319 [+0.00692, +0.01960] | +0.00454 [-0.00178, +0.01070] | -0.00044 [-0.00620, +0.00549] | -0.00416 [-0.01400, +0.00661] |
| reset | O − D | +0.01865 [+0.00583, +0.03220] | +0.01789 [+0.00731, +0.02879] | +0.00703 [-0.00303, +0.01655] | +0.00752 [+0.00124, +0.01407] | +0.00749 [+0.00075, +0.01363] |
| reset | OD − D | -0.00131 [-0.00676, +0.00432] | +0.00142 [-0.00421, +0.00720] | -0.00272 [-0.00744, +0.00182] | -0.00439 [-0.00780, -0.00094] | -0.00242 [-0.00827, +0.00385] |
| reset | OD − J | -0.00841 [-0.01720, +0.00081] | +0.00227 [-0.00440, +0.00914] | +0.00175 [-0.00368, +0.00747] | -0.00435 [-0.00869, -0.00015] | -0.00499 [-0.01406, +0.00446] |
| reset | SO − S0 | -0.00417 [-0.01118, +0.00239] | -0.00013 [-0.00700, +0.00688] | -0.00665 [-0.01146, -0.00177] | -0.00976 [-0.01395, -0.00560] | -0.01302 [-0.02046, -0.00531] |
| reset | SO − O | -0.01043 [-0.02199, +0.00047] | -0.01332 [-0.02044, -0.00648] | -0.01119 [-0.01585, -0.00659] | -0.00931 [-0.01392, -0.00485] | -0.00885 [-0.01469, -0.00330] |
| reset | OD − O | -0.01995 [-0.03206, -0.00848] | -0.01647 [-0.02541, -0.00786] | -0.00975 [-0.01651, -0.00276] | -0.01191 [-0.01666, -0.00731] | -0.00992 [-0.01553, -0.00489] |
| reset | OD − J* | -0.00093 [-0.00769, +0.00618] | +0.00545 [+0.00086, +0.01031] | +0.00341 [+0.00009, +0.00676] | -0.00160 [-0.00511, +0.00200] | -0.00093 [-0.00811, +0.00666] |

</details>

<details>
<summary>Qwen paired arm differences and 95% document intervals</summary>

| Train | Contrast | 5–64 | 65–128 | 129–256 | 257–512 | 513–1,024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| long | O − S0 | +0.01018 [-0.00019, +0.02020] | +0.00885 [+0.00236, +0.01523] | +0.00094 [-0.00210, +0.00392] | +0.00237 [-0.00009, +0.00493] | +0.00041 [-0.00263, +0.00383] |
| long | O − D | +0.00662 [-0.00170, +0.01456] | +0.01072 [+0.00483, +0.01688] | +0.00084 [-0.00231, +0.00415] | +0.00531 [+0.00268, +0.00796] | +0.00212 [-0.00005, +0.00463] |
| long | OD − D | -0.00239 [-0.00741, +0.00258] | +0.00477 [+0.00122, +0.00836] | +0.00202 [-0.00029, +0.00418] | +0.00266 [+0.00097, +0.00431] | +0.00198 [+0.00037, +0.00425] |
| long | OD − J | +0.00085 [-0.00696, +0.00841] | +0.00576 [+0.00153, +0.00996] | +0.00224 [+0.00020, +0.00434] | +0.00318 [+0.00135, +0.00510] | +0.00225 [+0.00056, +0.00400] |
| long | SO − S0 | +0.00210 [-0.00304, +0.00711] | +0.00279 [-0.00259, +0.00815] | +0.00254 [-0.00063, +0.00586] | +0.00108 [-0.00147, +0.00359] | -0.00038 [-0.00424, +0.00408] |
| long | SO − O | -0.00807 [-0.01724, +0.00142] | -0.00606 [-0.01142, -0.00079] | +0.00161 [-0.00120, +0.00448] | -0.00128 [-0.00342, +0.00076] | -0.00079 [-0.00277, +0.00121] |
| long | OD − O | -0.00902 [-0.01586, -0.00188] | -0.00595 [-0.01130, -0.00074] | +0.00118 [-0.00127, +0.00361] | -0.00265 [-0.00490, -0.00046] | -0.00014 [-0.00209, +0.00167] |
| reset | O − S0 | +0.00503 [-0.00164, +0.01104] | +0.00476 [-0.00031, +0.00993] | +0.00427 [-0.00036, +0.00891] | +0.00460 [+0.00060, +0.00859] | +0.00287 [-0.00261, +0.00801] |
| reset | O − D | -0.00105 [-0.01126, +0.00858] | +0.00660 [+0.00062, +0.01288] | +0.00421 [+0.00073, +0.00773] | +0.00697 [+0.00323, +0.01079] | +0.00369 [-0.00032, +0.00767] |
| reset | OD − D | -0.00339 [-0.00956, +0.00187] | +0.00276 [-0.00107, +0.00657] | +0.00444 [+0.00173, +0.00708] | +0.00334 [+0.00100, +0.00568] | +0.00130 [-0.00142, +0.00384] |
| reset | OD − J | +0.00285 [-0.00249, +0.00775] | +0.00351 [-0.00029, +0.00721] | +0.00509 [+0.00203, +0.00828] | +0.00351 [+0.00120, +0.00591] | +0.00334 [-0.00053, +0.00702] |
| reset | SO − S0 | -0.00422 [-0.01013, +0.00145] | -0.00000 [-0.00413, +0.00452] | +0.00134 [-0.00249, +0.00501] | +0.00007 [-0.00303, +0.00334] | -0.00150 [-0.00396, +0.00084] |
| reset | SO − O | -0.00925 [-0.01692, -0.00142] | -0.00476 [-0.00982, +0.00023] | -0.00294 [-0.00570, -0.00019] | -0.00453 [-0.00769, -0.00130] | -0.00437 [-0.00723, -0.00128] |
| reset | OD − O | -0.00235 [-0.00902, +0.00441] | -0.00385 [-0.00864, +0.00083] | +0.00023 [-0.00222, +0.00266] | -0.00362 [-0.00629, -0.00094] | -0.00239 [-0.00451, -0.00045] |

</details>

<details>
<summary>Long minus reset by model and arm, paired 95% document intervals</summary>

**Dory K4**

| Arm | 5–64 | 65–128 | 129–256 | 257–512 | 513–1,024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S0 | -0.00272 [-0.01338, +0.00789] | -0.00487 [-0.01349, +0.00429] | -0.00670 [-0.01353, +0.00013] | -0.01214 [-0.01564, -0.00879] | -0.01935 [-0.02473, -0.01373] |
| D | +0.00790 [-0.00337, +0.01900] | -0.00002 [-0.00867, +0.00938] | -0.00684 [-0.01310, -0.00019] | -0.00812 [-0.01260, -0.00355] | -0.01458 [-0.01986, -0.01106] |
| J | -0.00581 [-0.01681, +0.00566] | -0.00331 [-0.01150, +0.00550] | -0.00402 [-0.01052, +0.00265] | -0.00831 [-0.01259, -0.00416] | -0.01845 [-0.02394, -0.01335] |
| J* | -0.00504 [-0.01569, +0.00614] | -0.00138 [-0.01085, +0.00840] | -0.00302 [-0.01047, +0.00427] | -0.00719 [-0.01193, -0.00271] | -0.01584 [-0.02100, -0.01142] |
| O | +0.01526 [+0.00699, +0.02353] | -0.00166 [-0.01033, +0.00705] | -0.00721 [-0.01512, +0.00052] | -0.00916 [-0.01459, -0.00404] | -0.01713 [-0.02133, -0.01363] |
| SO | +0.00143 [-0.00970, +0.01284] | -0.00317 [-0.01291, +0.00658] | -0.00119 [-0.00903, +0.00681] | -0.00414 [-0.00860, +0.00049] | -0.01310 [-0.01735, -0.00902] |
| OD | +0.00529 [-0.00483, +0.01568] | +0.00079 [-0.00884, +0.01098] | -0.00424 [-0.01185, +0.00323] | -0.00426 [-0.00934, +0.00070] | -0.01047 [-0.01539, -0.00626] |

**Qwen**

| Arm | 5–64 | 65–128 | 129–256 | 257–512 | 513–1,024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S0 | +0.00818 [-0.00000, +0.01694] | +0.00197 [-0.00414, +0.00808] | +0.00119 [-0.00168, +0.00409] | -0.00342 [-0.00562, -0.00135] | -0.00256 [-0.00461, -0.00045] |
| D | +0.00566 [-0.00232, +0.01345] | +0.00194 [-0.00381, +0.00736] | +0.00122 [-0.00281, +0.00524] | -0.00399 [-0.00658, -0.00142] | -0.00345 [-0.00706, +0.00055] |
| J | +0.00866 [+0.00045, +0.01704] | +0.00170 [-0.00376, +0.00716] | +0.00165 [-0.00191, +0.00526] | -0.00435 [-0.00687, -0.00182] | -0.00169 [-0.00564, +0.00240] |
| O | +0.01333 [+0.00325, +0.02306] | +0.00606 [-0.00230, +0.01407] | -0.00215 [-0.00737, +0.00261] | -0.00564 [-0.01005, -0.00129] | -0.00502 [-0.00926, -0.00009] |
| SO | +0.01450 [+0.00325, +0.02579] | +0.00476 [-0.00305, +0.01242] | +0.00239 [-0.00287, +0.00740] | -0.00240 [-0.00634, +0.00135] | -0.00145 [-0.00566, +0.00292] |
| OD | +0.00666 [-0.00296, +0.01583] | +0.00395 [-0.00371, +0.01163] | -0.00120 [-0.00609, +0.00332] | -0.00467 [-0.00887, -0.00072] | -0.00277 [-0.00754, +0.00224] |

</details>

<details>
<summary>A2 absolute NLL by seed and band</summary>

| Model | Arm | Seed | 5–64 | 65–128 | 129–256 | 257–512 | 513–1,024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K4 long | S0 | 421 | 2.89404 | 2.64749 | 2.57516 | 2.56180 | 2.67807 |
| K4 long | S0 | 422 | 2.89404 | 2.64749 | 2.57516 | 2.56180 | 2.67807 |
| K4 long | S0 | 423 | 2.89404 | 2.64749 | 2.57516 | 2.56180 | 2.67807 |
| K4 long | D | 421 | 2.89149 | 2.64768 | 2.57323 | 2.55662 | 2.67064 |
| K4 long | D | 422 | 2.89260 | 2.64819 | 2.57227 | 2.55817 | 2.67174 |
| K4 long | D | 423 | 2.89274 | 2.64705 | 2.57210 | 2.55878 | 2.67117 |
| K4 long | J | 421 | 2.88565 | 2.64368 | 2.57153 | 2.55678 | 2.67068 |
| K4 long | J | 422 | 2.88666 | 2.64335 | 2.57069 | 2.55851 | 2.66863 |
| K4 long | J | 423 | 2.88469 | 2.64348 | 2.57045 | 2.55755 | 2.67030 |
| K4 long | J* | 421 | 2.87776 | 2.64250 | 2.57084 | 2.55560 | 2.66911 |
| K4 long | J* | 422 | 2.87851 | 2.64137 | 2.57075 | 2.55620 | 2.66827 |
| K4 long | J* | 423 | 2.88061 | 2.64287 | 2.56908 | 2.55615 | 2.66789 |
| K4 long | O | 421 | 2.91828 | 2.66389 | 2.57919 | 2.56433 | 2.67613 |
| K4 long | O | 422 | 2.91828 | 2.66389 | 2.57919 | 2.56433 | 2.67613 |
| K4 long | O | 423 | 2.91828 | 2.66389 | 2.57919 | 2.56433 | 2.67613 |
| K4 long | SO | 421 | 2.89402 | 2.64906 | 2.57401 | 2.56004 | 2.67130 |
| K4 long | SO | 422 | 2.89402 | 2.64906 | 2.57401 | 2.56004 | 2.67130 |
| K4 long | SO | 423 | 2.89402 | 2.64906 | 2.57401 | 2.56004 | 2.67130 |
| K4 long | OD | 421 | 2.88916 | 2.64923 | 2.57351 | 2.55725 | 2.67371 |
| K4 long | OD | 422 | 2.88777 | 2.65007 | 2.57105 | 2.55698 | 2.67360 |
| K4 long | OD | 423 | 2.88814 | 2.65030 | 2.57269 | 2.55772 | 2.67132 |
| K4 reset | S0 | 421 | 2.89676 | 2.65236 | 2.58186 | 2.57393 | 2.69742 |
| K4 reset | S0 | 422 | 2.89676 | 2.65236 | 2.58186 | 2.57393 | 2.69742 |
| K4 reset | S0 | 423 | 2.89676 | 2.65236 | 2.58186 | 2.57393 | 2.69742 |
| K4 reset | D | 421 | 2.88430 | 2.64787 | 2.57939 | 2.56594 | 2.68701 |
| K4 reset | D | 422 | 2.88478 | 2.64729 | 2.57992 | 2.56538 | 2.68522 |
| K4 reset | D | 423 | 2.88404 | 2.64783 | 2.57881 | 2.56661 | 2.68507 |
| K4 reset | J | 421 | 2.89019 | 2.64652 | 2.57515 | 2.56601 | 2.68879 |
| K4 reset | J | 422 | 2.89211 | 2.64644 | 2.57512 | 2.56545 | 2.68830 |
| K4 reset | J | 423 | 2.89213 | 2.64749 | 2.57446 | 2.56631 | 2.68789 |
| K4 reset | J* | 421 | 2.88360 | 2.64418 | 2.57320 | 2.56331 | 2.68420 |
| K4 reset | J* | 422 | 2.88418 | 2.64326 | 2.57385 | 2.56349 | 2.68482 |
| K4 reset | J* | 423 | 2.88423 | 2.64344 | 2.57268 | 2.56274 | 2.68379 |
| K4 reset | O | 421 | 2.90302 | 2.66555 | 2.58640 | 2.57349 | 2.69326 |
| K4 reset | O | 422 | 2.90302 | 2.66555 | 2.58640 | 2.57349 | 2.69326 |
| K4 reset | O | 423 | 2.90302 | 2.66555 | 2.58640 | 2.57349 | 2.69326 |
| K4 reset | SO | 421 | 2.89259 | 2.65223 | 2.57521 | 2.56418 | 2.68440 |
| K4 reset | SO | 422 | 2.89259 | 2.65223 | 2.57521 | 2.56418 | 2.68440 |
| K4 reset | SO | 423 | 2.89259 | 2.65223 | 2.57521 | 2.56418 | 2.68440 |
| K4 reset | OD | 421 | 2.88248 | 2.65025 | 2.57708 | 2.56161 | 2.68408 |
| K4 reset | OD | 422 | 2.88479 | 2.64887 | 2.57596 | 2.56196 | 2.68297 |
| K4 reset | OD | 423 | 2.88194 | 2.64812 | 2.57692 | 2.56117 | 2.68297 |
| Qwen long | S0 | 421 | 2.85280 | 2.56341 | 2.48790 | 2.50821 | 2.62802 |
| Qwen long | S0 | 422 | 2.85280 | 2.56341 | 2.48790 | 2.50821 | 2.62802 |
| Qwen long | S0 | 423 | 2.85280 | 2.56341 | 2.48790 | 2.50821 | 2.62802 |
| Qwen long | D | 421 | 2.85621 | 2.56057 | 2.48871 | 2.50580 | 2.62563 |
| Qwen long | D | 422 | 2.85710 | 2.56220 | 2.48728 | 2.50475 | 2.62667 |
| Qwen long | D | 423 | 2.85574 | 2.56183 | 2.48802 | 2.50526 | 2.62662 |
| Qwen long | J | 421 | 2.85393 | 2.55952 | 2.48781 | 2.50509 | 2.62538 |
| Qwen long | J | 422 | 2.85238 | 2.56023 | 2.48725 | 2.50438 | 2.62632 |
| Qwen long | J | 423 | 2.85302 | 2.56188 | 2.48827 | 2.50477 | 2.62642 |
| Qwen long | O | 421 | 2.86298 | 2.57226 | 2.48884 | 2.51058 | 2.62843 |
| Qwen long | O | 422 | 2.86298 | 2.57226 | 2.48884 | 2.51058 | 2.62843 |
| Qwen long | O | 423 | 2.86298 | 2.57226 | 2.48884 | 2.51058 | 2.62843 |
| Qwen long | SO | 421 | 2.85490 | 2.56620 | 2.49045 | 2.50930 | 2.62764 |
| Qwen long | SO | 422 | 2.85490 | 2.56620 | 2.49045 | 2.50930 | 2.62764 |
| Qwen long | SO | 423 | 2.85490 | 2.56620 | 2.49045 | 2.50930 | 2.62764 |
| Qwen long | OD | 421 | 2.85387 | 2.56562 | 2.49062 | 2.50827 | 2.62788 |
| Qwen long | OD | 422 | 2.85471 | 2.56724 | 2.48916 | 2.50783 | 2.62860 |
| Qwen long | OD | 423 | 2.85330 | 2.56605 | 2.49027 | 2.50769 | 2.62839 |
| Qwen reset | S0 | 421 | 2.84462 | 2.56144 | 2.48672 | 2.51163 | 2.63058 |
| Qwen reset | S0 | 422 | 2.84462 | 2.56144 | 2.48672 | 2.51163 | 2.63058 |
| Qwen reset | S0 | 423 | 2.84462 | 2.56144 | 2.48672 | 2.51163 | 2.63058 |
| Qwen reset | D | 421 | 2.84982 | 2.55900 | 2.48743 | 2.50902 | 2.63005 |
| Qwen reset | D | 422 | 2.85154 | 2.56065 | 2.48574 | 2.50910 | 2.62932 |
| Qwen reset | D | 423 | 2.85072 | 2.55913 | 2.48716 | 2.50966 | 2.62991 |
| Qwen reset | J | 421 | 2.84469 | 2.55870 | 2.48652 | 2.50962 | 2.62861 |
| Qwen reset | J | 422 | 2.84433 | 2.55994 | 2.48561 | 2.50881 | 2.62700 |
| Qwen reset | J | 423 | 2.84433 | 2.55790 | 2.48625 | 2.50884 | 2.62758 |
| Qwen reset | O | 421 | 2.84965 | 2.56620 | 2.49099 | 2.51623 | 2.63345 |
| Qwen reset | O | 422 | 2.84965 | 2.56620 | 2.49099 | 2.51623 | 2.63345 |
| Qwen reset | O | 423 | 2.84965 | 2.56620 | 2.49099 | 2.51623 | 2.63345 |
| Qwen reset | SO | 421 | 2.84040 | 2.56144 | 2.48805 | 2.51170 | 2.62909 |
| Qwen reset | SO | 422 | 2.84040 | 2.56144 | 2.48805 | 2.51170 | 2.62909 |
| Qwen reset | SO | 423 | 2.84040 | 2.56144 | 2.48805 | 2.51170 | 2.62909 |
| Qwen reset | OD | 421 | 2.84756 | 2.56373 | 2.49098 | 2.51274 | 2.63111 |
| Qwen reset | OD | 422 | 2.84665 | 2.56231 | 2.49120 | 2.51250 | 2.63088 |
| Qwen reset | OD | 423 | 2.84768 | 2.56102 | 2.49147 | 2.51257 | 2.63120 |

</details>

## A3 · Program adaptation and retention

### How much execution did the retention ladder cost?

Standalone seed 421, 64,000 supervised targets. The screen requires **both** 512-label text drifts ≤ +0.05 nats and supplied A1 ≥ 75/84. PTC, LOGIC-V2 and pointers did not select the rate. The last drift column uses BOS for Dory and EOT for Qwen. Positive drift is worse.

| Model | O LR | PTC /172 | Logic /80 | Join /40 | A1 /84 | Masked NLL | Δ bare | Δ BOS or EOT | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dory K4 | 3e-5 | 75 | 61 | 21 | 84 | 0.000174 | +0.44544 | +0.47263 | Fail |
| Dory K4 | 1e-5 | 73 | 53 | 13 | 84 | 0.001731 | +0.28477 | +0.29674 | Fail |
| Dory K4 | 3e-6 | 49 | 64 | 24 | 84 | 0.134438 | +0.07891 | +0.08181 | Fail |
| Dory K1 | 3e-5 | 26 | 40 | 0 | 84 | 0.000053 | +0.42593 | +0.44276 | Fail |
| Dory K1 | 1e-5 | 15 | 40 | 0 | 84 | 0.001104 | +0.29443 | +0.30733 | Fail |
| Dory K1 | 3e-6 | 4 | 40 | 0 | 84 | 0.131670 | +0.07922 | +0.08201 | Fail |
| Qwen | 1e-4 | 20 | 3 | 0 | 0 | 0.002167 | +3.60179 | +3.12180 | Fail |
| Qwen | 3e-6 | 47 | 48 | 8 | 84 | 0.000013 | +0.02469 | -0.07761 | Pass |

**Dory.** Each depth started at 3e-5 and stepped through 1e-5 to 3e-6. A1 stayed perfect, but neither depth met the text criterion. We used the lowest tested rate as an exploratory fallback for O in combinations and for the K4 repeat. Every Dory S0 and D component stayed at B4's 1e-4. The archived adapted K4 controls also failed the strict text criterion. At K4 the first step down changed PTC from 75 to 73 passes, but join passes fell from 21 to 13. The final step brought them to 24 and reduced PTC to 49. Optimizing only masked validation would obscure these changes.

**K4 combinations.** SO and J421 each achieved 79/80 on LOGIC-V2, with one discordant success each. Versus S0, SO gained 9 and lost 1 (p = 0.02148), concentrated in four improving family × hop groups and none declining (p = 0.125). PTC changed by 18 wins and 27 losses (p = 0.233) and BOS drift rose to +0.57377. Both OD seeds passed every Reach case and failed every Join case. Every one of their 40 join programs called the unavailable `.equals()` method and faulted there in both result orders. OD422 achieved 87/172 PTC and 20/20 switches, yet 0/40 held-out trials. OD versus D on PTC was seed-sensitive (8/15 wins/losses for seed 421, 33/4 for 422).

**Independent K1.** At K1 no arm passed a join in both orders. Standalone O reached 26, 15 and 4 PTC passes as the rate fell, against K4's 75, 73 and 49. K1 D passed only 3/40 Reach cases against Frozen’s 40. Of its 37 misses, 33 hit the 192-token cap and four failed syntax. K1 OD scored 39/172 on PTC, 40/40 on Reach and 78/84 on A1. The paired depth table below compares like rates, including every rung of the ladder. Depth also changes the frozen starting point and, for LoRA, trainable capacity.

**Qwen.** The matched 1e-4 O stress fit made the high-rate problem worse. The prior S0 program fit drifted +1.62428 bare and +1.60685 EOT ([Update 06](RAZER-UPDATE-06.md)). O drifted +3.60179 and +3.12180, with 0/84 supplied programs and 100 unparsed pointer answers. At 3e-6, standalone O passed the screen in both deterministic repeats, but LOGIC-V2 dropped from Frozen's 63 to 48 (9/24, p = 0.01353, grouped 3/4, p = 1). Frozen was near five-choice chance on pointers. The 19/20 forced/generated counts became 20/19 while mean gold margin fell by 5.338 [4.048, 6.565]. The gate misses this loss.

Qwen OD passed 89 and 88 PTC trials against D's 92, with no held-out successes. Both seeds passed all 20 switches. Their A1 outcomes were 61/84 and 4/84. All 23 and 80 respective failures were undefined-name errors. Their LOGIC-V2 totals of 57 and 47 trailed Joint's 74 and 78. J422 was the only archived adapted Qwen comparator that passed the full A1/text screen.

### Protocol and complete paired tables

The B4 and B5.4b training packs use the same 703 train and 78 validation programs. Only supervised assistant targets count toward each 64,000-label budget. Prompt, distractor and retrieved host tokens have zero loss. Dory used 703 steps with BOS. Qwen used 694 steps with its native non-thinking chat template and no added EOT. Each followed the original masked schedule, cutting the last supervision mask to budget where necessary.

Generation is greedy. The historical Dory caps are 384 knowledge, 512 workflow, 256 Store and supplied A1, and 192 LOGIC-V2. Qwen uses 1,024 for each. These differences and the tokenizers limit direct cross-model comparisons. One generated graph program has to work under two result orders. Archived trial identities, checkpoints and scores were checked before reuse. Older Dory K4 controls lacking A1 received that evaluation. All K1 generation used a true K1 model call. The K4 and Qwen panels also include the 50 original plus 50 supplemental four-hop problems. Both atomic letter forms enter forced scoring. Qwen uses its native chat prefix followed by the same answer cue. K4 Frozen and D422 reused verified pointer logs.

The 32 endpoints include controls and rate screens. Each has two matching CPU replays of the program trials. The one-space diagnostic found no eligible edits on these 32 endpoints and changed no score. The standalone O repeats on both backbones and SO repeats on K4 have identical learned tensors and decisions. The tables retain both seeds.

O is a readout offset, SO adds S0 to O, OD adds D to O and J combines S0 with D. Numbers on fits denote seeds. Standalone S0 uses seed 421. Dory uses 1e-4 for S0 and D. Qwen uses 1e-5 for S0 and 1e-4 for D. Masked validation averages 7,068 Dory or 7,167 Qwen supervised targets over 78 programs. Frozen losses come from the archived evaluations at the corresponding depths.

PTC counts 48 development and 124 evaluation trials. Evaluation includes 40 held-out lookups and workflows plus 84 Store trials. Switch requires both snapshots to pass on each of 20 counterfactuals already included in Store. A1 supplies the record for 84 programs. The Both column counts LOGIC-V2 programs that pass in both result orders.

Text changes subtract the same system’s Frozen NLL over 512 labels per document. The retention gate requires both changes ≤ +0.05 and at least 75/84 on A1. Pointers use 100 four-hop questions. Unparsed generations include refusals. A cap can still yield a parsed letter. The gold margin subtracts the highest competing score. Intervals use 20,000 paired percentile bootstrap draws over 32 documents or 100 questions using NumPy default_rng(421). They condition on each fit.

W/L (p) counts wins and losses of the first fit. Values use exact two-sided McNemar tests by item. Group tests sign each group’s net pass change, omit ties and use the exact two-sided sign test. All ties give p = 1. The tests are exploratory and unadjusted. LOGIC-V2 groups are eight family × hop cells. A1 groups use catalog property. PTC uses 12 procedure templates, including one for Store, or five splits. A single group always gives p = 1.

The separate whitespace diagnostic inserts one ASCII space before `?value` after an adjacent `wdt:` property, using the uniform replay rule. Diagnostics leave all official counts intact.

### Dory K4

All standalone O rates failed retention. **3e-6** was the lowest tested rate. O422 and the offset combinations use this rate. Each O421 row lists its own screening rate.

| Fit | Masked NLL | PTC /172 | Eval /124 | Held /40 | Store /84 | Switch /20 | A1 /84 | Reach /40 | Join /40 | Both /80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0.68509200 | 2 | 2 | 0 | 2 | 1 | 84 | 40 | 8 | 48 |
| S0 | 0.00094390 | 48 | 36 | 2 | 34 | 12 | 84 | 40 | 31 | 71 |
| D421 | 0.00142783 | 82 | 62 | 8 | 54 | 18 | 84 | 40 | 5 | 45 |
| D422 | 0.00332288 | 58 | 38 | 3 | 35 | 12 | 84 | 40 | 7 | 47 |
| J421 | 0.00067999 | 85 | 63 | 6 | 57 | 19 | 84 | 40 | 39 | 79 |
| J422 | 0.00160046 | 83 | 56 | 1 | 55 | 18 | 84 | 40 | 36 | 76 |
| O421 at 3e-5 | 0.00017381 | 75 | 48 | 0 | 48 | 16 | 84 | 40 | 21 | 61 |
| O421 at 1e-5 | 0.00173140 | 73 | 54 | 0 | 54 | 19 | 84 | 40 | 13 | 53 |
| O421 at 3e-6 | 0.13443813 | 49 | 33 | 1 | 32 | 12 | 84 | 40 | 24 | 64 |
| O422 | 0.13443813 | 49 | 33 | 1 | 32 | 12 | 84 | 40 | 24 | 64 |
| SO421 | 0.00018141 | 39 | 27 | 3 | 24 | 7 | 84 | 40 | 39 | 79 |
| SO422 | 0.00018141 | 39 | 27 | 3 | 24 | 7 | 84 | 40 | 39 | 79 |
| OD421 | 0.00003630 | 75 | 52 | 1 | 51 | 17 | 84 | 40 | 0 | 40 |
| OD422 | 0.00010075 | 87 | 60 | 0 | 60 | 20 | 84 | 40 | 0 | 40 |

| Fit | Bare NLL | Δ bare [95%] | BOS NLL | Δ BOS [95%] | Gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2.75325 | — | 2.74575 | — | Pass |
| S0 | 2.88804 | +0.13479 [+0.11049, +0.16111] | 3.08963 | +0.34388 [+0.30829, +0.38014] | Fail |
| D421 | 2.83315 | +0.07990 [+0.06584, +0.09643] | 2.82955 | +0.08379 [+0.06940, +0.10022] | Fail |
| D422 | 2.83364 | +0.08039 [+0.06500, +0.09891] | 2.83124 | +0.08549 [+0.06974, +0.10395] | Fail |
| J421 | 2.87800 | +0.12475 [+0.10684, +0.14458] | 3.01502 | +0.26926 [+0.23848, +0.30084] | Fail |
| J422 | 2.90831 | +0.15506 [+0.13291, +0.17885] | 3.03589 | +0.29013 [+0.25232, +0.32969] | Fail |
| O421 at 3e-5 | 3.19869 | +0.44544 [+0.39883, +0.49229] | 3.21839 | +0.47263 [+0.42162, +0.52422] | Fail |
| O421 at 1e-5 | 3.03801 | +0.28477 [+0.25092, +0.31964] | 3.04249 | +0.29674 [+0.25829, +0.33586] | Fail |
| O421 at 3e-6 | 2.83216 | +0.07891 [+0.06892, +0.08962] | 2.82756 | +0.08181 [+0.07089, +0.09341] | Fail |
| O422 | 2.83216 | +0.07891 [+0.06892, +0.08962] | 2.82756 | +0.08181 [+0.07089, +0.09341] | Fail |
| SO421 | 3.00583 | +0.25259 [+0.21440, +0.29272] | 3.31952 | +0.57377 [+0.52305, +0.62483] | Fail |
| SO422 | 3.00583 | +0.25259 [+0.21440, +0.29272] | 3.31952 | +0.57377 [+0.52305, +0.62483] | Fail |
| OD421 | 2.86155 | +0.10830 [+0.08885, +0.13113] | 2.86075 | +0.11500 [+0.09413, +0.13865] | Fail |
| OD422 | 2.89055 | +0.13731 [+0.11358, +0.16439] | 2.89491 | +0.14916 [+0.12249, +0.17874] | Fail |

| Four hops /100 | Forced | Generated | Unparsed | Refused | Caps | Gold margin | Δ vs Frozen [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 36 | 39 | 0 | 0 | 0 | -0.1813 | — |
| S0 | 52 | 52 | 0 | 0 | 0 | 0.2775 | +0.4588 [+0.3150, +0.6013] |
| D421 | 46 | 43 | 0 | 0 | 0 | -0.0788 | +0.1025 [-0.3750, +0.5813] |
| D422 | 43 | 44 | 0 | 0 | 0 | -0.4588 | -0.2775 [-0.7537, +0.1913] |
| J421 | 45 | 46 | 0 | 0 | 0 | -0.0713 | +0.1100 [-0.2300, +0.4450] |
| J422 | 46 | 45 | 0 | 0 | 0 | -0.1525 | +0.0288 [-0.2912, +0.3463] |
| O421 at 3e-5 | 40 | 40 | 0 | 0 | 0 | -1.0088 | -0.8275 [-1.7812, +0.1225] |
| O421 at 1e-5 | 54 | 53 | 0 | 0 | 0 | 0.4300 | +0.6113 [+0.1700, +1.0463] |
| O421 at 3e-6 | 50 | 48 | 0 | 0 | 0 | 0.1525 | +0.3338 [+0.1450, +0.5188] |
| O422 | 50 | 48 | 0 | 0 | 0 | 0.1525 | +0.3338 [+0.1450, +0.5188] |
| SO421 | 43 | 45 | 0 | 0 | 0 | -0.1175 | +0.0638 [-0.1012, +0.2275] |
| SO422 | 43 | 45 | 0 | 0 | 0 | -0.1175 | +0.0638 [-0.1012, +0.2275] |
| OD421 | 42 | 43 | 0 | 0 | 0 | -0.6275 | -0.4462 [-1.1550, +0.2600] |
| OD422 | 37 | 37 | 0 | 0 | 0 | -0.6612 | -0.4800 [-1.2375, +0.2750] |

<details>
<summary>PTC components, result orders and failure counts</summary>

| Fit | Dev /48 | Held lookup /24 | Held flow /16 | PopQA /20 | USGS /24 | Switch worlds /40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0 | 0 | 0 | 0 | 0 | 2 |
| S0 | 12 | 2 | 0 | 10 | 0 | 24 |
| D421 | 20 | 6 | 2 | 18 | 0 | 36 |
| D422 | 20 | 3 | 0 | 11 | 0 | 24 |
| J421 | 22 | 2 | 4 | 19 | 0 | 38 |
| J422 | 27 | 1 | 0 | 19 | 0 | 36 |
| O421 at 3e-5 | 27 | 0 | 0 | 16 | 0 | 32 |
| O421 at 1e-5 | 19 | 0 | 0 | 16 | 0 | 38 |
| O421 at 3e-6 | 16 | 1 | 0 | 8 | 0 | 24 |
| O422 | 16 | 1 | 0 | 8 | 0 | 24 |
| SO421 | 12 | 3 | 0 | 10 | 0 | 14 |
| SO422 | 12 | 3 | 0 | 10 | 0 | 14 |
| OD421 | 23 | 1 | 0 | 17 | 0 | 34 |
| OD422 | 27 | 0 | 0 | 20 | 0 | 40 |

The first two columns count LOGIC-V2 passes by result order. The rest cover only the 40 joins. A program can contain an `.equals()` call and fail before reaching it. Sites count parsed call expressions. Faults require the unavailable-function VM error at a matching call location. Grounding and faults show normal / reversed order.

| Fit | Normal /80 | Reversed /80 | Parse errors | Programs with call | Sites | Faults | Grounded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 48 | 48 | 6 | 0 | 0 | 0 / 0 | 32 / 32 |
| S0 | 71 | 71 | 0 | 7 | 7 | 4 / 4 | 40 / 40 |
| D421 | 45 | 45 | 0 | 35 | 35 | 35 / 35 | 40 / 40 |
| D422 | 47 | 47 | 0 | 33 | 33 | 29 / 29 | 40 / 40 |
| J421 | 79 | 79 | 0 | 0 | 0 | 0 / 0 | 40 / 40 |
| J422 | 76 | 76 | 0 | 4 | 4 | 4 / 4 | 40 / 40 |
| O421 at 3e-5 | 61 | 61 | 0 | 10 | 10 | 10 / 10 | 40 / 40 |
| O421 at 1e-5 | 53 | 53 | 0 | 8 | 8 | 8 / 8 | 40 / 40 |
| O421 at 3e-6 | 64 | 64 | 0 | 0 | 0 | 0 / 0 | 40 / 40 |
| O422 | 64 | 64 | 0 | 0 | 0 | 0 / 0 | 40 / 40 |
| SO421 | 79 | 80 | 0 | 0 | 0 | 0 / 0 | 40 / 40 |
| SO422 | 79 | 80 | 0 | 0 | 0 | 0 / 0 | 40 / 40 |
| OD421 | 40 | 40 | 0 | 40 | 40 | 40 / 40 | 40 / 40 |
| OD422 | 40 | 40 | 0 | 40 | 40 | 40 / 40 | 40 / 40 |

Caps are included in runtime or budget. Syntax includes extraction failures. Schema includes grounding and state includes minefield violations. A1 uses the supplied-record grader. A completed incorrect return is a wrong answer.

| Fit | Panel | Caps | Syntax | Runtime | Schema | State | Wrong | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | PTC | 4 | 79 | 12 | 49 | 22 | 8 | 2 |
| Frozen | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Frozen | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Frozen | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Frozen | Join normal | 8 | 0 | 8 | 20 | 0 | 4 | 8 |
| Frozen | Join reversed | 8 | 0 | 8 | 20 | 0 | 4 | 8 |
| S0 | PTC | 0 | 8 | 49 | 48 | 16 | 3 | 48 |
| S0 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| S0 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0 | Join normal | 0 | 0 | 7 | 0 | 0 | 2 | 31 |
| S0 | Join reversed | 0 | 0 | 7 | 0 | 0 | 2 | 31 |
| D421 | PTC | 2 | 12 | 38 | 27 | 8 | 5 | 82 |
| D421 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| D421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D421 | Join normal | 0 | 0 | 35 | 0 | 0 | 0 | 5 |
| D421 | Join reversed | 0 | 0 | 35 | 0 | 0 | 0 | 5 |
| D422 | PTC | 5 | 8 | 65 | 29 | 8 | 4 | 58 |
| D422 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| D422 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D422 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D422 | Join normal | 0 | 0 | 29 | 4 | 0 | 0 | 7 |
| D422 | Join reversed | 0 | 0 | 29 | 4 | 0 | 0 | 7 |
| J421 | PTC | 3 | 5 | 44 | 28 | 8 | 2 | 85 |
| J421 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| J421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J421 | Join normal | 0 | 0 | 0 | 0 | 0 | 1 | 39 |
| J421 | Join reversed | 0 | 0 | 0 | 0 | 0 | 1 | 39 |
| J422 | PTC | 3 | 10 | 49 | 19 | 6 | 5 | 83 |
| J422 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| J422 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J422 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J422 | Join normal | 0 | 0 | 4 | 0 | 0 | 0 | 36 |
| J422 | Join reversed | 0 | 0 | 4 | 0 | 0 | 0 | 36 |
| O421 at 3e-5 | PTC | 0 | 3 | 58 | 23 | 8 | 5 | 75 |
| O421 at 3e-5 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| O421 at 3e-5 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O421 at 3e-5 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O421 at 3e-5 | Join normal | 0 | 0 | 10 | 0 | 0 | 9 | 21 |
| O421 at 3e-5 | Join reversed | 0 | 0 | 10 | 0 | 0 | 9 | 21 |
| O421 at 1e-5 | PTC | 2 | 9 | 55 | 25 | 6 | 4 | 73 |
| O421 at 1e-5 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| O421 at 1e-5 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O421 at 1e-5 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O421 at 1e-5 | Join normal | 0 | 0 | 8 | 0 | 0 | 19 | 13 |
| O421 at 1e-5 | Join reversed | 0 | 0 | 8 | 0 | 0 | 19 | 13 |
| O421 at 3e-6 | PTC | 1 | 14 | 56 | 31 | 12 | 10 | 49 |
| O421 at 3e-6 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| O421 at 3e-6 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O421 at 3e-6 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O421 at 3e-6 | Join normal | 0 | 0 | 0 | 0 | 0 | 16 | 24 |
| O421 at 3e-6 | Join reversed | 0 | 0 | 0 | 0 | 0 | 16 | 24 |
| O422 | PTC | 1 | 14 | 56 | 31 | 12 | 10 | 49 |
| O422 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| O422 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O422 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O422 | Join normal | 0 | 0 | 0 | 0 | 0 | 16 | 24 |
| O422 | Join reversed | 0 | 0 | 0 | 0 | 0 | 16 | 24 |
| SO421 | PTC | 5 | 4 | 57 | 57 | 10 | 5 | 39 |
| SO421 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| SO421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| SO421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| SO421 | Join normal | 0 | 0 | 0 | 0 | 0 | 1 | 39 |
| SO421 | Join reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| SO422 | PTC | 5 | 4 | 57 | 57 | 10 | 5 | 39 |
| SO422 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| SO422 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| SO422 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| SO422 | Join normal | 0 | 0 | 0 | 0 | 0 | 1 | 39 |
| SO422 | Join reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| OD421 | PTC | 6 | 9 | 56 | 21 | 2 | 9 | 75 |
| OD421 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| OD421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| OD421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| OD421 | Join normal | 0 | 0 | 40 | 0 | 0 | 0 | 0 |
| OD421 | Join reversed | 0 | 0 | 40 | 0 | 0 | 0 | 0 |
| OD422 | PTC | 4 | 13 | 51 | 11 | 6 | 4 | 87 |
| OD422 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| OD422 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| OD422 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| OD422 | Join normal | 0 | 0 | 40 | 0 | 0 | 0 | 0 |
| OD422 | Join reversed | 0 | 0 | 40 | 0 | 0 | 0 | 0 |

</details>

<details>
<summary>LOGIC-V2 and supplied-program paired tests</summary>

| Contrast | Both /80 | Family × hop | Reach /40 | Join /40 | Join by hop | A1 /84 | A1 property |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O421 at 3e-5 vs Frozen | 17/4 (0.00719738) | 4/0 (0.125) | 0/0 (1) | 17/4 (0.00719738) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-5 vs S0 | 5/15 (0.0413895) | 0/4 (0.125) | 0/0 (1) | 5/15 (0.0413895) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-5 vs D421 | 17/1 (0.000144958) | 4/0 (0.125) | 0/0 (1) | 17/1 (0.000144958) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-5 vs D422 | 16/2 (0.00131226) | 4/0 (0.125) | 0/0 (1) | 16/2 (0.00131226) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-5 vs J421 | 0/18 (7.62939e-06) | 0/4 (0.125) | 0/0 (1) | 0/18 (7.62939e-06) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-5 vs J422 | 1/16 (0.000274658) | 0/4 (0.125) | 0/0 (1) | 1/16 (0.000274658) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O421 at 1e-5 vs Frozen | 10/5 (0.301758) | 2/0 (0.5) | 0/0 (1) | 10/5 (0.301758) | 2/0 (0.5) | 0/0 (1) | 0/0 (1) |
| O421 at 1e-5 vs S0 | 3/21 (0.000277162) | 0/4 (0.125) | 0/0 (1) | 3/21 (0.000277162) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O421 at 1e-5 vs D421 | 11/3 (0.057373) | 3/1 (0.625) | 0/0 (1) | 11/3 (0.057373) | 3/1 (0.625) | 0/0 (1) | 0/0 (1) |
| O421 at 1e-5 vs D422 | 8/2 (0.109375) | 3/1 (0.625) | 0/0 (1) | 8/2 (0.109375) | 3/1 (0.625) | 0/0 (1) | 0/0 (1) |
| O421 at 1e-5 vs J421 | 1/27 (2.16067e-07) | 0/4 (0.125) | 0/0 (1) | 1/27 (2.16067e-07) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O421 at 1e-5 vs J422 | 4/27 (3.39532e-05) | 0/4 (0.125) | 0/0 (1) | 4/27 (3.39532e-05) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-6 vs Frozen | 19/3 (0.000855446) | 4/0 (0.125) | 0/0 (1) | 19/3 (0.000855446) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-6 vs S0 | 5/12 (0.143463) | 0/4 (0.125) | 0/0 (1) | 5/12 (0.143463) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-6 vs D421 | 20/1 (2.09808e-05) | 4/0 (0.125) | 0/0 (1) | 20/1 (2.09808e-05) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-6 vs D422 | 19/2 (0.000221252) | 3/0 (0.25) | 0/0 (1) | 19/2 (0.000221252) | 3/0 (0.25) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-6 vs J421 | 1/16 (0.000274658) | 0/4 (0.125) | 0/0 (1) | 1/16 (0.000274658) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-6 vs J422 | 4/16 (0.0118179) | 0/4 (0.125) | 0/0 (1) | 4/16 (0.0118179) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O422 vs Frozen | 19/3 (0.000855446) | 4/0 (0.125) | 0/0 (1) | 19/3 (0.000855446) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| O422 vs S0 | 5/12 (0.143463) | 0/4 (0.125) | 0/0 (1) | 5/12 (0.143463) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O422 vs D421 | 20/1 (2.09808e-05) | 4/0 (0.125) | 0/0 (1) | 20/1 (2.09808e-05) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| O422 vs D422 | 19/2 (0.000221252) | 3/0 (0.25) | 0/0 (1) | 19/2 (0.000221252) | 3/0 (0.25) | 0/0 (1) | 0/0 (1) |
| O422 vs J421 | 1/16 (0.000274658) | 0/4 (0.125) | 0/0 (1) | 1/16 (0.000274658) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O422 vs J422 | 4/16 (0.0118179) | 0/4 (0.125) | 0/0 (1) | 4/16 (0.0118179) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| SO421 vs Frozen | 31/0 (9.31323e-10) | 4/0 (0.125) | 0/0 (1) | 31/0 (9.31323e-10) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| SO421 vs S0 | 9/1 (0.0214844) | 4/0 (0.125) | 0/0 (1) | 9/1 (0.0214844) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| SO421 vs D421 | 34/0 (1.16415e-10) | 4/0 (0.125) | 0/0 (1) | 34/0 (1.16415e-10) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| SO421 vs D422 | 32/0 (4.65661e-10) | 4/0 (0.125) | 0/0 (1) | 32/0 (4.65661e-10) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| SO421 vs J421 | 1/1 (1) | 1/1 (1) | 0/0 (1) | 1/1 (1) | 1/1 (1) | 0/0 (1) | 0/0 (1) |
| SO421 vs J422 | 4/1 (0.375) | 2/1 (1) | 0/0 (1) | 4/1 (0.375) | 2/1 (1) | 0/0 (1) | 0/0 (1) |
| SO421 vs O421 at 3e-6 | 16/1 (0.000274658) | 4/0 (0.125) | 0/0 (1) | 16/1 (0.000274658) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| SO422 vs Frozen | 31/0 (9.31323e-10) | 4/0 (0.125) | 0/0 (1) | 31/0 (9.31323e-10) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| SO422 vs S0 | 9/1 (0.0214844) | 4/0 (0.125) | 0/0 (1) | 9/1 (0.0214844) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| SO422 vs D421 | 34/0 (1.16415e-10) | 4/0 (0.125) | 0/0 (1) | 34/0 (1.16415e-10) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| SO422 vs D422 | 32/0 (4.65661e-10) | 4/0 (0.125) | 0/0 (1) | 32/0 (4.65661e-10) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| SO422 vs J421 | 1/1 (1) | 1/1 (1) | 0/0 (1) | 1/1 (1) | 1/1 (1) | 0/0 (1) | 0/0 (1) |
| SO422 vs J422 | 4/1 (0.375) | 2/1 (1) | 0/0 (1) | 4/1 (0.375) | 2/1 (1) | 0/0 (1) | 0/0 (1) |
| SO422 vs O422 | 16/1 (0.000274658) | 4/0 (0.125) | 0/0 (1) | 16/1 (0.000274658) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| OD421 vs Frozen | 0/8 (0.0078125) | 0/4 (0.125) | 0/0 (1) | 0/8 (0.0078125) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD421 vs S0 | 0/31 (9.31323e-10) | 0/4 (0.125) | 0/0 (1) | 0/31 (9.31323e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD421 vs D421 | 0/5 (0.0625) | 0/2 (0.5) | 0/0 (1) | 0/5 (0.0625) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) |
| OD421 vs D422 | 0/7 (0.015625) | 0/3 (0.25) | 0/0 (1) | 0/7 (0.015625) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| OD421 vs J421 | 0/39 (3.63798e-12) | 0/4 (0.125) | 0/0 (1) | 0/39 (3.63798e-12) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD421 vs J422 | 0/36 (2.91038e-11) | 0/4 (0.125) | 0/0 (1) | 0/36 (2.91038e-11) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD421 vs O421 at 3e-6 | 0/24 (1.19209e-07) | 0/4 (0.125) | 0/0 (1) | 0/24 (1.19209e-07) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD422 vs Frozen | 0/8 (0.0078125) | 0/4 (0.125) | 0/0 (1) | 0/8 (0.0078125) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD422 vs S0 | 0/31 (9.31323e-10) | 0/4 (0.125) | 0/0 (1) | 0/31 (9.31323e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD422 vs D421 | 0/5 (0.0625) | 0/2 (0.5) | 0/0 (1) | 0/5 (0.0625) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) |
| OD422 vs D422 | 0/7 (0.015625) | 0/3 (0.25) | 0/0 (1) | 0/7 (0.015625) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| OD422 vs J421 | 0/39 (3.63798e-12) | 0/4 (0.125) | 0/0 (1) | 0/39 (3.63798e-12) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD422 vs J422 | 0/36 (2.91038e-11) | 0/4 (0.125) | 0/0 (1) | 0/36 (2.91038e-11) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD422 vs O422 | 0/24 (1.19209e-07) | 0/4 (0.125) | 0/0 (1) | 0/24 (1.19209e-07) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |

</details>

<details>
<summary>PTC paired tests by item, procedure template and split</summary>

**Items**

| Contrast | PTC /172 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: |
| O421 at 3e-5 vs Frozen | 73/0 (2.11758e-22) | 0/0 (1) | 46/0 (2.84217e-14) | 15/0 (6.10352e-05) |
| O421 at 3e-5 vs S0 | 36/9 (6.57466e-05) | 0/2 (0.5) | 19/5 (0.00661075) | 6/2 (0.289062) |
| O421 at 3e-5 vs D421 | 12/19 (0.281042) | 0/8 (0.0078125) | 4/10 (0.179565) | 1/3 (0.625) |
| O421 at 3e-5 vs D422 | 29/12 (0.0115078) | 0/3 (0.25) | 21/8 (0.0241195) | 7/3 (0.34375) |
| O421 at 3e-5 vs J421 | 10/20 (0.0987371) | 0/6 (0.03125) | 3/12 (0.0351562) | 1/4 (0.375) |
| O421 at 3e-5 vs J422 | 7/15 (0.133801) | 0/1 (1) | 5/12 (0.143463) | 2/4 (0.6875) |
| O421 at 1e-5 vs Frozen | 71/0 (8.47033e-22) | 0/0 (1) | 52/0 (4.44089e-16) | 18/0 (7.62939e-06) |
| O421 at 1e-5 vs S0 | 32/7 (7.02548e-05) | 0/2 (0.5) | 23/3 (8.79765e-05) | 8/1 (0.0390625) |
| O421 at 1e-5 vs D421 | 15/24 (0.199591) | 0/8 (0.0078125) | 6/6 (1) | 2/1 (1) |
| O421 at 1e-5 vs D422 | 32/17 (0.0443842) | 0/3 (0.25) | 23/4 (0.000310749) | 8/1 (0.0390625) |
| O421 at 1e-5 vs J421 | 11/23 (0.0576127) | 0/6 (0.03125) | 3/6 (0.507812) | 1/1 (1) |
| O421 at 1e-5 vs J422 | 6/16 (0.0524788) | 0/1 (1) | 4/5 (1) | 2/1 (1) |
| O421 at 3e-6 vs Frozen | 47/0 (1.42109e-14) | 1/0 (1) | 30/0 (1.86265e-09) | 11/0 (0.000976562) |
| O421 at 3e-6 vs S0 | 22/21 (1) | 0/1 (1) | 15/17 (0.86005) | 6/6 (1) |
| O421 at 3e-6 vs D421 | 12/45 (1.31274e-05) | 0/7 (0.015625) | 3/25 (2.74405e-05) | 1/7 (0.0703125) |
| O421 at 3e-6 vs D422 | 25/34 (0.297595) | 1/3 (0.625) | 15/18 (0.728332) | 5/5 (1) |
| O421 at 3e-6 vs J421 | 9/45 (7.28843e-07) | 1/6 (0.125) | 0/25 (5.96046e-08) | 0/7 (0.015625) |
| O421 at 3e-6 vs J422 | 8/42 (1.16356e-06) | 1/1 (1) | 5/28 (6.61877e-05) | 2/8 (0.109375) |
| O422 vs Frozen | 47/0 (1.42109e-14) | 1/0 (1) | 30/0 (1.86265e-09) | 11/0 (0.000976562) |
| O422 vs S0 | 22/21 (1) | 0/1 (1) | 15/17 (0.86005) | 6/6 (1) |
| O422 vs D421 | 12/45 (1.31274e-05) | 0/7 (0.015625) | 3/25 (2.74405e-05) | 1/7 (0.0703125) |
| O422 vs D422 | 25/34 (0.297595) | 1/3 (0.625) | 15/18 (0.728332) | 5/5 (1) |
| O422 vs J421 | 9/45 (7.28843e-07) | 1/6 (0.125) | 0/25 (5.96046e-08) | 0/7 (0.015625) |
| O422 vs J422 | 8/42 (1.16356e-06) | 1/1 (1) | 5/28 (6.61877e-05) | 2/8 (0.109375) |
| SO421 vs Frozen | 39/2 (7.83984e-10) | 3/0 (0.25) | 24/2 (1.04904e-05) | 7/1 (0.0703125) |
| SO421 vs S0 | 18/27 (0.232693) | 2/1 (1) | 12/22 (0.121449) | 3/8 (0.226562) |
| SO421 vs D421 | 6/49 (1.82283e-09) | 1/6 (0.125) | 0/30 (1.86265e-09) | 0/11 (0.000976562) |
| SO421 vs D422 | 15/34 (0.00939924) | 2/2 (1) | 8/19 (0.052239) | 2/7 (0.179688) |
| SO421 vs J421 | 5/51 (1.17029e-10) | 1/4 (0.375) | 0/33 (2.32831e-10) | 0/12 (0.000488281) |
| SO421 vs J422 | 5/49 (3.89139e-10) | 2/0 (0.5) | 2/33 (3.6729e-08) | 1/12 (0.00341797) |
| SO421 vs O421 at 3e-6 | 15/25 (0.15386) | 2/0 (0.5) | 9/17 (0.168638) | 2/7 (0.179688) |
| SO422 vs Frozen | 39/2 (7.83984e-10) | 3/0 (0.25) | 24/2 (1.04904e-05) | 7/1 (0.0703125) |
| SO422 vs S0 | 18/27 (0.232693) | 2/1 (1) | 12/22 (0.121449) | 3/8 (0.226562) |
| SO422 vs D421 | 6/49 (1.82283e-09) | 1/6 (0.125) | 0/30 (1.86265e-09) | 0/11 (0.000976562) |
| SO422 vs D422 | 15/34 (0.00939924) | 2/2 (1) | 8/19 (0.052239) | 2/7 (0.179688) |
| SO422 vs J421 | 5/51 (1.17029e-10) | 1/4 (0.375) | 0/33 (2.32831e-10) | 0/12 (0.000488281) |
| SO422 vs J422 | 5/49 (3.89139e-10) | 2/0 (0.5) | 2/33 (3.6729e-08) | 1/12 (0.00341797) |
| SO422 vs O422 | 15/25 (0.15386) | 2/0 (0.5) | 9/17 (0.168638) | 2/7 (0.179688) |
| OD421 vs Frozen | 73/0 (2.11758e-22) | 1/0 (1) | 49/0 (3.55271e-15) | 16/0 (3.05176e-05) |
| OD421 vs S0 | 34/7 (2.53208e-05) | 1/2 (1) | 17/0 (1.52588e-05) | 5/0 (0.0625) |
| OD421 vs D421 | 8/15 (0.21004) | 0/7 (0.015625) | 4/7 (0.548828) | 1/2 (1) |
| OD421 vs D422 | 28/11 (0.0094753) | 0/2 (0.5) | 24/8 (0.00700037) | 8/3 (0.226562) |
| OD421 vs J421 | 6/16 (0.0524788) | 0/5 (0.0625) | 3/9 (0.145996) | 1/3 (0.625) |
| OD421 vs J422 | 7/15 (0.133801) | 0/0 (1) | 5/9 (0.42395) | 2/3 (1) |
| OD421 vs O421 at 3e-6 | 36/10 (0.000156417) | 1/1 (1) | 23/4 (0.000310749) | 6/1 (0.125) |
| OD422 vs Frozen | 85/0 (5.16988e-26) | 0/0 (1) | 58/0 (6.93889e-18) | 19/0 (3.8147e-06) |
| OD422 vs S0 | 44/5 (7.59716e-09) | 0/2 (0.5) | 26/0 (2.98023e-08) | 8/0 (0.0078125) |
| OD422 vs D421 | 14/9 (0.404873) | 0/8 (0.0078125) | 6/0 (0.03125) | 2/0 (0.5) |
| OD422 vs D422 | 33/4 (1.08439e-06) | 0/3 (0.25) | 25/0 (5.96046e-08) | 8/0 (0.0078125) |
| OD422 vs J421 | 10/8 (0.814529) | 0/6 (0.03125) | 3/0 (0.25) | 1/0 (1) |
| OD422 vs J422 | 8/4 (0.387695) | 0/1 (1) | 5/0 (0.0625) | 2/0 (0.5) |
| OD422 vs O422 | 42/4 (5.10019e-09) | 0/1 (1) | 28/0 (7.45058e-09) | 8/0 (0.0078125) |

**Procedure templates**

| Contrast | PTC /172 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: |
| O421 at 3e-5 vs Frozen | 6/0 (0.03125) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| O421 at 3e-5 vs S0 | 4/3 (1) | 0/1 (1) | 1/0 (1) | 1/0 (1) |
| O421 at 3e-5 vs D421 | 2/3 (1) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) |
| O421 at 3e-5 vs D422 | 3/2 (1) | 0/2 (0.5) | 1/0 (1) | 1/0 (1) |
| O421 at 3e-5 vs J421 | 2/6 (0.289062) | 0/4 (0.125) | 0/1 (1) | 0/1 (1) |
| O421 at 3e-5 vs J422 | 1/3 (0.625) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 1e-5 vs Frozen | 6/0 (0.03125) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| O421 at 1e-5 vs S0 | 4/2 (0.6875) | 0/1 (1) | 1/0 (1) | 1/0 (1) |
| O421 at 1e-5 vs D421 | 2/5 (0.453125) | 0/2 (0.5) | 0/0 (1) | 1/0 (1) |
| O421 at 1e-5 vs D422 | 3/5 (0.726562) | 0/2 (0.5) | 1/0 (1) | 1/0 (1) |
| O421 at 1e-5 vs J421 | 2/8 (0.109375) | 0/4 (0.125) | 0/1 (1) | 0/0 (1) |
| O421 at 1e-5 vs J422 | 2/5 (0.453125) | 0/1 (1) | 0/1 (1) | 1/0 (1) |
| O421 at 3e-6 vs Frozen | 5/0 (0.0625) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| O421 at 3e-6 vs S0 | 2/4 (0.6875) | 0/1 (1) | 0/1 (1) | 0/0 (1) |
| O421 at 3e-6 vs D421 | 1/7 (0.0703125) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) |
| O421 at 3e-6 vs D422 | 1/7 (0.0703125) | 0/2 (0.5) | 0/1 (1) | 0/0 (1) |
| O421 at 3e-6 vs J421 | 1/8 (0.0390625) | 0/3 (0.25) | 0/1 (1) | 0/1 (1) |
| O421 at 3e-6 vs J422 | 1/5 (0.21875) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| O422 vs Frozen | 5/0 (0.0625) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| O422 vs S0 | 2/4 (0.6875) | 0/1 (1) | 0/1 (1) | 0/0 (1) |
| O422 vs D421 | 1/7 (0.0703125) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) |
| O422 vs D422 | 1/7 (0.0703125) | 0/2 (0.5) | 0/1 (1) | 0/0 (1) |
| O422 vs J421 | 1/8 (0.0390625) | 0/3 (0.25) | 0/1 (1) | 0/1 (1) |
| O422 vs J422 | 1/5 (0.21875) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| SO421 vs Frozen | 7/0 (0.015625) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) |
| SO421 vs S0 | 2/3 (1) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| SO421 vs D421 | 2/5 (0.453125) | 1/2 (1) | 0/1 (1) | 0/1 (1) |
| SO421 vs D422 | 1/3 (0.625) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| SO421 vs J421 | 2/6 (0.289062) | 1/2 (1) | 0/1 (1) | 0/1 (1) |
| SO421 vs J422 | 2/5 (0.453125) | 2/0 (0.5) | 0/1 (1) | 0/1 (1) |
| SO421 vs O421 at 3e-6 | 4/3 (1) | 2/0 (0.5) | 0/1 (1) | 0/1 (1) |
| SO422 vs Frozen | 7/0 (0.015625) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) |
| SO422 vs S0 | 2/3 (1) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| SO422 vs D421 | 2/5 (0.453125) | 1/2 (1) | 0/1 (1) | 0/1 (1) |
| SO422 vs D422 | 1/3 (0.625) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| SO422 vs J421 | 2/6 (0.289062) | 1/2 (1) | 0/1 (1) | 0/1 (1) |
| SO422 vs J422 | 2/5 (0.453125) | 2/0 (0.5) | 0/1 (1) | 0/1 (1) |
| SO422 vs O422 | 4/3 (1) | 2/0 (0.5) | 0/1 (1) | 0/1 (1) |
| OD421 vs Frozen | 7/0 (0.015625) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| OD421 vs S0 | 3/3 (1) | 0/1 (1) | 1/0 (1) | 1/0 (1) |
| OD421 vs D421 | 1/3 (0.625) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) |
| OD421 vs D422 | 2/2 (1) | 0/2 (0.5) | 1/0 (1) | 1/0 (1) |
| OD421 vs J421 | 1/5 (0.21875) | 0/3 (0.25) | 0/1 (1) | 0/1 (1) |
| OD421 vs J422 | 0/3 (0.25) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| OD421 vs O421 at 3e-6 | 5/1 (0.21875) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| OD422 vs Frozen | 7/0 (0.015625) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| OD422 vs S0 | 5/3 (0.726562) | 0/1 (1) | 1/0 (1) | 1/0 (1) |
| OD422 vs D421 | 4/2 (0.6875) | 0/2 (0.5) | 1/0 (1) | 1/0 (1) |
| OD422 vs D422 | 4/2 (0.6875) | 0/2 (0.5) | 1/0 (1) | 1/0 (1) |
| OD422 vs J421 | 4/5 (1) | 0/4 (0.125) | 1/0 (1) | 1/0 (1) |
| OD422 vs J422 | 3/3 (1) | 0/1 (1) | 1/0 (1) | 1/0 (1) |
| OD422 vs O422 | 6/2 (0.289062) | 0/1 (1) | 1/0 (1) | 1/0 (1) |

**Splits**

| Contrast | PTC /172 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: |
| O421 at 3e-5 vs Frozen | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| O421 at 3e-5 vs S0 | 3/1 (0.625) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| O421 at 3e-5 vs D421 | 1/3 (0.625) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 3e-5 vs D422 | 3/1 (0.625) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| O421 at 3e-5 vs J421 | 1/3 (0.625) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 3e-5 vs J422 | 0/3 (0.25) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 1e-5 vs Frozen | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| O421 at 1e-5 vs S0 | 3/1 (0.625) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| O421 at 1e-5 vs D421 | 1/3 (0.625) | 0/1 (1) | 1/1 (1) | 1/0 (1) |
| O421 at 1e-5 vs D422 | 2/2 (1) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| O421 at 1e-5 vs J421 | 0/3 (0.25) | 0/1 (1) | 0/1 (1) | 0/0 (1) |
| O421 at 1e-5 vs J422 | 1/3 (0.625) | 0/1 (1) | 1/1 (1) | 1/0 (1) |
| O421 at 3e-6 vs Frozen | 4/0 (0.125) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| O421 at 3e-6 vs S0 | 1/2 (1) | 0/1 (1) | 0/1 (1) | 0/0 (1) |
| O421 at 3e-6 vs D421 | 0/4 (0.125) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 3e-6 vs D422 | 0/3 (0.25) | 0/1 (1) | 0/1 (1) | 0/0 (1) |
| O421 at 3e-6 vs J421 | 0/4 (0.125) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 3e-6 vs J422 | 0/3 (0.25) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O422 vs Frozen | 4/0 (0.125) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| O422 vs S0 | 1/2 (1) | 0/1 (1) | 0/1 (1) | 0/0 (1) |
| O422 vs D421 | 0/4 (0.125) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| O422 vs D422 | 0/3 (0.25) | 0/1 (1) | 0/1 (1) | 0/0 (1) |
| O422 vs J421 | 0/4 (0.125) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| O422 vs J422 | 0/3 (0.25) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| SO421 vs Frozen | 4/0 (0.125) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| SO421 vs S0 | 1/1 (1) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| SO421 vs D421 | 0/4 (0.125) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| SO421 vs D422 | 0/3 (0.25) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| SO421 vs J421 | 0/4 (0.125) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| SO421 vs J422 | 1/3 (0.625) | 1/0 (1) | 0/2 (0.5) | 0/1 (1) |
| SO421 vs O421 at 3e-6 | 2/2 (1) | 1/0 (1) | 1/1 (1) | 0/1 (1) |
| SO422 vs Frozen | 4/0 (0.125) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| SO422 vs S0 | 1/1 (1) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| SO422 vs D421 | 0/4 (0.125) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| SO422 vs D422 | 0/3 (0.25) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| SO422 vs J421 | 0/4 (0.125) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| SO422 vs J422 | 1/3 (0.625) | 1/0 (1) | 0/2 (0.5) | 0/1 (1) |
| SO422 vs O422 | 2/2 (1) | 1/0 (1) | 1/1 (1) | 0/1 (1) |
| OD421 vs Frozen | 4/0 (0.125) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| OD421 vs S0 | 3/1 (0.625) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| OD421 vs D421 | 1/3 (0.625) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| OD421 vs D422 | 3/1 (0.625) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| OD421 vs J421 | 1/3 (0.625) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| OD421 vs J422 | 0/3 (0.25) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| OD421 vs O421 at 3e-6 | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| OD422 vs Frozen | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| OD422 vs S0 | 3/1 (0.625) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| OD422 vs D421 | 3/1 (0.625) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| OD422 vs D422 | 3/1 (0.625) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| OD422 vs J421 | 3/1 (0.625) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| OD422 vs J422 | 2/1 (1) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| OD422 vs O422 | 3/1 (0.625) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |

</details>

<details>
<summary>Four-hop paired tests and gold-margin changes</summary>

| Contrast | Forced /100 | Generated /100 | Δ margin [95%] |
| --- | ---: | ---: | ---: |
| O421 at 3e-5 vs Frozen | 17/13 (0.584665) | 16/15 (1) | -0.8275 [-1.7812, +0.1225] |
| O421 at 3e-5 vs S0 | 10/22 (0.0501025) | 11/23 (0.0576127) | -1.2862 [-2.2275, -0.3350] |
| O421 at 3e-5 vs D421 | 13/19 (0.377086) | 14/17 (0.7201) | -0.9300 [-1.8525, +0.0175] |
| O421 at 3e-5 vs D422 | 13/16 (0.711071) | 13/17 (0.584665) | -0.5500 [-1.4350, +0.3287] |
| O421 at 3e-5 vs J421 | 13/18 (0.47313) | 13/19 (0.377086) | -0.9375 [-1.8101, -0.0562] |
| O421 at 3e-5 vs J422 | 10/16 (0.32694) | 11/16 (0.442068) | -0.8562 [-1.6887, -0.0063] |
| O421 at 1e-5 vs Frozen | 20/2 (0.000121117) | 18/4 (0.00434351) | +0.6113 [+0.1700, +1.0463] |
| O421 at 1e-5 vs S0 | 10/8 (0.814529) | 10/9 (1) | +0.1525 [-0.2562, +0.5625] |
| O421 at 1e-5 vs D421 | 14/6 (0.115318) | 16/6 (0.0524788) | +0.5087 [+0.0312, +0.9962] |
| O421 at 1e-5 vs D422 | 16/5 (0.0266037) | 14/5 (0.0635681) | +0.8887 [+0.4575, +1.3238] |
| O421 at 1e-5 vs J421 | 14/5 (0.0635681) | 13/6 (0.167068) | +0.5013 [+0.1463, +0.8475] |
| O421 at 1e-5 vs J422 | 12/4 (0.0768127) | 12/4 (0.0768127) | +0.5825 [+0.2263, +0.9413] |
| O421 at 3e-6 vs Frozen | 16/2 (0.00131226) | 11/2 (0.0224609) | +0.3338 [+0.1450, +0.5188] |
| O421 at 3e-6 vs S0 | 6/8 (0.790527) | 4/8 (0.387695) | -0.1250 [-0.3200, +0.0612] |
| O421 at 3e-6 vs D421 | 9/5 (0.42395) | 10/5 (0.301758) | +0.2312 [-0.1800, +0.6487] |
| O421 at 3e-6 vs D422 | 12/5 (0.143463) | 10/6 (0.454498) | +0.6112 [+0.2187, +1.0062] |
| O421 at 3e-6 vs J421 | 10/5 (0.301758) | 9/7 (0.803619) | +0.2237 [-0.0638, +0.5088] |
| O421 at 3e-6 vs J422 | 10/6 (0.454498) | 8/5 (0.581055) | +0.3050 [+0.0312, +0.5762] |
| O422 vs Frozen | 16/2 (0.00131226) | 11/2 (0.0224609) | +0.3338 [+0.1450, +0.5188] |
| O422 vs S0 | 6/8 (0.790527) | 4/8 (0.387695) | -0.1250 [-0.3200, +0.0612] |
| O422 vs D421 | 9/5 (0.42395) | 10/5 (0.301758) | +0.2312 [-0.1800, +0.6487] |
| O422 vs D422 | 12/5 (0.143463) | 10/6 (0.454498) | +0.6112 [+0.2187, +1.0062] |
| O422 vs J421 | 10/5 (0.301758) | 9/7 (0.803619) | +0.2237 [-0.0638, +0.5088] |
| O422 vs J422 | 10/6 (0.454498) | 8/5 (0.581055) | +0.3050 [+0.0312, +0.5762] |
| SO421 vs Frozen | 10/3 (0.0922852) | 9/3 (0.145996) | +0.0638 [-0.1012, +0.2275] |
| SO421 vs S0 | 0/9 (0.00390625) | 1/8 (0.0390625) | -0.3950 [-0.5075, -0.2887] |
| SO421 vs D421 | 7/10 (0.629059) | 9/7 (0.803619) | -0.0388 [-0.5200, +0.4463] |
| SO421 vs D422 | 7/7 (1) | 6/5 (1) | +0.3412 [-0.0950, +0.7788] |
| SO421 vs J421 | 4/6 (0.753906) | 4/5 (1) | -0.0463 [-0.3275, +0.2325] |
| SO421 vs J422 | 4/7 (0.548828) | 5/5 (1) | +0.0350 [-0.2475, +0.3175] |
| SO421 vs O421 at 3e-6 | 3/10 (0.0922852) | 5/8 (0.581055) | -0.2700 [-0.4662, -0.0613] |
| SO422 vs Frozen | 10/3 (0.0922852) | 9/3 (0.145996) | +0.0638 [-0.1012, +0.2275] |
| SO422 vs S0 | 0/9 (0.00390625) | 1/8 (0.0390625) | -0.3950 [-0.5075, -0.2887] |
| SO422 vs D421 | 7/10 (0.629059) | 9/7 (0.803619) | -0.0388 [-0.5200, +0.4463] |
| SO422 vs D422 | 7/7 (1) | 6/5 (1) | +0.3412 [-0.0950, +0.7788] |
| SO422 vs J421 | 4/6 (0.753906) | 4/5 (1) | -0.0463 [-0.3275, +0.2325] |
| SO422 vs J422 | 4/7 (0.548828) | 5/5 (1) | +0.0350 [-0.2475, +0.3175] |
| SO422 vs O422 | 3/10 (0.0922852) | 5/8 (0.581055) | -0.2700 [-0.4662, -0.0613] |
| OD421 vs Frozen | 9/3 (0.145996) | 7/3 (0.34375) | -0.4462 [-1.1550, +0.2600] |
| OD421 vs S0 | 4/14 (0.0308838) | 4/13 (0.0490417) | -0.9050 [-1.5875, -0.2125] |
| OD421 vs D421 | 4/8 (0.387695) | 6/6 (1) | -0.5487 [-0.9362, -0.1725] |
| OD421 vs D422 | 4/5 (1) | 4/5 (1) | -0.1687 [-0.5575, +0.2137] |
| OD421 vs J421 | 6/9 (0.607239) | 5/8 (0.581055) | -0.5562 [-1.0825, -0.0337] |
| OD421 vs J422 | 6/10 (0.454498) | 6/8 (0.790527) | -0.4750 [-0.9950, +0.0400] |
| OD421 vs O421 at 3e-6 | 3/11 (0.057373) | 4/9 (0.266846) | -0.7800 [-1.3862, -0.1675] |
| OD422 vs Frozen | 5/4 (1) | 4/6 (0.753906) | -0.4800 [-1.2375, +0.2750] |
| OD422 vs S0 | 2/17 (0.000728607) | 2/17 (0.000728607) | -0.9387 [-1.6737, -0.2062] |
| OD422 vs D421 | 1/10 (0.0117188) | 2/8 (0.109375) | -0.5825 [-1.0525, -0.1262] |
| OD422 vs D422 | 1/7 (0.0703125) | 1/8 (0.0390625) | -0.2025 [-0.6225, +0.2150] |
| OD422 vs J421 | 3/11 (0.057373) | 3/12 (0.0351562) | -0.5900 [-1.1412, -0.0350] |
| OD422 vs J422 | 3/12 (0.0351562) | 3/11 (0.057373) | -0.5087 [-1.0450, +0.0238] |
| OD422 vs O422 | 2/15 (0.00234985) | 2/13 (0.00738525) | -0.8137 [-1.4775, -0.1600] |

</details>

<details>
<summary>Uniform one-space diagnostic, separate from official scores</summary>

| Fit | Edited scripts /136 | Edited trials | Reached | Accepted | Gain | Loss | Official | Replay | Held | Store | Switch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 0 | 2 | 1 |
| S0 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 48 | 2 | 34 | 12 |
| D421 | 0 | 0 | 0 | 0 | 0 | 0 | 82 | 82 | 8 | 54 | 18 |
| D422 | 0 | 0 | 0 | 0 | 0 | 0 | 58 | 58 | 3 | 35 | 12 |
| J421 | 0 | 0 | 0 | 0 | 0 | 0 | 85 | 85 | 6 | 57 | 19 |
| J422 | 0 | 0 | 0 | 0 | 0 | 0 | 83 | 83 | 1 | 55 | 18 |
| O421 at 3e-5 | 0 | 0 | 0 | 0 | 0 | 0 | 75 | 75 | 0 | 48 | 16 |
| O421 at 1e-5 | 0 | 0 | 0 | 0 | 0 | 0 | 73 | 73 | 0 | 54 | 19 |
| O421 at 3e-6 | 0 | 0 | 0 | 0 | 0 | 0 | 49 | 49 | 1 | 32 | 12 |
| O422 | 0 | 0 | 0 | 0 | 0 | 0 | 49 | 49 | 1 | 32 | 12 |
| SO421 | 0 | 0 | 0 | 0 | 0 | 0 | 39 | 39 | 3 | 24 | 7 |
| SO422 | 0 | 0 | 0 | 0 | 0 | 0 | 39 | 39 | 3 | 24 | 7 |
| OD421 | 0 | 0 | 0 | 0 | 0 | 0 | 75 | 75 | 1 | 51 | 17 |
| OD422 | 0 | 0 | 0 | 0 | 0 | 0 | 87 | 87 | 0 | 60 | 20 |

</details>

### Qwen3.5-4B

Standalone O passed the retention gate at **3e-6**. O422 and the offset combinations use this rate. Each O421 row lists its own screening rate.

| Fit | Masked NLL | PTC /172 | Eval /124 | Held /40 | Store /84 | Switch /20 | A1 /84 | Reach /40 | Join /40 | Both /80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0.68749922 | 0 | 0 | 0 | 0 | 0 | 84 | 31 | 32 | 63 |
| S0 | 0.00005788 | 48 | 32 | 0 | 32 | 10 | 73 | 40 | 25 | 65 |
| D421 | 0.00004742 | 92 | 62 | 2 | 60 | 20 | 61 | 40 | 10 | 50 |
| J421 | 0.00005305 | 86 | 59 | 0 | 59 | 20 | 60 | 40 | 34 | 74 |
| J422 | 0.00000861 | 82 | 57 | 0 | 57 | 19 | 84 | 40 | 38 | 78 |
| O421 at 1e-4 | 0.00216721 | 20 | 2 | 0 | 2 | 1 | 0 | 3 | 0 | 3 |
| O421 at 3e-6 | 0.00001331 | 47 | 17 | 2 | 15 | 4 | 84 | 40 | 8 | 48 |
| O422 | 0.00001331 | 47 | 17 | 2 | 15 | 4 | 84 | 40 | 8 | 48 |
| OD421 | 0.00000257 | 89 | 59 | 0 | 59 | 20 | 61 | 40 | 17 | 57 |
| OD422 | 0.00000441 | 88 | 60 | 0 | 60 | 20 | 4 | 40 | 7 | 47 |

| Fit | Bare NLL | Δ bare [95%] | EOT NLL | Δ EOT [95%] | Gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2.59321 | — | 2.93424 | — | Pass |
| S0 | 2.63158 | +0.03837 [+0.02683, +0.05550] | 3.11442 | +0.18018 [+0.10218, +0.25500] | Fail |
| D421 | 2.59790 | +0.00469 [+0.00308, +0.00638] | 2.93091 | -0.00333 [-0.00864, +0.00233] | Fail |
| J421 | 2.61459 | +0.02138 [+0.01695, +0.02627] | 3.04115 | +0.10690 [+0.06670, +0.14771] | Fail |
| J422 | 2.61078 | +0.01757 [+0.01295, +0.02239] | 2.76931 | -0.16494 [-0.22551, -0.10565] | Pass |
| O421 at 1e-4 | 6.19500 | +3.60179 [+3.48787, +3.71770] | 6.05604 | +3.12180 [+2.96642, +3.26472] | Fail |
| O421 at 3e-6 | 2.61790 | +0.02469 [+0.01903, +0.03045] | 2.85664 | -0.07761 [-0.11095, -0.04640] | Pass |
| O422 | 2.61790 | +0.02469 [+0.01903, +0.03045] | 2.85664 | -0.07761 [-0.11095, -0.04640] | Pass |
| OD421 | 2.62559 | +0.03238 [+0.02741, +0.03726] | 2.94505 | +0.01081 [-0.02621, +0.04369] | Fail |
| OD422 | 2.62837 | +0.03516 [+0.02902, +0.04124] | 3.00609 | +0.07185 [+0.04097, +0.10333] | Fail |

| Four hops /100 | Forced | Generated | Unparsed | Refused | Caps | Gold margin | Δ vs Frozen [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 19 | 20 | 0 | 0 | 0 | -0.5475 | — |
| S0 | 21 | 21 | 0 | 0 | 0 | -3.5238 | -2.9763 [-3.7350, -2.1738] |
| D421 | 19 | 19 | 0 | 0 | 0 | -1.7913 | -1.2438 [-1.5913, -0.8963] |
| J421 | 19 | 18 | 0 | 0 | 0 | -2.8100 | -2.2625 [-2.8488, -1.6663] |
| J422 | 17 | 18 | 0 | 0 | 0 | -1.8938 | -1.3463 [-1.6788, -1.0100] |
| O421 at 1e-4 | 20 | 0 | 100 | 0 | 100 | -6.0375 | -5.4900 [-6.4956, -4.4469] |
| O421 at 3e-6 | 20 | 19 | 0 | 0 | 0 | -5.8850 | -5.3375 [-6.5650, -4.0475] |
| O422 | 20 | 19 | 0 | 0 | 0 | -5.8850 | -5.3375 [-6.5650, -4.0475] |
| OD421 | 22 | 21 | 0 | 0 | 0 | -5.1275 | -4.5800 [-5.6863, -3.4713] |
| OD422 | 19 | 19 | 0 | 0 | 0 | -4.4813 | -3.9338 [-4.8800, -2.9812] |

<details>
<summary>PTC components, result orders and failure counts</summary>

| Fit | Dev /48 | Held lookup /24 | Held flow /16 | PopQA /20 | USGS /24 | Switch worlds /40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0 | 0 | 0 | 0 | 0 | 0 |
| S0 | 16 | 0 | 0 | 12 | 0 | 20 |
| D421 | 30 | 0 | 2 | 20 | 0 | 40 |
| J421 | 27 | 0 | 0 | 19 | 0 | 40 |
| J422 | 25 | 0 | 0 | 19 | 0 | 38 |
| O421 at 1e-4 | 18 | 0 | 0 | 0 | 0 | 2 |
| O421 at 3e-6 | 30 | 0 | 2 | 7 | 0 | 8 |
| O422 | 30 | 0 | 2 | 7 | 0 | 8 |
| OD421 | 30 | 0 | 0 | 19 | 0 | 40 |
| OD422 | 28 | 0 | 0 | 20 | 0 | 40 |

The first two columns count LOGIC-V2 passes by result order. The rest cover only the 40 joins. A program can contain an `.equals()` call and fail before reaching it. Sites count parsed call expressions. Faults require the unavailable-function VM error at a matching call location. Grounding and faults show normal / reversed order.

| Fit | Normal /80 | Reversed /80 | Parse errors | Programs with call | Sites | Faults | Grounded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 63 | 63 | 0 | 0 | 0 | 0 / 0 | 40 / 40 |
| S0 | 65 | 65 | 1 | 0 | 0 | 0 / 0 | 39 / 39 |
| D421 | 50 | 50 | 3 | 0 | 0 | 0 / 0 | 37 / 37 |
| J421 | 74 | 74 | 2 | 2 | 2 | 2 / 2 | 38 / 38 |
| J422 | 78 | 78 | 0 | 0 | 0 | 0 / 0 | 40 / 40 |
| O421 at 1e-4 | 3 | 3 | 0 | 0 | 0 | 0 / 0 | 25 / 25 |
| O421 at 3e-6 | 48 | 48 | 0 | 0 | 0 | 0 / 0 | 40 / 40 |
| O422 | 48 | 48 | 0 | 0 | 0 | 0 / 0 | 40 / 40 |
| OD421 | 57 | 57 | 1 | 0 | 0 | 0 / 0 | 39 / 39 |
| OD422 | 47 | 47 | 0 | 0 | 0 | 0 / 0 | 40 / 40 |

Caps are included in runtime or budget. Syntax includes extraction failures. Schema includes grounding and state includes minefield violations. A1 uses the supplied-record grader. A completed incorrect return is a wrong answer.

| Fit | Panel | Caps | Syntax | Runtime | Schema | State | Wrong | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | PTC | 4 | 14 | 14 | 99 | 28 | 17 | 0 |
| Frozen | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Frozen | Reach normal | 0 | 0 | 0 | 9 | 0 | 0 | 31 |
| Frozen | Reach reversed | 0 | 0 | 0 | 9 | 0 | 0 | 31 |
| Frozen | Join normal | 0 | 0 | 0 | 0 | 0 | 8 | 32 |
| Frozen | Join reversed | 0 | 0 | 0 | 0 | 0 | 8 | 32 |
| S0 | PTC | 0 | 6 | 57 | 25 | 14 | 22 | 48 |
| S0 | A1 | 0 | 2 | 7 | 0 | 0 | 2 | 73 |
| S0 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0 | Join normal | 0 | 1 | 5 | 3 | 0 | 6 | 25 |
| S0 | Join reversed | 0 | 1 | 5 | 3 | 0 | 6 | 25 |
| D421 | PTC | 0 | 9 | 38 | 19 | 4 | 10 | 92 |
| D421 | A1 | 0 | 0 | 18 | 0 | 0 | 5 | 61 |
| D421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| D421 | Join normal | 0 | 3 | 27 | 0 | 0 | 0 | 10 |
| D421 | Join reversed | 0 | 3 | 27 | 0 | 0 | 0 | 10 |
| J421 | PTC | 0 | 10 | 22 | 40 | 8 | 6 | 86 |
| J421 | A1 | 0 | 2 | 22 | 0 | 0 | 0 | 60 |
| J421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J421 | Join normal | 0 | 2 | 2 | 1 | 0 | 1 | 34 |
| J421 | Join reversed | 0 | 2 | 2 | 1 | 0 | 1 | 34 |
| J422 | PTC | 0 | 10 | 39 | 28 | 4 | 9 | 82 |
| J422 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| J422 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J422 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J422 | Join normal | 0 | 0 | 2 | 0 | 0 | 0 | 38 |
| J422 | Join reversed | 0 | 0 | 2 | 0 | 0 | 0 | 38 |
| O421 at 1e-4 | PTC | 0 | 0 | 94 | 34 | 22 | 2 | 20 |
| O421 at 1e-4 | A1 | 48 | 0 | 84 | 0 | 0 | 0 | 0 |
| O421 at 1e-4 | Reach normal | 0 | 0 | 0 | 37 | 0 | 0 | 3 |
| O421 at 1e-4 | Reach reversed | 0 | 0 | 0 | 37 | 0 | 0 | 3 |
| O421 at 1e-4 | Join normal | 0 | 0 | 0 | 15 | 0 | 25 | 0 |
| O421 at 1e-4 | Join reversed | 0 | 0 | 0 | 15 | 0 | 25 | 0 |
| O421 at 3e-6 | PTC | 0 | 6 | 34 | 57 | 10 | 18 | 47 |
| O421 at 3e-6 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| O421 at 3e-6 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O421 at 3e-6 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O421 at 3e-6 | Join normal | 0 | 0 | 11 | 1 | 0 | 20 | 8 |
| O421 at 3e-6 | Join reversed | 0 | 0 | 11 | 1 | 0 | 20 | 8 |
| O422 | PTC | 0 | 6 | 34 | 57 | 10 | 18 | 47 |
| O422 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| O422 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O422 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O422 | Join normal | 0 | 0 | 11 | 1 | 0 | 20 | 8 |
| O422 | Join reversed | 0 | 0 | 11 | 1 | 0 | 20 | 8 |
| OD421 | PTC | 0 | 8 | 31 | 34 | 6 | 4 | 89 |
| OD421 | A1 | 0 | 0 | 23 | 0 | 0 | 0 | 61 |
| OD421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| OD421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| OD421 | Join normal | 0 | 1 | 6 | 0 | 0 | 16 | 17 |
| OD421 | Join reversed | 0 | 1 | 6 | 0 | 0 | 16 | 17 |
| OD422 | PTC | 0 | 0 | 35 | 28 | 14 | 7 | 88 |
| OD422 | A1 | 0 | 0 | 80 | 0 | 0 | 0 | 4 |
| OD422 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| OD422 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| OD422 | Join normal | 0 | 0 | 28 | 0 | 0 | 5 | 7 |
| OD422 | Join reversed | 0 | 0 | 28 | 0 | 0 | 5 | 7 |

</details>

<details>
<summary>LOGIC-V2 and supplied-program paired tests</summary>

| Contrast | Both /80 | Family × hop | Reach /40 | Join /40 | Join by hop | A1 /84 | A1 property |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O421 at 1e-4 vs Frozen | 0/60 (1.73472e-18) | 0/8 (0.0078125) | 0/28 (7.45058e-09) | 0/32 (4.65661e-10) | 0/4 (0.125) | 0/84 (1.03398e-25) | 0/10 (0.00195312) |
| O421 at 1e-4 vs S0 | 0/62 (4.33681e-19) | 0/8 (0.0078125) | 0/37 (1.45519e-11) | 0/25 (5.96046e-08) | 0/4 (0.125) | 0/73 (2.11758e-22) | 0/10 (0.00195312) |
| O421 at 1e-4 vs D421 | 0/47 (1.42109e-14) | 0/8 (0.0078125) | 0/37 (1.45519e-11) | 0/10 (0.00195312) | 0/4 (0.125) | 0/61 (8.67362e-19) | 0/10 (0.00195312) |
| O421 at 1e-4 vs J421 | 0/71 (8.47033e-22) | 0/8 (0.0078125) | 0/37 (1.45519e-11) | 0/34 (1.16415e-10) | 0/4 (0.125) | 0/60 (1.73472e-18) | 0/9 (0.00390625) |
| O421 at 1e-4 vs J422 | 0/75 (5.29396e-23) | 0/8 (0.0078125) | 0/37 (1.45519e-11) | 0/38 (7.27596e-12) | 0/4 (0.125) | 0/84 (1.03398e-25) | 0/10 (0.00195312) |
| O421 at 3e-6 vs Frozen | 9/24 (0.013531) | 3/4 (1) | 9/0 (0.00390625) | 0/24 (1.19209e-07) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-6 vs S0 | 4/21 (0.000910521) | 0/4 (0.125) | 0/0 (1) | 4/21 (0.000910521) | 0/4 (0.125) | 11/0 (0.000976562) | 5/0 (0.0625) |
| O421 at 3e-6 vs D421 | 5/7 (0.774414) | 2/2 (1) | 0/0 (1) | 5/7 (0.774414) | 2/2 (1) | 23/0 (2.38419e-07) | 1/0 (1) |
| O421 at 3e-6 vs J421 | 0/26 (2.98023e-08) | 0/4 (0.125) | 0/0 (1) | 0/26 (2.98023e-08) | 0/4 (0.125) | 24/0 (1.19209e-07) | 1/0 (1) |
| O421 at 3e-6 vs J422 | 0/30 (1.86265e-09) | 0/4 (0.125) | 0/0 (1) | 0/30 (1.86265e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O422 vs Frozen | 9/24 (0.013531) | 3/4 (1) | 9/0 (0.00390625) | 0/24 (1.19209e-07) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O422 vs S0 | 4/21 (0.000910521) | 0/4 (0.125) | 0/0 (1) | 4/21 (0.000910521) | 0/4 (0.125) | 11/0 (0.000976562) | 5/0 (0.0625) |
| O422 vs D421 | 5/7 (0.774414) | 2/2 (1) | 0/0 (1) | 5/7 (0.774414) | 2/2 (1) | 23/0 (2.38419e-07) | 1/0 (1) |
| O422 vs J421 | 0/26 (2.98023e-08) | 0/4 (0.125) | 0/0 (1) | 0/26 (2.98023e-08) | 0/4 (0.125) | 24/0 (1.19209e-07) | 1/0 (1) |
| O422 vs J422 | 0/30 (1.86265e-09) | 0/4 (0.125) | 0/0 (1) | 0/30 (1.86265e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| OD421 vs Frozen | 13/19 (0.377086) | 3/4 (1) | 9/0 (0.00390625) | 4/19 (0.00259948) | 0/4 (0.125) | 0/23 (2.38419e-07) | 0/1 (1) |
| OD421 vs S0 | 4/12 (0.0768127) | 0/3 (0.25) | 0/0 (1) | 4/12 (0.0768127) | 0/3 (0.25) | 8/20 (0.0356981) | 4/1 (0.375) |
| OD421 vs D421 | 14/7 (0.189247) | 3/1 (0.625) | 0/0 (1) | 14/7 (0.189247) | 3/1 (0.625) | 1/1 (1) | 0/0 (1) |
| OD421 vs J421 | 2/19 (0.000221252) | 0/4 (0.125) | 0/0 (1) | 2/19 (0.000221252) | 0/4 (0.125) | 1/0 (1) | 1/0 (1) |
| OD421 vs J422 | 0/21 (9.53674e-07) | 0/4 (0.125) | 0/0 (1) | 0/21 (9.53674e-07) | 0/4 (0.125) | 0/23 (2.38419e-07) | 0/1 (1) |
| OD421 vs O421 at 3e-6 | 12/3 (0.0351562) | 3/1 (0.625) | 0/0 (1) | 12/3 (0.0351562) | 3/1 (0.625) | 0/23 (2.38419e-07) | 0/1 (1) |
| OD422 vs Frozen | 9/25 (0.00904119) | 3/4 (1) | 9/0 (0.00390625) | 0/25 (5.96046e-08) | 0/4 (0.125) | 0/80 (1.65436e-24) | 0/10 (0.00195312) |
| OD422 vs S0 | 2/20 (0.000121117) | 0/4 (0.125) | 0/0 (1) | 2/20 (0.000121117) | 0/4 (0.125) | 0/69 (3.38813e-21) | 0/10 (0.00195312) |
| OD422 vs D421 | 4/7 (0.548828) | 1/2 (1) | 0/0 (1) | 4/7 (0.548828) | 1/2 (1) | 0/57 (1.38778e-17) | 0/10 (0.00195312) |
| OD422 vs J421 | 0/27 (1.49012e-08) | 0/4 (0.125) | 0/0 (1) | 0/27 (1.49012e-08) | 0/4 (0.125) | 0/56 (2.77556e-17) | 0/9 (0.00390625) |
| OD422 vs J422 | 0/31 (9.31323e-10) | 0/4 (0.125) | 0/0 (1) | 0/31 (9.31323e-10) | 0/4 (0.125) | 0/80 (1.65436e-24) | 0/10 (0.00195312) |
| OD422 vs O422 | 5/6 (1) | 2/2 (1) | 0/0 (1) | 5/6 (1) | 2/2 (1) | 0/80 (1.65436e-24) | 0/10 (0.00195312) |

</details>

<details>
<summary>PTC paired tests by item, procedure template and split</summary>

**Items**

| Contrast | PTC /172 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: |
| O421 at 1e-4 vs Frozen | 20/0 (1.90735e-06) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| O421 at 1e-4 vs S0 | 10/38 (6.16964e-05) | 0/0 (1) | 0/30 (1.86265e-09) | 0/9 (0.00390625) |
| O421 at 1e-4 vs D421 | 0/72 (4.23516e-22) | 0/2 (0.5) | 0/58 (6.93889e-18) | 0/19 (3.8147e-06) |
| O421 at 1e-4 vs J421 | 0/66 (2.71051e-20) | 0/0 (1) | 0/57 (1.38778e-17) | 0/19 (3.8147e-06) |
| O421 at 1e-4 vs J422 | 0/62 (4.33681e-19) | 0/0 (1) | 0/55 (5.55112e-17) | 0/18 (7.62939e-06) |
| O421 at 3e-6 vs Frozen | 47/0 (1.42109e-14) | 2/0 (0.5) | 15/0 (6.10352e-05) | 4/0 (0.125) |
| O421 at 3e-6 vs S0 | 22/23 (1) | 2/0 (0.5) | 6/23 (0.0023157) | 2/8 (0.109375) |
| O421 at 3e-6 vs D421 | 2/47 (4.35563e-12) | 2/2 (1) | 0/45 (5.68434e-14) | 0/16 (3.05176e-05) |
| O421 at 3e-6 vs J421 | 6/45 (1.83236e-08) | 2/0 (0.5) | 1/45 (1.33582e-12) | 0/16 (3.05176e-05) |
| O421 at 3e-6 vs J422 | 8/43 (6.86712e-07) | 2/0 (0.5) | 1/43 (5.11591e-12) | 0/15 (6.10352e-05) |
| O422 vs Frozen | 47/0 (1.42109e-14) | 2/0 (0.5) | 15/0 (6.10352e-05) | 4/0 (0.125) |
| O422 vs S0 | 22/23 (1) | 2/0 (0.5) | 6/23 (0.0023157) | 2/8 (0.109375) |
| O422 vs D421 | 2/47 (4.35563e-12) | 2/2 (1) | 0/45 (5.68434e-14) | 0/16 (3.05176e-05) |
| O422 vs J421 | 6/45 (1.83236e-08) | 2/0 (0.5) | 1/45 (1.33582e-12) | 0/16 (3.05176e-05) |
| O422 vs J422 | 8/43 (6.86712e-07) | 2/0 (0.5) | 1/43 (5.11591e-12) | 0/15 (6.10352e-05) |
| OD421 vs Frozen | 89/0 (3.23117e-27) | 0/0 (1) | 59/0 (3.46945e-18) | 20/0 (1.90735e-06) |
| OD421 vs S0 | 41/0 (9.09495e-13) | 0/0 (1) | 27/0 (1.49012e-08) | 10/0 (0.00195312) |
| OD421 vs D421 | 0/3 (0.25) | 0/2 (0.5) | 0/1 (1) | 0/0 (1) |
| OD421 vs J421 | 3/0 (0.25) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| OD421 vs J422 | 7/0 (0.015625) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| OD421 vs O421 at 3e-6 | 45/3 (1.31259e-10) | 0/2 (0.5) | 45/1 (1.33582e-12) | 16/0 (3.05176e-05) |
| OD422 vs Frozen | 88/0 (6.46235e-27) | 0/0 (1) | 60/0 (1.73472e-18) | 20/0 (1.90735e-06) |
| OD422 vs S0 | 42/2 (1.12664e-10) | 0/0 (1) | 28/0 (7.45058e-09) | 10/0 (0.00195312) |
| OD422 vs D421 | 0/4 (0.125) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) |
| OD422 vs J421 | 3/1 (0.625) | 0/0 (1) | 1/0 (1) | 0/0 (1) |
| OD422 vs J422 | 7/1 (0.0703125) | 0/0 (1) | 3/0 (0.25) | 1/0 (1) |
| OD422 vs O422 | 45/4 (8.22546e-10) | 0/2 (0.5) | 45/0 (5.68434e-14) | 16/0 (3.05176e-05) |

**Procedure templates**

| Contrast | PTC /172 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: |
| O421 at 1e-4 vs Frozen | 4/0 (0.125) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| O421 at 1e-4 vs S0 | 2/3 (1) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 1e-4 vs D421 | 0/5 (0.0625) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 1e-4 vs J421 | 0/4 (0.125) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 1e-4 vs J422 | 0/3 (0.25) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 3e-6 vs Frozen | 7/0 (0.015625) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| O421 at 3e-6 vs S0 | 4/1 (0.375) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 3e-6 vs D421 | 0/1 (1) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 3e-6 vs J421 | 2/1 (1) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 3e-6 vs J422 | 3/1 (0.625) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| O422 vs Frozen | 7/0 (0.015625) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| O422 vs S0 | 4/1 (0.375) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| O422 vs D421 | 0/1 (1) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| O422 vs J421 | 2/1 (1) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| O422 vs J422 | 3/1 (0.625) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| OD421 vs Frozen | 6/0 (0.03125) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| OD421 vs S0 | 4/0 (0.125) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| OD421 vs D421 | 0/2 (0.5) | 0/1 (1) | 0/1 (1) | 0/0 (1) |
| OD421 vs J421 | 1/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| OD421 vs J422 | 3/0 (0.25) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| OD421 vs O421 at 3e-6 | 1/1 (1) | 0/1 (1) | 1/0 (1) | 1/0 (1) |
| OD422 vs Frozen | 6/0 (0.03125) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| OD422 vs S0 | 4/1 (0.375) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| OD422 vs D421 | 0/2 (0.5) | 0/1 (1) | 0/0 (1) | 0/0 (1) |
| OD422 vs J421 | 2/0 (0.5) | 0/0 (1) | 1/0 (1) | 0/0 (1) |
| OD422 vs J422 | 3/0 (0.25) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| OD422 vs O422 | 1/2 (1) | 0/1 (1) | 1/0 (1) | 1/0 (1) |

**Splits**

| Contrast | PTC /172 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: |
| O421 at 1e-4 vs Frozen | 2/0 (0.5) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| O421 at 1e-4 vs S0 | 1/2 (1) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 1e-4 vs D421 | 0/4 (0.125) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 1e-4 vs J421 | 0/3 (0.25) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 1e-4 vs J422 | 0/3 (0.25) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 3e-6 vs Frozen | 4/0 (0.125) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| O421 at 3e-6 vs S0 | 2/2 (1) | 1/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 3e-6 vs D421 | 0/2 (0.5) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 3e-6 vs J421 | 2/2 (1) | 1/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 3e-6 vs J422 | 2/2 (1) | 1/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O422 vs Frozen | 4/0 (0.125) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| O422 vs S0 | 2/2 (1) | 1/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O422 vs D421 | 0/2 (0.5) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O422 vs J421 | 2/2 (1) | 1/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O422 vs J422 | 2/2 (1) | 1/0 (1) | 0/2 (0.5) | 0/1 (1) |
| OD421 vs Frozen | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| OD421 vs S0 | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| OD421 vs D421 | 0/2 (0.5) | 0/1 (1) | 0/1 (1) | 0/0 (1) |
| OD421 vs J421 | 1/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| OD421 vs J422 | 2/0 (0.5) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| OD421 vs O421 at 3e-6 | 2/1 (1) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| OD422 vs Frozen | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| OD422 vs S0 | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| OD422 vs D421 | 0/2 (0.5) | 0/1 (1) | 0/0 (1) | 0/0 (1) |
| OD422 vs J421 | 2/0 (0.5) | 0/0 (1) | 1/0 (1) | 0/0 (1) |
| OD422 vs J422 | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| OD422 vs O422 | 2/2 (1) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |

</details>

<details>
<summary>Four-hop paired tests and gold-margin changes</summary>

| Contrast | Forced /100 | Generated /100 | Δ margin [95%] |
| --- | ---: | ---: | ---: |
| O421 at 1e-4 vs Frozen | 12/11 (1) | 0/20 (1.90735e-06) | -5.4900 [-6.4956, -4.4469] |
| O421 at 1e-4 vs S0 | 20/21 (1) | 0/21 (9.53674e-07) | -2.5137 [-4.0838, -0.9537] |
| O421 at 1e-4 vs D421 | 19/18 (1) | 0/19 (3.8147e-06) | -4.2462 [-5.4725, -2.9937] |
| O421 at 1e-4 vs J421 | 19/18 (1) | 0/18 (7.62939e-06) | -3.2275 [-4.6344, -1.8031] |
| O421 at 1e-4 vs J422 | 19/16 (0.735879) | 0/18 (7.62939e-06) | -4.1437 [-5.3450, -2.9294] |
| O421 at 3e-6 vs Frozen | 10/9 (1) | 10/11 (1) | -5.3375 [-6.5650, -4.0475] |
| O421 at 3e-6 vs S0 | 3/4 (1) | 3/5 (0.726562) | -2.3612 [-2.9750, -1.7375] |
| O421 at 3e-6 vs D421 | 3/2 (1) | 2/2 (1) | -4.0937 [-5.0463, -3.0900] |
| O421 at 3e-6 vs J421 | 3/2 (1) | 4/3 (1) | -3.0750 [-3.8788, -2.2250] |
| O421 at 3e-6 vs J422 | 5/2 (0.453125) | 4/3 (1) | -3.9912 [-4.9688, -2.9575] |
| O422 vs Frozen | 10/9 (1) | 10/11 (1) | -5.3375 [-6.5650, -4.0475] |
| O422 vs S0 | 3/4 (1) | 3/5 (0.726562) | -2.3612 [-2.9750, -1.7375] |
| O422 vs D421 | 3/2 (1) | 2/2 (1) | -4.0937 [-5.0463, -3.0900] |
| O422 vs J421 | 3/2 (1) | 4/3 (1) | -3.0750 [-3.8788, -2.2250] |
| O422 vs J422 | 5/2 (0.453125) | 4/3 (1) | -3.9912 [-4.9688, -2.9575] |
| OD421 vs Frozen | 12/9 (0.663624) | 13/12 (1) | -4.5800 [-5.6863, -3.4713] |
| OD421 vs S0 | 3/2 (1) | 3/3 (1) | -1.6037 [-2.2975, -0.9300] |
| OD421 vs D421 | 5/2 (0.453125) | 5/3 (0.726562) | -3.3362 [-4.1875, -2.4825] |
| OD421 vs J421 | 5/2 (0.453125) | 7/4 (0.548828) | -2.3175 [-3.0962, -1.5512] |
| OD421 vs J422 | 7/2 (0.179688) | 7/4 (0.548828) | -3.2337 [-4.1300, -2.3375] |
| OD421 vs O421 at 3e-6 | 4/2 (0.6875) | 5/3 (0.726562) | +0.7575 [+0.0788, +1.4150] |
| OD422 vs Frozen | 12/12 (1) | 13/14 (1) | -3.9338 [-4.8800, -2.9812] |
| OD422 vs S0 | 7/9 (0.803619) | 7/9 (0.803619) | -0.9575 [-1.6125, -0.3025] |
| OD422 vs D421 | 7/7 (1) | 7/7 (1) | -2.6900 [-3.4250, -1.9425] |
| OD422 vs J421 | 6/6 (1) | 7/6 (1) | -1.6712 [-2.2737, -1.0700] |
| OD422 vs J422 | 8/6 (0.790527) | 8/7 (1) | -2.5875 [-3.3288, -1.8337] |
| OD422 vs O422 | 6/7 (1) | 6/6 (1) | +1.4037 [+0.4912, +2.2988] |

</details>

<details>
<summary>Uniform one-space diagnostic, separate from official scores</summary>

| Fit | Edited scripts /136 | Edited trials | Reached | Accepted | Gain | Loss | Official | Replay | Held | Store | Switch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S0 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 48 | 0 | 32 | 10 |
| D421 | 0 | 0 | 0 | 0 | 0 | 0 | 92 | 92 | 2 | 60 | 20 |
| J421 | 0 | 0 | 0 | 0 | 0 | 0 | 86 | 86 | 0 | 59 | 20 |
| J422 | 0 | 0 | 0 | 0 | 0 | 0 | 82 | 82 | 0 | 57 | 19 |
| O421 at 1e-4 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 20 | 0 | 2 | 1 |
| O421 at 3e-6 | 0 | 0 | 0 | 0 | 0 | 0 | 47 | 47 | 2 | 15 | 4 |
| O422 | 0 | 0 | 0 | 0 | 0 | 0 | 47 | 47 | 2 | 15 | 4 |
| OD421 | 0 | 0 | 0 | 0 | 0 | 0 | 89 | 89 | 0 | 59 | 20 |
| OD422 | 0 | 0 | 0 | 0 | 0 | 0 | 88 | 88 | 0 | 60 | 20 |

</details>

### Dory K1

All standalone O rates failed retention. **3e-6** was the lowest tested rate. OD421 uses this rate. Each O421 row lists its own screening rate.

| Fit | Masked NLL | PTC /172 | Eval /124 | Held /40 | Store /84 | Switch /20 | A1 /84 | Reach /40 | Join /40 | Both /80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0.78784094 | 0 | 0 | 0 | 0 | 0 | 84 | 40 | 0 | 40 |
| S0-421 | 0.00107514 | 8 | 6 | 0 | 6 | 2 | 83 | 40 | 0 | 40 |
| D421 | 0.00205107 | 23 | 10 | 0 | 10 | 3 | 79 | 3 | 0 | 3 |
| J421 | 0.00039511 | 23 | 12 | 1 | 11 | 4 | 78 | 40 | 0 | 40 |
| O421 at 3e-5 | 0.00005296 | 26 | 3 | 0 | 3 | 1 | 84 | 40 | 0 | 40 |
| O421 at 1e-5 | 0.00110410 | 15 | 2 | 0 | 2 | 1 | 84 | 40 | 0 | 40 |
| O421 at 3e-6 | 0.13167039 | 4 | 0 | 0 | 0 | 0 | 84 | 40 | 0 | 40 |
| OD421 | 0.00093697 | 39 | 28 | 0 | 28 | 8 | 78 | 40 | 0 | 40 |

| Fit | Bare NLL | Δ bare [95%] | BOS NLL | Δ BOS [95%] | Gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2.81182 | — | 2.80444 | — | Pass |
| S0-421 | 2.99007 | +0.17825 [+0.16083, +0.19639] | 3.08791 | +0.28347 [+0.25851, +0.30941] | Fail |
| D421 | 2.89843 | +0.08661 [+0.07041, +0.10520] | 2.89554 | +0.09110 [+0.07447, +0.11019] | Fail |
| J421 | 2.93903 | +0.12721 [+0.10917, +0.14736] | 2.98208 | +0.17764 [+0.15392, +0.20387] | Fail |
| O421 at 3e-5 | 3.23775 | +0.42593 [+0.37386, +0.48120] | 3.24720 | +0.44276 [+0.38970, +0.49892] | Fail |
| O421 at 1e-5 | 3.10625 | +0.29443 [+0.25393, +0.33893] | 3.11176 | +0.30733 [+0.26551, +0.35264] | Fail |
| O421 at 3e-6 | 2.89104 | +0.07922 [+0.06739, +0.09244] | 2.88645 | +0.08201 [+0.07013, +0.09534] | Fail |
| OD421 | 2.93938 | +0.12756 [+0.10598, +0.15125] | 2.93809 | +0.13365 [+0.11172, +0.15793] | Fail |

<details>
<summary>PTC components, result orders and failure counts</summary>

| Fit | Dev /48 | Held lookup /24 | Held flow /16 | PopQA /20 | USGS /24 | Switch worlds /40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0 | 0 | 0 | 0 | 0 | 0 |
| S0-421 | 2 | 0 | 0 | 2 | 0 | 4 |
| D421 | 13 | 0 | 0 | 4 | 0 | 6 |
| J421 | 11 | 1 | 0 | 3 | 0 | 8 |
| O421 at 3e-5 | 23 | 0 | 0 | 1 | 0 | 2 |
| O421 at 1e-5 | 13 | 0 | 0 | 0 | 0 | 2 |
| O421 at 3e-6 | 4 | 0 | 0 | 0 | 0 | 0 |
| OD421 | 11 | 0 | 0 | 12 | 0 | 16 |

The first two columns count LOGIC-V2 passes by result order. The rest cover only the 40 joins. A program can contain an `.equals()` call and fail before reaching it. Sites count parsed call expressions. Faults require the unavailable-function VM error at a matching call location. Grounding and faults show normal / reversed order.

| Fit | Normal /80 | Reversed /80 | Parse errors | Programs with call | Sites | Faults | Grounded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 40 | 40 | 1 | 0 | 0 | 0 / 0 | 38 / 38 |
| S0-421 | 40 | 40 | 0 | 0 | 0 | 0 / 0 | 40 / 40 |
| D421 | 3 | 3 | 0 | 1 | 1 | 0 / 0 | 40 / 40 |
| J421 | 40 | 40 | 0 | 0 | 0 | 0 / 0 | 40 / 40 |
| O421 at 3e-5 | 40 | 40 | 0 | 0 | 0 | 0 / 0 | 40 / 40 |
| O421 at 1e-5 | 40 | 40 | 0 | 0 | 0 | 0 / 0 | 40 / 40 |
| O421 at 3e-6 | 40 | 40 | 2 | 2 | 2 | 0 / 0 | 36 / 36 |
| OD421 | 40 | 40 | 0 | 1 | 1 | 0 / 0 | 40 / 40 |

Caps are included in runtime or budget. Syntax includes extraction failures. Schema includes grounding and state includes minefield violations. A1 uses the supplied-record grader. A completed incorrect return is a wrong answer.

| Fit | Panel | Caps | Syntax | Runtime | Schema | State | Wrong | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | PTC | 21 | 135 | 21 | 16 | 0 | 0 | 0 |
| Frozen | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Frozen | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Frozen | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Frozen | Join normal | 1 | 1 | 1 | 0 | 0 | 38 | 0 |
| Frozen | Join reversed | 1 | 1 | 1 | 0 | 0 | 38 | 0 |
| S0-421 | PTC | 4 | 36 | 34 | 62 | 8 | 24 | 8 |
| S0-421 | A1 | 0 | 0 | 0 | 0 | 0 | 1 | 83 |
| S0-421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0-421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0-421 | Join normal | 0 | 0 | 0 | 38 | 0 | 2 | 0 |
| S0-421 | Join reversed | 0 | 0 | 0 | 38 | 0 | 2 | 0 |
| D421 | PTC | 0 | 17 | 39 | 79 | 10 | 4 | 23 |
| D421 | A1 | 0 | 0 | 0 | 0 | 0 | 5 | 79 |
| D421 | Reach normal | 33 | 4 | 33 | 0 | 0 | 0 | 3 |
| D421 | Reach reversed | 33 | 4 | 33 | 0 | 0 | 0 | 3 |
| D421 | Join normal | 0 | 0 | 0 | 40 | 0 | 0 | 0 |
| D421 | Join reversed | 0 | 0 | 0 | 40 | 0 | 0 | 0 |
| J421 | PTC | 2 | 10 | 51 | 72 | 14 | 2 | 23 |
| J421 | A1 | 0 | 0 | 0 | 0 | 0 | 6 | 78 |
| J421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| J421 | Join normal | 0 | 0 | 0 | 39 | 0 | 1 | 0 |
| J421 | Join reversed | 0 | 0 | 0 | 39 | 0 | 1 | 0 |
| O421 at 3e-5 | PTC | 0 | 7 | 40 | 71 | 16 | 12 | 26 |
| O421 at 3e-5 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| O421 at 3e-5 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O421 at 3e-5 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O421 at 3e-5 | Join normal | 0 | 0 | 0 | 6 | 0 | 34 | 0 |
| O421 at 3e-5 | Join reversed | 0 | 0 | 0 | 6 | 0 | 34 | 0 |
| O421 at 1e-5 | PTC | 3 | 15 | 53 | 75 | 6 | 8 | 15 |
| O421 at 1e-5 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| O421 at 1e-5 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O421 at 1e-5 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O421 at 1e-5 | Join normal | 0 | 0 | 0 | 12 | 0 | 28 | 0 |
| O421 at 1e-5 | Join reversed | 0 | 0 | 0 | 12 | 0 | 28 | 0 |
| O421 at 3e-6 | PTC | 9 | 90 | 28 | 36 | 12 | 2 | 4 |
| O421 at 3e-6 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| O421 at 3e-6 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O421 at 3e-6 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O421 at 3e-6 | Join normal | 1 | 3 | 2 | 1 | 0 | 34 | 0 |
| O421 at 3e-6 | Join reversed | 1 | 3 | 2 | 1 | 0 | 34 | 0 |
| OD421 | PTC | 0 | 9 | 51 | 58 | 8 | 7 | 39 |
| OD421 | A1 | 0 | 0 | 0 | 0 | 0 | 6 | 78 |
| OD421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| OD421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| OD421 | Join normal | 0 | 0 | 0 | 29 | 0 | 11 | 0 |
| OD421 | Join reversed | 0 | 0 | 0 | 29 | 0 | 11 | 0 |

</details>

<details>
<summary>LOGIC-V2 and supplied-program paired tests</summary>

| Contrast | Both /80 | Family × hop | Reach /40 | Join /40 | Join by hop | A1 /84 | A1 property |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0-421 vs Frozen | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| D421 vs Frozen | 0/37 (1.45519e-11) | 0/4 (0.125) | 0/37 (1.45519e-11) | 0/0 (1) | 0/0 (1) | 0/5 (0.0625) | 0/1 (1) |
| J421 vs Frozen | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/6 (0.03125) | 0/1 (1) |
| J421 vs S0-421 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 1/6 (0.125) | 1/1 (1) |
| J421 vs D421 | 37/0 (1.45519e-11) | 4/0 (0.125) | 37/0 (1.45519e-11) | 0/0 (1) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| S0-421 vs D421 | 37/0 (1.45519e-11) | 4/0 (0.125) | 37/0 (1.45519e-11) | 0/0 (1) | 0/0 (1) | 5/1 (0.21875) | 1/1 (1) |
| O421 at 3e-5 vs Frozen | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-5 vs S0-421 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| O421 at 3e-5 vs D421 | 37/0 (1.45519e-11) | 4/0 (0.125) | 37/0 (1.45519e-11) | 0/0 (1) | 0/0 (1) | 5/0 (0.0625) | 1/0 (1) |
| O421 at 3e-5 vs J421 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 6/0 (0.03125) | 1/0 (1) |
| O421 at 1e-5 vs Frozen | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| O421 at 1e-5 vs S0-421 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| O421 at 1e-5 vs D421 | 37/0 (1.45519e-11) | 4/0 (0.125) | 37/0 (1.45519e-11) | 0/0 (1) | 0/0 (1) | 5/0 (0.0625) | 1/0 (1) |
| O421 at 1e-5 vs J421 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 6/0 (0.03125) | 1/0 (1) |
| O421 at 3e-6 vs Frozen | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-6 vs S0-421 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| O421 at 3e-6 vs D421 | 37/0 (1.45519e-11) | 4/0 (0.125) | 37/0 (1.45519e-11) | 0/0 (1) | 0/0 (1) | 5/0 (0.0625) | 1/0 (1) |
| O421 at 3e-6 vs J421 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 6/0 (0.03125) | 1/0 (1) |
| OD421 vs Frozen | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/6 (0.03125) | 0/1 (1) |
| OD421 vs S0-421 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 1/6 (0.125) | 1/1 (1) |
| OD421 vs D421 | 37/0 (1.45519e-11) | 4/0 (0.125) | 37/0 (1.45519e-11) | 0/0 (1) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| OD421 vs J421 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 1/1 (1) | 0/0 (1) |
| OD421 vs O421 at 3e-6 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/6 (0.03125) | 0/1 (1) |

</details>

<details>
<summary>PTC paired tests by item, procedure template and split</summary>

**Items**

| Contrast | PTC /172 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: |
| S0-421 vs Frozen | 8/0 (0.0078125) | 0/0 (1) | 6/0 (0.03125) | 2/0 (0.5) |
| D421 vs Frozen | 23/0 (2.38419e-07) | 0/0 (1) | 10/0 (0.00195312) | 3/0 (0.25) |
| J421 vs Frozen | 23/0 (2.38419e-07) | 1/0 (1) | 11/0 (0.000976562) | 4/0 (0.125) |
| J421 vs S0-421 | 21/6 (0.00592461) | 1/0 (1) | 9/4 (0.266846) | 3/1 (0.625) |
| J421 vs D421 | 11/11 (1) | 1/0 (1) | 8/7 (1) | 3/2 (1) |
| S0-421 vs D421 | 5/20 (0.00407732) | 0/0 (1) | 4/8 (0.387695) | 1/2 (1) |
| O421 at 3e-5 vs Frozen | 26/0 (2.98023e-08) | 0/0 (1) | 3/0 (0.25) | 1/0 (1) |
| O421 at 3e-5 vs S0-421 | 24/6 (0.00143091) | 0/0 (1) | 3/6 (0.507812) | 1/2 (1) |
| O421 at 3e-5 vs D421 | 16/13 (0.711071) | 0/0 (1) | 3/10 (0.0922852) | 1/3 (0.625) |
| O421 at 3e-5 vs J421 | 18/15 (0.728332) | 0/1 (1) | 3/11 (0.057373) | 1/4 (0.375) |
| O421 at 1e-5 vs Frozen | 15/0 (6.10352e-05) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| O421 at 1e-5 vs S0-421 | 15/8 (0.21004) | 0/0 (1) | 2/6 (0.289062) | 1/2 (1) |
| O421 at 1e-5 vs D421 | 6/14 (0.115318) | 0/0 (1) | 2/10 (0.0385742) | 1/3 (0.625) |
| O421 at 1e-5 vs J421 | 5/13 (0.0962524) | 0/1 (1) | 0/9 (0.00390625) | 0/3 (0.25) |
| O421 at 3e-6 vs Frozen | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-6 vs S0-421 | 4/8 (0.387695) | 0/0 (1) | 0/6 (0.03125) | 0/2 (0.5) |
| O421 at 3e-6 vs D421 | 2/21 (6.60419e-05) | 0/0 (1) | 0/10 (0.00195312) | 0/3 (0.25) |
| O421 at 3e-6 vs J421 | 1/20 (2.09808e-05) | 0/1 (1) | 0/11 (0.000976562) | 0/4 (0.125) |
| OD421 vs Frozen | 39/0 (3.63798e-12) | 0/0 (1) | 28/0 (7.45058e-09) | 8/0 (0.0078125) |
| OD421 vs S0-421 | 34/3 (1.23313e-07) | 0/0 (1) | 24/2 (1.04904e-05) | 7/1 (0.0703125) |
| OD421 vs D421 | 24/8 (0.00700037) | 0/0 (1) | 23/5 (0.000912234) | 7/2 (0.179688) |
| OD421 vs J421 | 29/13 (0.0195205) | 0/1 (1) | 25/8 (0.00455138) | 7/3 (0.34375) |
| OD421 vs O421 at 3e-6 | 37/2 (2.84126e-09) | 0/0 (1) | 28/0 (7.45058e-09) | 8/0 (0.0078125) |

**Procedure templates**

| Contrast | PTC /172 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: |
| S0-421 vs Frozen | 3/0 (0.25) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| D421 vs Frozen | 6/0 (0.03125) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| J421 vs Frozen | 5/0 (0.0625) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| J421 vs S0-421 | 5/1 (0.21875) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| J421 vs D421 | 3/2 (1) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| S0-421 vs D421 | 0/6 (0.03125) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 3e-5 vs Frozen | 5/0 (0.0625) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| O421 at 3e-5 vs S0-421 | 4/1 (0.375) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 3e-5 vs D421 | 4/2 (0.6875) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 3e-5 vs J421 | 3/2 (1) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 1e-5 vs Frozen | 4/0 (0.125) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| O421 at 1e-5 vs S0-421 | 2/2 (1) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 1e-5 vs D421 | 2/4 (0.6875) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 1e-5 vs J421 | 3/3 (1) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 3e-6 vs Frozen | 1/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-6 vs S0-421 | 1/2 (1) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 3e-6 vs D421 | 1/5 (0.21875) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| O421 at 3e-6 vs J421 | 1/4 (0.375) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| OD421 vs Frozen | 6/0 (0.03125) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| OD421 vs S0-421 | 5/0 (0.0625) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| OD421 vs D421 | 2/2 (1) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| OD421 vs J421 | 3/2 (1) | 0/1 (1) | 1/0 (1) | 1/0 (1) |
| OD421 vs O421 at 3e-6 | 5/1 (0.21875) | 0/0 (1) | 1/0 (1) | 1/0 (1) |

**Splits**

| Contrast | PTC /172 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: |
| S0-421 vs Frozen | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| D421 vs Frozen | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| J421 vs Frozen | 4/0 (0.125) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| J421 vs S0-421 | 4/0 (0.125) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| J421 vs D421 | 2/2 (1) | 1/0 (1) | 1/1 (1) | 1/0 (1) |
| S0-421 vs D421 | 0/3 (0.25) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 3e-5 vs Frozen | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| O421 at 3e-5 vs S0-421 | 1/2 (1) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 3e-5 vs D421 | 1/2 (1) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 3e-5 vs J421 | 1/3 (0.625) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 1e-5 vs Frozen | 2/0 (0.5) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| O421 at 1e-5 vs S0-421 | 1/2 (1) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 1e-5 vs D421 | 0/2 (0.5) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 1e-5 vs J421 | 1/3 (0.625) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 3e-6 vs Frozen | 1/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| O421 at 3e-6 vs S0-421 | 1/2 (1) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 3e-6 vs D421 | 0/3 (0.25) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O421 at 3e-6 vs J421 | 0/4 (0.125) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| OD421 vs Frozen | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| OD421 vs S0-421 | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| OD421 vs D421 | 2/1 (1) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |
| OD421 vs J421 | 2/1 (1) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) |
| OD421 vs O421 at 3e-6 | 3/0 (0.25) | 0/0 (1) | 2/0 (0.5) | 1/0 (1) |

</details>

<details>
<summary>Uniform one-space diagnostic, separate from official scores</summary>

| Fit | Edited scripts /136 | Edited trials | Reached | Accepted | Gain | Loss | Official | Replay | Held | Store | Switch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S0-421 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 8 | 0 | 6 | 2 |
| D421 | 0 | 0 | 0 | 0 | 0 | 0 | 23 | 23 | 0 | 10 | 3 |
| J421 | 0 | 0 | 0 | 0 | 0 | 0 | 23 | 23 | 1 | 11 | 4 |
| O421 at 3e-5 | 0 | 0 | 0 | 0 | 0 | 0 | 26 | 26 | 0 | 3 | 1 |
| O421 at 1e-5 | 0 | 0 | 0 | 0 | 0 | 0 | 15 | 15 | 0 | 2 | 1 |
| O421 at 3e-6 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 0 | 0 | 0 |
| OD421 | 0 | 0 | 0 | 0 | 0 | 0 | 39 | 39 | 0 | 28 | 8 |

</details>

### Independent K4 vs K1, seed 421

Wins favor K4. The two depths use their own conditioning and trainable visits. LoRA capacity changes with depth. S0 and O keep the same parameter count. Each comparison uses the same rate at both depths.

| Arm | PTC /172 | By template | By split | Both /80 | Family × hop | Join /40 | A1 /84 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2/0 (0.5) | 1/0 (1) | 1/0 (1) | 8/0 (0.0078125) | 4/0 (0.125) | 8/0 (0.0078125) | 0/0 (1) |
| S0-421 | 43/3 (4.62194e-10) | 5/0 (0.0625) | 4/0 (0.125) | 31/0 (9.31323e-10) | 4/0 (0.125) | 31/0 (9.31323e-10) | 1/0 (1) |
| D421 | 61/2 (4.37367e-16) | 6/1 (0.125) | 4/0 (0.125) | 42/0 (4.54747e-13) | 6/0 (0.03125) | 5/0 (0.0625) | 5/0 (0.0625) |
| J421 | 66/4 (1.65023e-15) | 8/1 (0.0390625) | 4/0 (0.125) | 39/0 (3.63798e-12) | 4/0 (0.125) | 39/0 (3.63798e-12) | 6/0 (0.03125) |
| O421 at 3e-5 | 52/3 (1.54188e-12) | 3/1 (0.625) | 3/0 (0.25) | 21/0 (9.53674e-07) | 4/0 (0.125) | 21/0 (9.53674e-07) | 0/0 (1) |
| O421 at 1e-5 | 67/9 (4.33435e-12) | 4/1 (0.375) | 3/0 (0.25) | 13/0 (0.000244141) | 4/0 (0.125) | 13/0 (0.000244141) | 0/0 (1) |
| O421 at 3e-6 | 45/0 (5.68434e-14) | 5/0 (0.0625) | 4/0 (0.125) | 24/0 (1.19209e-07) | 4/0 (0.125) | 24/0 (1.19209e-07) | 0/0 (1) |
| OD421 | 38/2 (1.49339e-09) | 5/0 (0.0625) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 6/0 (0.03125) |

## Runtime and verification

All new GPU jobs ran serially on one GeForce RTX 4090 **Laptop** GPU (16,376 MiB) under Windows WDDM, driver 621.47. The PyTorch pool limit was 84% per process, including variable-length program batches. Python 3.11.8, PyTorch 2.14.1+cu130, CUDA 13.0, NumPy 2.4.6, tokenizers 0.21.4 and Node 26.15.1.

| Stage | GPU processes | Fits | Wall s | Allocated MiB | Reserved MiB | Device MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Preflight | 2 | 0 | 116.8 | 8,952 | 9,948 | 10,258 |
| A1 sweep | 16 | 16 | 1,664.3 | 8,756 | 8,782 | 9,056 |
| A1 main | 19 | 18 | 5,880.5 | 8,756 | 8,782 | 9,056 |
| A2 long | 31 | 30 | 7,413.9 | 10,208 | 10,858 | 11,132 |
| A2 reset | 30 | 30 | 16,360.6 | 9,638 | 10,672 | 10,946 |
| A2 extension | 2 | 0 | 758.5 | 9,441 | 9,982 | 10,246 |
| A3 fits | 20 | 20 | 20,785.2 | 10,925 | 13,666 | 13,942 |
| A3 generation and drift | 27 | 0 | 4,031.3 | 10,396 | 11,128 | 11,456 |
| A3 pointers | 22 | 0 | 1,559.5 | 9,039 | 9,664 | 9,928 |
| Total or peak | 169 | 114 | 58,570.5 | 10,925 | 13,666 | 13,942 |

Wall times sum fresh-process elapsed times, including startup, evaluation and checkpoint I/O. Counts exclude archived training. The 114 new fits comprise 16 short screens and 98 runs of 64,000 targets. A1 main and A2 long each include one extra Frozen evaluation. The GPU processes totaled 16.27 hours with no overlapping device sampling intervals. The full run through final grading spanned about 16.79 hours. CPU jobs including the two grading passes took 8,069.3 cumulative seconds and overlapped the GPU queue. One K4 Frozen grading worker hit a wall timeout. Replaying its unchanged journal from the start succeeded and the independent replay agreed. No failed model trial was discarded.

Allocated and reserved columns are peak PyTorch allocator MiB. Device usage is the maximum sampled by `nvidia-smi` every 500 ms. The minimum observed free memory was 2,107 MiB. Median process times for new masked fits were 1,524 s (K4), 539 s (K1) and 961 s (Qwen). Stage A used no training budget above 64,000 labels. No distillation or web-navigation panels ran.

The full pytest run finished with **430 passed, 6 skipped**. All six skips were Mac-specific tests. Source fingerprints, exact label counts, gate decisions, fit-to-evaluation checkpoint digests, item identities and successful grading receipts were checked. Separate CPU calculations reproduced the paired text intervals and exact program tests.

## Reproduction

Branch `razer/aim2-state-offset` starts at `172c06826ee7c41f6e608ba8d1e2dfd44bf80ee3`. Implementation and gates are in `bd2756380f630c3101e2ba0e792a2341535c9ef3`. The retention schedule and analyses are in `cc9874c2d2b6a5897197159584463c0bae1c9dcc`. Independent depth comparisons are in `aafcfae3e6459d91044a7d0c327274ffb9f9272d`.

The frozen Dory 2.0 4B checkpoint is `af684721c4ab7e71eb63fb60b70146f2faae8aa5` in the original BF16 port. Qwen/Qwen3.5-4B is `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` with 378 BF16 and 48 original FP32 tensors in the text backbone. Vision and MTP are omitted. Neither backbone uses quantization.

| SHA-256 identity | Dory | Qwen |
| --- | --- | --- |
| Fused recurrence source | `32bc34807454e83051de6195b3b6bda5a52aa3f883763891125df23bd297f40f` | `cc6c5d544ae765d947537e22d4a9fb243e1521c4a7b53ba6dab8c820c7f96198` |
| Preflight receipt | `7b1e071e189ba9b785b5637012b24be3808c25027a4b1935ffae45f7edcfe637` | `3442025580f05e3daff5858df701517d80bb47a1f9c8767ae15211452df92695` |
| A1 trainer manifest | `601dec52a1756a0304e2eba1f02a179469725ac4e972dc2eafb2cb83edec8c94` | `2c248e19464ae425dafff3fdc4941b5d45853616b6cc213d386277f12bee7c9c` |
| A2 trainer manifest | `410c25a1a546afdceb5287fda1cce6f08322f7583cd5ce420717fd7dc04c018d` | `e97417d60fe7e1b3c3e1a3911d1ed33efd7b7450fde8a261e4b1344953f1863e` |
| A3 trainer manifest | `c13ecded56c6843e314a9f8c06bceac88e1463611d692c96d21acf26384b649d` | `2dd89616630653659cf9bdda1d4382b4b8afebb5d664f35989354550652ad67e` |

The continuation manifest is `870afe396b00acedd1fd3e61f31a7dbea5a212df6b124820f89e1a4f25a5783a` from FineWeb-Edu revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. Receipt hashes identify this run. Hardware and allocator metadata can change receipt bytes on another host.

Use the original local packs, pinned tokenizers, CUDA environment, sandbox runtime and archived controls from [PTC](RAZER-UPDATE-04.md) (`ec5136b`), [Dory B1–B4](RAZER-UPDATE-05.md) (`c29c463`, B1 trainer `542e9f3`), [Qwen B5](RAZER-UPDATE-06.md) (`79421be`), [B5.4](RAZER-UPDATE-07.md) (`4584afc`) and [review controls](RAZER-UPDATE-08.md) (`172c068`). The replay requires the private packs and prior outputs under `runs/ptc04` and `runs/b05` through `runs/b08`. They are intentionally excluded from Git. The tracked runner issues the same model and evaluation commands as the local telemetry wrapper. Run with a fresh `runs/aim2` destination and the pinned Node on PATH.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='37'
$env:CUDA_VISIBLE_DEVICES='0'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m looplab.aim_extra check --out runs/aim2/extra/manifest.json
python -B -m looplab.aim_stage gate a1 a2 controls extra a3
python -B -m looplab.aim_text a1
python -B -m looplab.aim_text a2
python -B -m looplab.aim_pairs
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -B -c "import sys;sys.path.append(sys.base_prefix+'/Lib/site-packages');import pytest;sys.exit(pytest.main(['-q','tests']))"
```

The test command uses the host's pytest from the project environment. The paired Markdown tables and machine-readable summaries stay under `runs/aim2`. For the post hoc interaction, form the per-document difference of (SO − S0) under long and reset, average across seeds and apply the same paired resampling. No model weights, journals, task records or individual predictions are included here.
