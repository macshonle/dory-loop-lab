# Aim 2 · Pilot 1 · B4 · Joint state distillation across three seeds

**Paper B verdict — keep O KL at 3e−6 as the primary state adapter.** O passed 37/40 strict joins, compared with 32/40 for the selected SO_KL rate. They tied at 54/172 PTC. O solved four Held cases versus two for SO, used half as many trainable values and had lower mean BOS drift. The five-join lead is a descriptive reason to prefer O on this panel. The paired evidence does not establish a population-level advantage over SO.

**The join loss with joint O + D training held across all three LoRA initializations.** OD_KL passed **2, 2 and 1** strict joins at seeds 421, 422 and 423. O won 35, 35 and 36 paired joins and lost none. Every OD run retained 40/40 reach and 84/84 A1, with zero `.equals()` faults. OD's 60, 50 and 57 PTC passes give no consistent directional change against O. The effect concerns joins under this training recipe. Joint optimization also changes O, so this comparison alone cannot attribute all losses to activating D at inference.

| K4 fit | Strict /40 | PTC /172 | Held /40 | Store /84 | Δ BOS 512 | BOS NLL 1–2048 | BOS NLL 1025–2048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O KL | 37.00 | 54.00 | 4.00 | 41.00 | -0.00458 | 2.55152 | 2.40652 |
| SO_KL low | 32.00 | 54.00 | 2.00 | 40.00 | -0.00231 | 2.55257 | 2.40646 |
| OD_KL | 1.67 | 55.67 | 0.33 | 43.67 | -0.00554 | 2.55241 | 2.40873 |
| S0 from SO | 24.00 | 30.00 | 1.00 | 26.00 | +0.00278 | 2.55678 | 2.41031 |
| O from SO | 26.00 | 36.00 | 2.00 | 27.00 | -0.00617 | 2.55155 | 2.40730 |

The table gives three-run means, with NLL and drift in nats per label. The final two rows are components extracted from the selected SO fit. The O-only component in those rows was trained with S0. The first row was trained independently.

### What the three seeds establish

We trained all requested repeats. O and SO each produced **one distinct set of learned tensors** across three seeds. Each also matched across all optimizer traces, paired execution decisions and text losses. OD produced three distinct sets of weights and outcomes. With identical data order and zero state initialization, only D has random input factors. The state repeats therefore establish computational reproducibility. They provide no estimate of how O or SO would vary under different training draws.

The distinction matters for the headline comparison. O beats SO on six joins and loses one among 40 distinct items (exact p = 0.125). Repeating those outcomes three times gives 18 wins and three losses with nominal pooled p = 0.00149. The latter overstates the evidence. O versus OD remains strong after counting each common join once by net direction across seeds, with **37 wins, zero losses and three ties** (p = 1.46e−11). The requested 120 seed–item pairs give 106 wins, zero losses and 14 ties (nominal p = 2.47e−32). Across initialization seeds alone, three wins out of three give a two-sided sign p of 0.25. Evidence for a repeatable effect on this fixed panel is stronger than evidence about new tasks or seeds.

### Do S0 and O cooperate?

**At the lower S0 rate, the two components add useful behavior together.** S0 alone passed 24 joins and 30 PTC. The co-trained O alone passed 26 joins and 36 PTC. Enabling both brought these to 32 and 54. Six of the 12 joins missed by both isolated components became correct, alongside 21 new PTC passes, including 15 Store cases. Some interference remains. The pair lost one of 22 joins and four of 25 PTC cases that both halves solved. At the primary S0 rate, the pair trailed its own S0 component on joins (9 vs 14) and PTC (47 vs 52).

Against standalone O, the selected SO fit added **one distinct join and eight distinct PTC successes** while losing six joins and eight PTC successes. This limited complementarity motivates the two-file Mac export. SO left 4.18% of Frozen's validation KL versus O's 5.32%. OD left even less despite its join losses. Masked agreement with the teacher did not reliably predict compositional execution.

**Text retention held on both horizons.** Mean 512-label BOS drift was −0.00458 for O, −0.00231 for SO and −0.00554 for OD. On the eight long documents, all three arms reduced mean BOS NLL relative to Frozen across both the full window and the final 1,024 labels. The paired O-minus-SO intervals include zero on all three BOS screens. These measurements address text prediction, with no long-context tool test.

[Protocol](#protocol-and-rate-decision) · [Per-seed scores](#per-seed-execution-and-validation) · [Spread](#variation-across-seeds) · [Tests](#paired-execution-tests) · [Ablations](#so-component-overlap) · [Text](#paired-document-retention) · [MLX files](#mlx-serving-export) · [Verification](#runtime-and-verification)

### Where joins failed

Counts are normal / reversed out of 40 joins per order. The state rows use 421 because the decisions were identical on repeat. Owner wrong includes null after a successful root owner call. Array means an array was supplied where the tool required one start package. A program can pass in one order and fail in the other. The strict column requires success in both.

| Fit | Strict | Owner right | Owner wrong | Array | .equals() | Syntax | Cap | Non-return | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O 421 | 37 | 37 / 37 | 1 / 1 | 2 / 2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| SO 421 | 9 | 9 / 9 | 0 / 0 | 31 / 31 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| SO low 421 | 32 | 32 / 32 | 2 / 2 | 5 / 5 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 | 0 / 0 |
| SO low 421 · S0 only | 24 | 24 / 24 | 0 / 0 | 14 / 14 | 0 / 0 | 0 / 0 | 2 / 2 | 0 / 0 | 0 / 0 |
| SO low 421 · O only | 26 | 26 / 26 | 0 / 0 | 14 / 14 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| OD 421 | 2 | 2 / 2 | 7 / 7 | 31 / 31 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| OD 422 | 2 | 3 / 2 | 18 / 19 | 19 / 19 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| OD 423 | 1 | 1 / 1 | 11 / 11 | 28 / 28 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

## Protocol and rate decision

The base was [B3](AIM2-STAGE-B3-JOINT-KL.md) commit `f1318fb56947951a0592ce461c0e504159d4c648`. Every student used frozen BF16 Dory 2.0 4B revision `af684721c4ab7e71eb63fb60b70146f2faae8aa5` at K4, with no owner-example tokens added. We reused the verified [B1](AIM2-STAGE-B1-CTX-TO-STATE.md) context teacher cache (36,674,845 bytes, SHA-256 `5b61ab69fe4812ec98081da1c5e5a94f754ad89d3ea55edd28a06e09721cc71f`). Its top 64 raw logits and log-sum-exp of the remaining vocabulary define the teacher partition. We used only forward KL on that partition at temperature one, with the pinned B4 assistant mask. The teacher's 327-token system prefix includes the 105-token owner demonstration.

The [trainer](../looplab/b4_fit.py) sets each seed after loading the same frozen assets. Every fit traverses the same ordered 703 rows at batch one, with 64,000 supervised tokens. Validation averages over all 7,068 masked targets in 78 rows. The optimizer uses separate AdamW groups for each active component, β₁ 0.9, β₂ 0.95, ε 1e−8, weight decay 0.1, global norm clip 1 and a cosine multiplier from one at step 1 to zero at 703. The initial logits of all eight fresh fits matched Frozen bit for bit on the first full B4 input. All active state tensors and OD's LoRA output factors had nonzero finite first-step gradients.

* **O** trains 11 FP32 readout offsets (2,162,688 values) at 3e−6. **SO** adds 11 learned initial states S0 for 4,325,376 values total. SO never instantiates a LoRA bank. Both state surfaces start at zero, and there is no data shuffle or dropout.
* **OD** combines O at 3e−6 with rank-eight visit-specific attention and feed-forward LoRA D at 1e−4. D seeds its input factors and starts its output factors at zero. OD has 13,959,168 trainable values and no learned S0. We verified and reused O 421 from B1 and OD 421 from B3, then trained both at 422 and 423.
* **SO rate selection** used only the two seed-421 pilots. The specified trigger was fewer than 30 strict joins or BOS drift above +0.010. To resolve “better,” we first preferred fits inside the BOS budget, then more strict joins, lower BOS drift and lower masked KL, in that order. A complete tie keeps the primary. The export uses the same comparison within the selected SO series and prefers the smallest seed on ties. PTC and the long panel played no role.

| Pilot | S0 LR | O LR | Strict /40 | PTC /172 | Δ BOS 512 | Masked KL | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SO 421 | 1e−4 | 3e−6 | 9 | 47 | +0.00099 | 0.0053697 | Triggered the check |
| SO low 421 | 3e−5 | 3e−6 | 32 | 54 | −0.00231 | 0.0060217 | Selected for seeds 422 and 423 |

The freshly trained primary reproduced the B1 SO parameter fingerprint and all 703 recorded losses, gradient norms, label counts and rates. Lowering S0 reduced array-argument errors from 31 to five per order. Two wrong-owner answers and one non-return accounted for the remaining selected SO failures. The primary did achieve lower validation KL. The improvement in joins would have been missed by selecting on KL alone. All primary-pilot results and both of its isolated halves remain visible in the individual tables. The pooled SO and component statistics include only the selected rate.

### Evaluation and independence

We used the [Stage A](AIM2-PILOT-STATE-OFFSET.md) deterministic K4 prompts, generation caps and execution graders. Each new endpoint generated 300 scripts from 119,416 input tokens. The 80 graph programs each ran in two result orders. PTC has 136 prompts and 172 scored executions across worlds, with 48 Dev, 40 Held and 84 Store. Switch requires both Store worlds of a pair to pass. A1 has 84 supplied-record cases. Each journal was graded twice on CPU. For each SO fit we loaded S0 and O separately from the original checkpoint, checked that the active tensors exactly partition its contents, and repeated all measures without any optimizer step.

The short panel contains 32 paired FineWeb-Edu documents. The [B2b long panel](AIM2-STAGE-B2B-HORIZON.md#which-documents-qualified) contains the same eight eligible documents with zero shared eight-token spans against B4 train or validation. The panel SHA-256 is `f7faf9e1314dd8242e0526a864f61714620915847599e7ba841ac25df555f733`. Five starts are unchanged and three shift left just enough to fit 2,049 IDs. Each 2,048-label score uses a single unbroken K4 prefill with fresh caches. BOS adds ID 1 and discards its first logit so targets are identical. The final 1,024 labels keep the entire earlier context. All 256 short replays at original starts (16 new endpoints × eight documents × two boundaries) reproduced every archived short-band mean exactly.

Repeated inputs and deterministic state initialization constrain the inference. Seed 421 also selected the S0 rate using the join panel itself. The pooled tests below are descriptive for these runs. A shared-item sign test avoids counting repeated items as independent, but cannot remove rate-selection bias or dependence among related graph and tool templates. The bootstrap samples documents paired across arms, conditional on these fits. It cannot measure uncertainty over independent training corpora or unseen tool tasks.

## Per-seed execution and validation

The three-seed SO series uses SO low 421, SO low 422, SO low 423. S0 only and O only use the corresponding joint fit with its other surface disabled. O 421 and OD 421 are archived controls. The Both column counts LOGIC-V2 passes in both orders. Strict joins require the correct root owner call in both. The .equals() column counts joins with that fault in either order.

| Arm | Normal /80 | Reversed /80 | Both /80 | Reach /40 | Join /40 | Strict /40 | .equals() /40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 48 | 48 | 48 | 40 | 8 | 8 | 0 |
| O 421 | 77 | 77 | 77 | 40 | 37 | 37 | 0 |
| O 422 | 77 | 77 | 77 | 40 | 37 | 37 | 0 |
| O 423 | 77 | 77 | 77 | 40 | 37 | 37 | 0 |
| OD 421 | 42 | 42 | 42 | 40 | 2 | 2 | 0 |
| OD 422 | 43 | 42 | 42 | 40 | 2 | 2 | 0 |
| OD 423 | 41 | 41 | 41 | 40 | 1 | 1 | 0 |
| SO 421 | 49 | 49 | 49 | 40 | 9 | 9 | 0 |
| SO low 421 | 72 | 72 | 72 | 40 | 32 | 32 | 0 |
| SO low 422 | 72 | 72 | 72 | 40 | 32 | 32 | 0 |
| SO low 423 | 72 | 72 | 72 | 40 | 32 | 32 | 0 |
| SO 421 · S0 only | 54 | 54 | 54 | 40 | 14 | 14 | 0 |
| SO low 421 · S0 only | 64 | 64 | 64 | 40 | 24 | 24 | 0 |
| SO low 422 · S0 only | 64 | 64 | 64 | 40 | 24 | 24 | 0 |
| SO low 423 · S0 only | 64 | 64 | 64 | 40 | 24 | 24 | 0 |
| SO 421 · O only | 49 | 49 | 49 | 40 | 9 | 9 | 0 |
| SO low 421 · O only | 66 | 66 | 66 | 40 | 26 | 26 | 0 |
| SO low 422 · O only | 66 | 66 | 66 | 40 | 26 | 26 | 0 |
| SO low 423 · O only | 66 | 66 | 66 | 40 | 26 | 26 | 0 |

| Arm | PTC /172 | Dev /48 | Eval /124 | Held /40 | Store /84 | Switch /20 | A1 /84 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2 | 0 | 2 | 0 | 2 | 1 | 84 |
| O 421 | 54 | 9 | 45 | 4 | 41 | 15 | 84 |
| O 422 | 54 | 9 | 45 | 4 | 41 | 15 | 84 |
| O 423 | 54 | 9 | 45 | 4 | 41 | 15 | 84 |
| OD 421 | 60 | 12 | 48 | 0 | 48 | 17 | 84 |
| OD 422 | 50 | 13 | 37 | 0 | 37 | 14 | 84 |
| OD 423 | 57 | 10 | 47 | 1 | 46 | 16 | 84 |
| SO 421 | 47 | 12 | 35 | 1 | 34 | 12 | 84 |
| SO low 421 | 54 | 12 | 42 | 2 | 40 | 14 | 84 |
| SO low 422 | 54 | 12 | 42 | 2 | 40 | 14 | 84 |
| SO low 423 | 54 | 12 | 42 | 2 | 40 | 14 | 84 |
| SO 421 · S0 only | 52 | 13 | 39 | 1 | 38 | 14 | 84 |
| SO low 421 · S0 only | 30 | 3 | 27 | 1 | 26 | 10 | 84 |
| SO low 422 · S0 only | 30 | 3 | 27 | 1 | 26 | 10 | 84 |
| SO low 423 · S0 only | 30 | 3 | 27 | 1 | 26 | 10 | 84 |
| SO 421 · O only | 37 | 4 | 33 | 3 | 30 | 12 | 84 |
| SO low 421 · O only | 36 | 7 | 29 | 2 | 27 | 10 | 84 |
| SO low 422 · O only | 36 | 7 | 29 | 2 | 27 | 10 | 84 |
| SO low 423 · O only | 36 | 7 | 29 | 2 | 27 | 10 | 84 |

KL left is 100 × masked validation KL / Frozen KL. The historical 512-label screen requires mean drift ≤ +0.05 nats on both boundaries and A1 ≥ 75/84. The SO pilot uses a separate +0.010 BOS budget.

| Arm | KL | KL left % | Δ bare | Δ BOS | Prior screen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0.1439093 | 100.00 | +0.00000 | +0.00000 | Pass |
| O 421 | 0.0076569 | 5.32 | -0.00426 | -0.00458 | Pass |
| O 422 | 0.0076569 | 5.32 | -0.00426 | -0.00458 | Pass |
| O 423 | 0.0076569 | 5.32 | -0.00426 | -0.00458 | Pass |
| OD 421 | 0.0045638 | 3.17 | -0.00588 | -0.00607 | Pass |
| OD 422 | 0.0045664 | 3.17 | -0.00482 | -0.00552 | Pass |
| OD 423 | 0.0045408 | 3.16 | -0.00504 | -0.00502 | Pass |
| SO 421 | 0.0053697 | 3.73 | +0.00061 | +0.00099 | Pass |
| SO low 421 | 0.0060217 | 4.18 | -0.00529 | -0.00231 | Pass |
| SO low 422 | 0.0060217 | 4.18 | -0.00529 | -0.00231 | Pass |
| SO low 423 | 0.0060217 | 4.18 | -0.00529 | -0.00231 | Pass |
| SO 421 · S0 only | 0.0145941 | 10.14 | +0.00329 | +0.00419 | Pass |
| SO low 421 · S0 only | 0.0346758 | 24.10 | -0.00059 | +0.00278 | Pass |
| SO low 422 · S0 only | 0.0346758 | 24.10 | -0.00059 | +0.00278 | Pass |
| SO low 423 · S0 only | 0.0346758 | 24.10 | -0.00059 | +0.00278 | Pass |
| SO 421 · O only | 0.0512302 | 35.60 | -0.00348 | -0.00440 | Pass |
| SO low 421 · O only | 0.0273859 | 19.03 | -0.00637 | -0.00617 | Pass |
| SO low 422 · O only | 0.0273859 | 19.03 | -0.00637 | -0.00617 | Pass |
| SO low 423 · O only | 0.0273859 | 19.03 | -0.00637 | -0.00617 | Pass |

## Variation across seeds

Each cell gives mean ± sample SD [min, max] across the three fits. Repeated deterministic outcomes can have zero spread. The seeds reuse the same evaluation items.

| Metric | SO | O | OD | S0 only | O only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normal /80 | 72.00 ± 0.00 [72.00, 72.00] | 77.00 ± 0.00 [77.00, 77.00] | 42.00 ± 1.00 [41.00, 43.00] | 64.00 ± 0.00 [64.00, 64.00] | 66.00 ± 0.00 [66.00, 66.00] |
| Reversed /80 | 72.00 ± 0.00 [72.00, 72.00] | 77.00 ± 0.00 [77.00, 77.00] | 41.67 ± 0.58 [41.00, 42.00] | 64.00 ± 0.00 [64.00, 64.00] | 66.00 ± 0.00 [66.00, 66.00] |
| Both /80 | 72.00 ± 0.00 [72.00, 72.00] | 77.00 ± 0.00 [77.00, 77.00] | 41.67 ± 0.58 [41.00, 42.00] | 64.00 ± 0.00 [64.00, 64.00] | 66.00 ± 0.00 [66.00, 66.00] |
| Reach /40 | 40.00 ± 0.00 [40.00, 40.00] | 40.00 ± 0.00 [40.00, 40.00] | 40.00 ± 0.00 [40.00, 40.00] | 40.00 ± 0.00 [40.00, 40.00] | 40.00 ± 0.00 [40.00, 40.00] |
| Join /40 | 32.00 ± 0.00 [32.00, 32.00] | 37.00 ± 0.00 [37.00, 37.00] | 1.67 ± 0.58 [1.00, 2.00] | 24.00 ± 0.00 [24.00, 24.00] | 26.00 ± 0.00 [26.00, 26.00] |
| Strict /40 | 32.00 ± 0.00 [32.00, 32.00] | 37.00 ± 0.00 [37.00, 37.00] | 1.67 ± 0.58 [1.00, 2.00] | 24.00 ± 0.00 [24.00, 24.00] | 26.00 ± 0.00 [26.00, 26.00] |
| .equals() /40 | 0.00 ± 0.00 [0.00, 0.00] | 0.00 ± 0.00 [0.00, 0.00] | 0.00 ± 0.00 [0.00, 0.00] | 0.00 ± 0.00 [0.00, 0.00] | 0.00 ± 0.00 [0.00, 0.00] |
| PTC /172 | 54.00 ± 0.00 [54.00, 54.00] | 54.00 ± 0.00 [54.00, 54.00] | 55.67 ± 5.13 [50.00, 60.00] | 30.00 ± 0.00 [30.00, 30.00] | 36.00 ± 0.00 [36.00, 36.00] |
| Dev /48 | 12.00 ± 0.00 [12.00, 12.00] | 9.00 ± 0.00 [9.00, 9.00] | 11.67 ± 1.53 [10.00, 13.00] | 3.00 ± 0.00 [3.00, 3.00] | 7.00 ± 0.00 [7.00, 7.00] |
| Eval /124 | 42.00 ± 0.00 [42.00, 42.00] | 45.00 ± 0.00 [45.00, 45.00] | 44.00 ± 6.08 [37.00, 48.00] | 27.00 ± 0.00 [27.00, 27.00] | 29.00 ± 0.00 [29.00, 29.00] |
| Held /40 | 2.00 ± 0.00 [2.00, 2.00] | 4.00 ± 0.00 [4.00, 4.00] | 0.33 ± 0.58 [0.00, 1.00] | 1.00 ± 0.00 [1.00, 1.00] | 2.00 ± 0.00 [2.00, 2.00] |
| Store /84 | 40.00 ± 0.00 [40.00, 40.00] | 41.00 ± 0.00 [41.00, 41.00] | 43.67 ± 5.86 [37.00, 48.00] | 26.00 ± 0.00 [26.00, 26.00] | 27.00 ± 0.00 [27.00, 27.00] |
| Switch /20 | 14.00 ± 0.00 [14.00, 14.00] | 15.00 ± 0.00 [15.00, 15.00] | 15.67 ± 1.53 [14.00, 17.00] | 10.00 ± 0.00 [10.00, 10.00] | 10.00 ± 0.00 [10.00, 10.00] |
| A1 /84 | 84.00 ± 0.00 [84.00, 84.00] | 84.00 ± 0.00 [84.00, 84.00] | 84.00 ± 0.00 [84.00, 84.00] | 84.00 ± 0.00 [84.00, 84.00] | 84.00 ± 0.00 [84.00, 84.00] |
| KL | 0.0060217 ± 0.0000000 [0.0060217, 0.0060217] | 0.0076569 ± 0.0000000 [0.0076569, 0.0076569] | 0.0045570 ± 0.0000141 [0.0045408, 0.0045664] | 0.0346758 ± 0.0000000 [0.0346758, 0.0346758] | 0.0273859 ± 0.0000000 [0.0273859, 0.0273859] |
| KL left % | 4.18 ± 0.00 [4.18, 4.18] | 5.32 ± 0.00 [5.32, 5.32] | 3.17 ± 0.01 [3.16, 3.17] | 24.10 ± 0.00 [24.10, 24.10] | 19.03 ± 0.00 [19.03, 19.03] |
| BARE 1–512 | 2.74796 ± 0.00000 [2.74796, 2.74796] | 2.74899 ± 0.00000 [2.74899, 2.74899] | 2.74800 ± 0.00056 [2.74736, 2.74843] | 2.75265 ± 0.00000 [2.75265, 2.75265] | 2.74688 ± 0.00000 [2.74688, 2.74688] |
| Δ BARE 1–512 | -0.00529 ± 0.00000 [-0.00529, -0.00529] | -0.00426 ± 0.00000 [-0.00426, -0.00426] | -0.00525 ± 0.00056 [-0.00588, -0.00482] | -0.00059 ± 0.00000 [-0.00059, -0.00059] | -0.00637 ± 0.00000 [-0.00637, -0.00637] |
| BOS 1–512 | 2.74344 ± 0.00000 [2.74344, 2.74344] | 2.74117 ± 0.00000 [2.74117, 2.74117] | 2.74022 ± 0.00053 [2.73968, 2.74073] | 2.74853 ± 0.00000 [2.74853, 2.74853] | 2.73958 ± 0.00000 [2.73958, 2.73958] |
| Δ BOS 1–512 | -0.00231 ± 0.00000 [-0.00231, -0.00231] | -0.00458 ± 0.00000 [-0.00458, -0.00458] | -0.00554 ± 0.00053 [-0.00607, -0.00502] | 0.00278 ± 0.00000 [0.00278, 0.00278] | -0.00617 ± 0.00000 [-0.00617, -0.00617] |
| BARE 1–2048 | 2.54813 ± 0.00000 [2.54813, 2.54813] | 2.54914 ± 0.00000 [2.54914, 2.54914] | 2.54917 ± 0.00072 [2.54834, 2.54962] | 2.55288 ± 0.00000 [2.55288, 2.55288] | 2.54811 ± 0.00000 [2.54811, 2.54811] |
| Δ BARE 1–2048 | -0.00598 ± 0.00000 [-0.00598, -0.00598] | -0.00497 ± 0.00000 [-0.00497, -0.00497] | -0.00494 ± 0.00072 [-0.00577, -0.00448] | -0.00123 ± 0.00000 [-0.00123, -0.00123] | -0.00600 ± 0.00000 [-0.00600, -0.00600] |
| BOS 1–2048 | 2.55257 ± 0.00000 [2.55257, 2.55257] | 2.55152 ± 0.00000 [2.55152, 2.55152] | 2.55241 ± 0.00062 [2.55169, 2.55280] | 2.55678 ± 0.00000 [2.55678, 2.55678] | 2.55155 ± 0.00000 [2.55155, 2.55155] |
| Δ BOS 1–2048 | -0.00457 ± 0.00000 [-0.00457, -0.00457] | -0.00562 ± 0.00000 [-0.00562, -0.00562] | -0.00474 ± 0.00062 [-0.00546, -0.00434] | -0.00037 ± 0.00000 [-0.00037, -0.00037] | -0.00560 ± 0.00000 [-0.00560, -0.00560] |
| BARE 1025–2048 | 2.40089 ± 0.00000 [2.40089, 2.40089] | 2.40167 ± 0.00000 [2.40167, 2.40167] | 2.40271 ± 0.00081 [2.40180, 2.40337] | 2.40429 ± 0.00000 [2.40429, 2.40429] | 2.40149 ± 0.00000 [2.40149, 2.40149] |
| Δ BARE 1025–2048 | -0.00550 ± 0.00000 [-0.00550, -0.00550] | -0.00472 ± 0.00000 [-0.00472, -0.00472] | -0.00368 ± 0.00081 [-0.00458, -0.00301] | -0.00210 ± 0.00000 [-0.00210, -0.00210] | -0.00490 ± 0.00000 [-0.00490, -0.00490] |
| BOS 1025–2048 | 2.40646 ± 0.00000 [2.40646, 2.40646] | 2.40652 ± 0.00000 [2.40652, 2.40652] | 2.40873 ± 0.00071 [2.40801, 2.40941] | 2.41031 ± 0.00000 [2.41031, 2.41031] | 2.40730 ± 0.00000 [2.40730, 2.40730] |
| Δ BOS 1025–2048 | -0.00645 ± 0.00000 [-0.00645, -0.00645] | -0.00639 ± 0.00000 [-0.00639, -0.00639] | -0.00418 ± 0.00071 [-0.00491, -0.00350] | -0.00261 ± 0.00000 [-0.00261, -0.00261] | -0.00561 ± 0.00000 [-0.00561, -0.00561] |

### Totals over three seed–item pairs per item

| Arm | Strict /120 | PTC /516 | Held /120 | Store /252 | .equals() /120 | A1 /252 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SO | 96 | 162 | 6 | 120 | 0 | 252 |
| O | 111 | 162 | 12 | 123 | 0 | 252 |
| OD | 5 | 167 | 1 | 131 | 0 | 252 |
| S0 only | 72 | 90 | 3 | 78 | 0 | 252 |
| O only | 78 | 108 | 6 | 81 | 0 | 252 |

## Paired execution tests

Cells show first-arm wins/losses (two-sided exact p) on the same items. McNemar tests use discordances within each seed and in the pooled seed–item pairs. The pooled counts repeat each item three times, so their nominal p-values can overstate the evidence. The shared-item sensitivity test sums the three pass differences per item, then applies an exact sign test. Zero sums are ties. P-values are unadjusted.

| Pair | Sample · joins/PTC | Strict joins | PTC |
| --- | ---: | ---: | ---: |
| O vs SO | 421 · 40/172 | 6/1 (0.125) | 8/8 (1) |
| O vs SO | 422 · 40/172 | 6/1 (0.125) | 8/8 (1) |
| O vs SO | 423 · 40/172 | 6/1 (0.125) | 8/8 (1) |
| O vs SO | Pooled · 120/516 | 18/3 (0.00148964) | 24/24 (1) |
| O vs SO | Shared · 40/172 | 6/1 (0.125) | 8/8 (1) |
| O vs OD | 421 · 40/172 | 35/0 (5.82077e-11) | 6/12 (0.237885) |
| O vs OD | 422 · 40/172 | 35/0 (5.82077e-11) | 16/12 (0.571588) |
| O vs OD | 423 · 40/172 | 36/0 (2.91038e-11) | 9/12 (0.663624) |
| O vs OD | Pooled · 120/516 | 106/0 (2.46519e-32) | 31/36 (0.625407) |
| O vs OD | Shared · 40/172 | 37/0 (1.45519e-11) | 17/15 (0.86005) |
| SO vs OD | 421 · 40/172 | 30/0 (1.86265e-09) | 5/11 (0.210114) |
| SO vs OD | 422 · 40/172 | 30/0 (1.86265e-09) | 15/11 (0.557197) |
| SO vs OD | 423 · 40/172 | 31/0 (9.31323e-10) | 8/11 (0.647606) |
| SO vs OD | Pooled · 120/516 | 91/0 (8.07794e-28) | 28/33 (0.608921) |
| SO vs OD | Shared · 40/172 | 32/0 (4.65661e-10) | 15/15 (1) |
| SO vs S0 only | 421 · 40/172 | 10/2 (0.0385742) | 29/5 (3.85582e-05) |
| SO vs S0 only | 422 · 40/172 | 10/2 (0.0385742) | 29/5 (3.85582e-05) |
| SO vs S0 only | 423 · 40/172 | 10/2 (0.0385742) | 29/5 (3.85582e-05) |
| SO vs S0 only | Pooled · 120/516 | 30/6 (6.96017e-05) | 87/15 (1.6534e-13) |
| SO vs S0 only | Shared · 40/172 | 10/2 (0.0385742) | 29/5 (3.85582e-05) |
| SO vs O only | 421 · 40/172 | 7/1 (0.0703125) | 25/7 (0.0021024) |
| SO vs O only | 422 · 40/172 | 7/1 (0.0703125) | 25/7 (0.0021024) |
| SO vs O only | 423 · 40/172 | 7/1 (0.0703125) | 25/7 (0.0021024) |
| SO vs O only | Pooled · 120/516 | 21/3 (0.000277162) | 75/21 (2.70693e-08) |
| SO vs O only | Shared · 40/172 | 7/1 (0.0703125) | 25/7 (0.0021024) |

## SO component overlap

Each cell gives joint passes / items classified by which isolated halves pass. The last column shows joint-only gains. Failures in the other columns count lost successes. A dash marks an empty set.

| Joint fit | Panel | Both | Only S0 | Only O | Neither |
| --- | ---: | ---: | ---: | ---: | ---: |
| SO 421 | Strict joins | 8/9 | 1/5 | — | 0/26 |
| SO 421 | PTC | 23/28 | 16/24 | 0/9 | 8/111 |
| SO 421 | Held | 0/1 | — | 0/2 | 1/37 |
| SO 421 | Store | 19/23 | 11/15 | 0/7 | 4/39 |
| SO 421 | Switch | 8/9 | 4/5 | 0/3 | 0/3 |
| SO low 421 | Strict joins | 21/22 | 1/2 | 4/4 | 6/12 |
| SO low 421 | PTC | 21/25 | 4/5 | 8/11 | 21/131 |
| SO low 421 | Held | — | 0/1 | 1/2 | 1/37 |
| SO low 421 | Store | 18/22 | 4/4 | 3/5 | 15/53 |
| SO low 421 | Switch | 7/8 | 2/2 | 1/2 | 4/8 |
| SO low 422 | Strict joins | 21/22 | 1/2 | 4/4 | 6/12 |
| SO low 422 | PTC | 21/25 | 4/5 | 8/11 | 21/131 |
| SO low 422 | Held | — | 0/1 | 1/2 | 1/37 |
| SO low 422 | Store | 18/22 | 4/4 | 3/5 | 15/53 |
| SO low 422 | Switch | 7/8 | 2/2 | 1/2 | 4/8 |
| SO low 423 | Strict joins | 21/22 | 1/2 | 4/4 | 6/12 |
| SO low 423 | PTC | 21/25 | 4/5 | 8/11 | 21/131 |
| SO low 423 | Held | — | 0/1 | 1/2 | 1/37 |
| SO low 423 | Store | 18/22 | 4/4 | 3/5 | 15/53 |
| SO low 423 | Switch | 7/8 | 2/2 | 1/2 | 4/8 |

## Paired document retention

NLL is in nats per label. Δ subtracts Frozen. Brackets give percentile 95% intervals from 20,000 paired document resamples with NumPy `default_rng(421)`. The last five rows average each document across the three fits before resampling. These intervals describe document variation conditional on the fits.

### Labels 1–512 on 32 documents

| Arm | Bare NLL [95%] | Δ bare [95%] | BOS NLL [95%] | Δ BOS [95%] |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 2.75325 [2.58730, 2.92000] | — | 2.74575 [2.57943, 2.91358] | — |
| O 421 | 2.74899 [2.58323, 2.91578] | -0.00426 [-0.00560, -0.00295] | 2.74117 [2.57525, 2.90868] | -0.00458 [-0.00599, -0.00313] |
| O 422 | 2.74899 [2.58323, 2.91578] | -0.00426 [-0.00560, -0.00295] | 2.74117 [2.57525, 2.90868] | -0.00458 [-0.00599, -0.00313] |
| O 423 | 2.74899 [2.58323, 2.91578] | -0.00426 [-0.00560, -0.00295] | 2.74117 [2.57525, 2.90868] | -0.00458 [-0.00599, -0.00313] |
| OD 421 | 2.74736 [2.58152, 2.91411] | -0.00588 [-0.00719, -0.00455] | 2.73968 [2.57309, 2.90754] | -0.00607 [-0.00724, -0.00491] |
| OD 422 | 2.74843 [2.58270, 2.91521] | -0.00482 [-0.00602, -0.00364] | 2.74023 [2.57402, 2.90822] | -0.00552 [-0.00660, -0.00445] |
| OD 423 | 2.74821 [2.58217, 2.91514] | -0.00504 [-0.00628, -0.00380] | 2.74073 [2.57425, 2.90850] | -0.00502 [-0.00604, -0.00401] |
| SO 421 | 2.75386 [2.58720, 2.92166] | +0.00061 [-0.00272, +0.00404] | 2.74674 [2.57934, 2.91500] | +0.00099 [-0.00276, +0.00467] |
| SO low 421 | 2.74796 [2.58168, 2.91542] | -0.00529 [-0.00706, -0.00354] | 2.74344 [2.57644, 2.91179] | -0.00231 [-0.00502, +0.00041] |
| SO low 422 | 2.74796 [2.58168, 2.91542] | -0.00529 [-0.00706, -0.00354] | 2.74344 [2.57644, 2.91179] | -0.00231 [-0.00502, +0.00041] |
| SO low 423 | 2.74796 [2.58168, 2.91542] | -0.00529 [-0.00706, -0.00354] | 2.74344 [2.57644, 2.91179] | -0.00231 [-0.00502, +0.00041] |
| SO 421 · S0 only | 2.75654 [2.58932, 2.92451] | +0.00329 [+0.00001, +0.00672] | 2.74994 [2.58264, 2.91845] | +0.00419 [+0.00059, +0.00779] |
| SO low 421 · S0 only | 2.75265 [2.58631, 2.91987] | -0.00059 [-0.00187, +0.00068] | 2.74853 [2.58148, 2.91682] | +0.00278 [+0.00085, +0.00490] |
| SO low 422 · S0 only | 2.75265 [2.58631, 2.91987] | -0.00059 [-0.00187, +0.00068] | 2.74853 [2.58148, 2.91682] | +0.00278 [+0.00085, +0.00490] |
| SO low 423 · S0 only | 2.75265 [2.58631, 2.91987] | -0.00059 [-0.00187, +0.00068] | 2.74853 [2.58148, 2.91682] | +0.00278 [+0.00085, +0.00490] |
| SO 421 · O only | 2.74976 [2.58368, 2.91690] | -0.00348 [-0.00455, -0.00245] | 2.74135 [2.57490, 2.90902] | -0.00440 [-0.00543, -0.00330] |
| SO low 421 · O only | 2.74688 [2.58108, 2.91373] | -0.00637 [-0.00731, -0.00543] | 2.73958 [2.57317, 2.90731] | -0.00617 [-0.00723, -0.00509] |
| SO low 422 · O only | 2.74688 [2.58108, 2.91373] | -0.00637 [-0.00731, -0.00543] | 2.73958 [2.57317, 2.90731] | -0.00617 [-0.00723, -0.00509] |
| SO low 423 · O only | 2.74688 [2.58108, 2.91373] | -0.00637 [-0.00731, -0.00543] | 2.73958 [2.57317, 2.90731] | -0.00617 [-0.00723, -0.00509] |
| SO | 2.74796 [2.58168, 2.91542] | -0.00529 [-0.00706, -0.00354] | 2.74344 [2.57644, 2.91179] | -0.00231 [-0.00502, +0.00041] |
| O | 2.74899 [2.58323, 2.91578] | -0.00426 [-0.00560, -0.00295] | 2.74117 [2.57525, 2.90868] | -0.00458 [-0.00599, -0.00313] |
| OD | 2.74800 [2.58215, 2.91485] | -0.00525 [-0.00639, -0.00412] | 2.74022 [2.57391, 2.90809] | -0.00554 [-0.00656, -0.00453] |
| S0 only | 2.75265 [2.58631, 2.91987] | -0.00059 [-0.00187, +0.00068] | 2.74853 [2.58148, 2.91682] | +0.00278 [+0.00085, +0.00490] |
| O only | 2.74688 [2.58108, 2.91373] | -0.00637 [-0.00731, -0.00543] | 2.73958 [2.57317, 2.90731] | -0.00617 [-0.00723, -0.00509] |

### Labels 1–2048 on 8 documents

| Arm | Bare NLL [95%] | Δ bare [95%] | BOS NLL [95%] | Δ BOS [95%] |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 2.55411 [2.28891, 2.81962] | — | 2.55715 [2.29475, 2.81955] | — |
| O 421 | 2.54914 [2.28473, 2.81359] | -0.00497 [-0.00695, -0.00269] | 2.55152 [2.29117, 2.81237] | -0.00562 [-0.00823, -0.00304] |
| O 422 | 2.54914 [2.28473, 2.81359] | -0.00497 [-0.00695, -0.00269] | 2.55152 [2.29117, 2.81237] | -0.00562 [-0.00823, -0.00304] |
| O 423 | 2.54914 [2.28473, 2.81359] | -0.00497 [-0.00695, -0.00269] | 2.55152 [2.29117, 2.81237] | -0.00562 [-0.00823, -0.00304] |
| OD 421 | 2.54834 [2.28406, 2.81348] | -0.00577 [-0.00708, -0.00454] | 2.55169 [2.29018, 2.81349] | -0.00546 [-0.00691, -0.00403] |
| OD 422 | 2.54955 [2.28450, 2.81490] | -0.00456 [-0.00565, -0.00358] | 2.55280 [2.29155, 2.81411] | -0.00434 [-0.00540, -0.00328] |
| OD 423 | 2.54962 [2.28484, 2.81431] | -0.00448 [-0.00581, -0.00320] | 2.55273 [2.29129, 2.81410] | -0.00441 [-0.00533, -0.00335] |
| SO 421 | 2.54908 [2.28314, 2.81461] | -0.00502 [-0.00739, -0.00312] | 2.55253 [2.29072, 2.81466] | -0.00461 [-0.00683, -0.00258] |
| SO low 421 | 2.54813 [2.28343, 2.81326] | -0.00598 [-0.00806, -0.00422] | 2.55257 [2.29112, 2.81403] | -0.00457 [-0.00611, -0.00308] |
| SO low 422 | 2.54813 [2.28343, 2.81326] | -0.00598 [-0.00806, -0.00422] | 2.55257 [2.29112, 2.81403] | -0.00457 [-0.00611, -0.00308] |
| SO low 423 | 2.54813 [2.28343, 2.81326] | -0.00598 [-0.00806, -0.00422] | 2.55257 [2.29112, 2.81403] | -0.00457 [-0.00611, -0.00308] |
| SO 421 · S0 only | 2.55169 [2.28552, 2.81787] | -0.00242 [-0.00429, -0.00103] | 2.55561 [2.29304, 2.81862] | -0.00154 [-0.00356, +0.00034] |
| SO low 421 · S0 only | 2.55288 [2.28709, 2.81885] | -0.00123 [-0.00231, -0.00024] | 2.55678 [2.29448, 2.81911] | -0.00037 [-0.00143, +0.00057] |
| SO low 422 · S0 only | 2.55288 [2.28709, 2.81885] | -0.00123 [-0.00231, -0.00024] | 2.55678 [2.29448, 2.81911] | -0.00037 [-0.00143, +0.00057] |
| SO low 423 · S0 only | 2.55288 [2.28709, 2.81885] | -0.00123 [-0.00231, -0.00024] | 2.55678 [2.29448, 2.81911] | -0.00037 [-0.00143, +0.00057] |
| SO 421 · O only | 2.55045 [2.28590, 2.81575] | -0.00366 [-0.00463, -0.00262] | 2.55307 [2.29126, 2.81520] | -0.00407 [-0.00505, -0.00311] |
| SO low 421 · O only | 2.54811 [2.28403, 2.81264] | -0.00600 [-0.00735, -0.00460] | 2.55155 [2.29041, 2.81269] | -0.00560 [-0.00666, -0.00449] |
| SO low 422 · O only | 2.54811 [2.28403, 2.81264] | -0.00600 [-0.00735, -0.00460] | 2.55155 [2.29041, 2.81269] | -0.00560 [-0.00666, -0.00449] |
| SO low 423 · O only | 2.54811 [2.28403, 2.81264] | -0.00600 [-0.00735, -0.00460] | 2.55155 [2.29041, 2.81269] | -0.00560 [-0.00666, -0.00449] |
| SO | 2.54813 [2.28343, 2.81326] | -0.00598 [-0.00806, -0.00422] | 2.55257 [2.29112, 2.81403] | -0.00457 [-0.00611, -0.00308] |
| O | 2.54914 [2.28473, 2.81359] | -0.00497 [-0.00695, -0.00269] | 2.55152 [2.29117, 2.81237] | -0.00562 [-0.00823, -0.00304] |
| OD | 2.54917 [2.28445, 2.81423] | -0.00494 [-0.00609, -0.00392] | 2.55241 [2.29103, 2.81403] | -0.00474 [-0.00570, -0.00380] |
| S0 only | 2.55288 [2.28709, 2.81885] | -0.00123 [-0.00231, -0.00024] | 2.55678 [2.29448, 2.81911] | -0.00037 [-0.00143, +0.00057] |
| O only | 2.54811 [2.28403, 2.81264] | -0.00600 [-0.00735, -0.00460] | 2.55155 [2.29041, 2.81269] | -0.00560 [-0.00666, -0.00449] |

### Labels 1025–2048 on 8 documents

| Arm | Bare NLL [95%] | Δ bare [95%] | BOS NLL [95%] | Δ BOS [95%] |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 2.40638 [2.13600, 2.67212] | — | 2.41291 [2.14464, 2.67500] | — |
| O 421 | 2.40167 [2.13271, 2.66584] | -0.00472 [-0.00685, -0.00195] | 2.40652 [2.13973, 2.66699] | -0.00639 [-0.01035, -0.00307] |
| O 422 | 2.40167 [2.13271, 2.66584] | -0.00472 [-0.00685, -0.00195] | 2.40652 [2.13973, 2.66699] | -0.00639 [-0.01035, -0.00307] |
| O 423 | 2.40167 [2.13271, 2.66584] | -0.00472 [-0.00685, -0.00195] | 2.40652 [2.13973, 2.66699] | -0.00639 [-0.01035, -0.00307] |
| OD 421 | 2.40180 [2.13189, 2.66723] | -0.00458 [-0.00623, -0.00323] | 2.40801 [2.13935, 2.67027] | -0.00491 [-0.00593, -0.00407] |
| OD 422 | 2.40337 [2.13362, 2.66858] | -0.00301 [-0.00429, -0.00163] | 2.40941 [2.14198, 2.67079] | -0.00350 [-0.00478, -0.00198] |
| OD 423 | 2.40295 [2.13289, 2.66838] | -0.00344 [-0.00509, -0.00188] | 2.40878 [2.13983, 2.67061] | -0.00413 [-0.00512, -0.00311] |
| SO 421 | 2.39988 [2.13078, 2.66553] | -0.00650 [-0.00817, -0.00486] | 2.40565 [2.13761, 2.66698] | -0.00726 [-0.00891, -0.00542] |
| SO low 421 | 2.40089 [2.13176, 2.66586] | -0.00550 [-0.00781, -0.00347] | 2.40646 [2.13825, 2.66725] | -0.00645 [-0.00825, -0.00462] |
| SO low 422 | 2.40089 [2.13176, 2.66586] | -0.00550 [-0.00781, -0.00347] | 2.40646 [2.13825, 2.66725] | -0.00645 [-0.00825, -0.00462] |
| SO low 423 | 2.40089 [2.13176, 2.66586] | -0.00550 [-0.00781, -0.00347] | 2.40646 [2.13825, 2.66725] | -0.00645 [-0.00825, -0.00462] |
| SO 421 · S0 only | 2.40187 [2.13302, 2.66708] | -0.00451 [-0.00629, -0.00270] | 2.40797 [2.13977, 2.66984] | -0.00494 [-0.00630, -0.00351] |
| SO low 421 · S0 only | 2.40429 [2.13477, 2.66992] | -0.00210 [-0.00361, -0.00066] | 2.41031 [2.14137, 2.67212] | -0.00261 [-0.00382, -0.00166] |
| SO low 422 · S0 only | 2.40429 [2.13477, 2.66992] | -0.00210 [-0.00361, -0.00066] | 2.41031 [2.14137, 2.67212] | -0.00261 [-0.00382, -0.00166] |
| SO low 423 · S0 only | 2.40429 [2.13477, 2.66992] | -0.00210 [-0.00361, -0.00066] | 2.41031 [2.14137, 2.67212] | -0.00261 [-0.00382, -0.00166] |
| SO 421 · O only | 2.40373 [2.13428, 2.66927] | -0.00266 [-0.00382, -0.00145] | 2.40877 [2.14017, 2.67131] | -0.00414 [-0.00543, -0.00292] |
| SO low 421 · O only | 2.40149 [2.13224, 2.66652] | -0.00490 [-0.00669, -0.00335] | 2.40730 [2.13827, 2.66871] | -0.00561 [-0.00708, -0.00442] |
| SO low 422 · O only | 2.40149 [2.13224, 2.66652] | -0.00490 [-0.00669, -0.00335] | 2.40730 [2.13827, 2.66871] | -0.00561 [-0.00708, -0.00442] |
| SO low 423 · O only | 2.40149 [2.13224, 2.66652] | -0.00490 [-0.00669, -0.00335] | 2.40730 [2.13827, 2.66871] | -0.00561 [-0.00708, -0.00442] |
| SO | 2.40089 [2.13176, 2.66586] | -0.00550 [-0.00781, -0.00347] | 2.40646 [2.13825, 2.66725] | -0.00645 [-0.00825, -0.00462] |
| O | 2.40167 [2.13271, 2.66584] | -0.00472 [-0.00685, -0.00195] | 2.40652 [2.13973, 2.66699] | -0.00639 [-0.01035, -0.00307] |
| OD | 2.40271 [2.13276, 2.66806] | -0.00368 [-0.00515, -0.00240] | 2.40873 [2.14073, 2.67056] | -0.00418 [-0.00499, -0.00336] |
| S0 only | 2.40429 [2.13477, 2.66992] | -0.00210 [-0.00361, -0.00066] | 2.41031 [2.14137, 2.67212] | -0.00261 [-0.00382, -0.00166] |
| O only | 2.40149 [2.13224, 2.66652] | -0.00490 [-0.00669, -0.00335] | 2.40730 [2.13827, 2.66871] | -0.00561 [-0.00708, -0.00442] |

### Paired differences between three-seed averages

Subtract the second arm from the first within each document after averaging over seeds. Negative favors the first arm.

| Pair | Labels | Δ bare [95%] | Δ BOS [95%] |
| --- | ---: | ---: | ---: |
| O vs SO | 1–512 | +0.001029 [-0.000538, +0.002629] | -0.002267 [-0.004737, +0.000113] |
| O vs SO | 1–2048 | +0.001009 [-0.000946, +0.003055] | -0.001052 [-0.003212, +0.001202] |
| O vs SO | 1025–2048 | +0.000778 [-0.001463, +0.003057] | +0.000062 [-0.003726, +0.003030] |
| O vs OD | 1–512 | +0.000989 [-0.000083, +0.002110] | +0.000958 [-0.000041, +0.002070] |
| O vs OD | 1–2048 | -0.000031 [-0.001545, +0.001716] | -0.000886 [-0.002850, +0.001123] |
| O vs OD | 1025–2048 | -0.001042 [-0.003022, +0.001058] | -0.002215 [-0.005341, +0.000361] |
| SO vs OD | 1–512 | -0.000040 [-0.001378, +0.001268] | +0.003225 [+0.001016, +0.005582] |
| SO vs OD | 1–2048 | -0.001039 [-0.002353, +0.000137] | +0.000165 [-0.001433, +0.001621] |
| SO vs OD | 1025–2048 | -0.001820 [-0.002941, -0.000848] | -0.002277 [-0.003963, -0.000505] |
| SO vs S0 only | 1–512 | -0.004694 [-0.005766, -0.003658] | -0.005091 [-0.006239, -0.003978] |
| SO vs S0 only | 1–2048 | -0.004746 [-0.006009, -0.003610] | -0.004206 [-0.005010, -0.003220] |
| SO vs S0 only | 1025–2048 | -0.003398 [-0.004453, -0.002532] | -0.003848 [-0.005075, -0.002418] |
| SO vs O only | 1–512 | +0.001078 [-0.000254, +0.002466] | +0.003858 [+0.001564, +0.006298] |
| SO vs O only | 1–2048 | +0.000019 [-0.001586, +0.001570] | +0.001023 [+0.000009, +0.002066] |
| SO vs O only | 1025–2048 | -0.000599 [-0.001624, +0.000337] | -0.000840 [-0.001851, +0.000113] |

### Non-additivity of the two components

Each paired interaction is joint NLL − S0-only NLL − O-only NLL + Frozen NLL. Negative values mean the two components together incur lower NLL than their separate changes predict.

| Fit | Labels | Bare interaction [95%] | BOS interaction [95%] |
| --- | ---: | ---: | ---: |
| SO 421 | 1–512 | +0.000804 [-0.000262, +0.001927] | +0.001197 [+0.000340, +0.002087] |
| SO 421 | 1–2048 | +0.001061 [+0.000075, +0.001946] | +0.001000 [+0.000234, +0.001798] |
| SO 421 | 1025–2048 | +0.000664 [-0.000842, +0.002177] | +0.001825 [+0.000784, +0.003047] |
| SO low 421 | 1–512 | +0.001672 [+0.000841, +0.002476] | +0.001078 [+0.000203, +0.001930] |
| SO low 421 | 1–2048 | +0.001250 [+0.000519, +0.002000] | +0.001390 [+0.000838, +0.001896] |
| SO low 421 | 1025–2048 | +0.001498 [+0.000537, +0.002556] | +0.001766 [+0.000545, +0.003144] |
| SO low 422 | 1–512 | +0.001672 [+0.000841, +0.002476] | +0.001078 [+0.000203, +0.001930] |
| SO low 422 | 1–2048 | +0.001250 [+0.000519, +0.002000] | +0.001390 [+0.000838, +0.001896] |
| SO low 422 | 1025–2048 | +0.001498 [+0.000537, +0.002556] | +0.001766 [+0.000545, +0.003144] |
| SO low 423 | 1–512 | +0.001672 [+0.000841, +0.002476] | +0.001078 [+0.000203, +0.001930] |
| SO low 423 | 1–2048 | +0.001250 [+0.000519, +0.002000] | +0.001390 [+0.000838, +0.001896] |
| SO low 423 | 1025–2048 | +0.001498 [+0.000537, +0.002556] | +0.001766 [+0.000545, +0.003144] |
| SO | 1–512 | +0.001672 [+0.000841, +0.002476] | +0.001078 [+0.000203, +0.001930] |
| SO | 1–2048 | +0.001250 [+0.000519, +0.002000] | +0.001390 [+0.000838, +0.001896] |
| SO | 1025–2048 | +0.001498 [+0.000537, +0.002556] | +0.001766 [+0.000545, +0.003144] |

## MLX serving export

All three selected-rate SO fits were byte-identical at the parameter level. The tie rule selected **seed 421**. The [exporter](../looplab/b4_export.py) reads its single evaluated checkpoint, with SHA-256 `02c6c4fa33f496e500b45b5b23d758b8f0228ebef5100055973050ea150bf051`, and keeps S0 and O separate. Each file holds 11 finite FP32 matrices keyed by the GDP sites, in original (96, 32, 64) order, totaling 2,162,688 values. Both round trips matched every source tensor byte for byte, with **max_abs_diff = 0.0**. The NumPy load functions from the [serving checkout](https://github.com/macshonle/dory-loop-lab/tree/f38fbc669e5a3ec6a48026b25cc66a2d55460f72) accepted both files and verified the sidecar digests.

| Local file under `runs/exports/` | Bytes | SHA-256 |
| --- | ---: | ---: |
| `so_kl_s0.safetensors` | 8,651,568 | `97b107f82a6567104ea5ae03214057a55fd0aeae0a44cfe0dc30df52c1fb4252` |
| `so_kl_s0.json` | 602 | `e0e5f7ffb6225452f10c695c5554b4122be8d63929123a5af71108b72528b15e` |
| `so_kl_o.safetensors` | 8,651,568 | `e274e3b53ef577edfadefb74b14aac9124907114da78e015252f61fa2405fa80` |
| `so_kl_o.json` | 608 | `b4d1d5be605d8395d8856b290bfd4ac6fb12afd2f72bfd6be8951c4246fc83e3` |
| `so_kl_cuda_parity.json` | 9,821 | `747be426e9bf5a6350e182d2a374423e3605995abc1a3852cec1b63541049141` |

Copy all five files together. On the Mac, use both default paths in `looplab.serve_dory` to activate the pair.

```sh
python -m looplab.serve_dory --s0-path runs/exports/so_kl_s0.safetensors --s-offset-path runs/exports/so_kl_o.safetensors
```

The [B2b parity](AIM2-STAGE-B2B-HORIZON.md#cuda-reference) schema keeps `adapter_sha256` for O and adds `s0_sha256`. The two prompts are bare and BOS/ChatML, each run at K4 and K2 with fresh caches. Each `runs` entry contains `frozen`, `o`, `s0` and `so`. Use **`so`** to check the pair. Each trace gives the native top ten logits promoted to FP32, a separate FP32 head projection and the first 16 greedy IDs. All four Frozen traces matched B2b exactly. The joint exports reproduced the saved checkpoint on every trace including both top-ten lists. This checks CUDA reload and the MLX file contract. No Apple Silicon inference was run here.

## Runtime and verification

One GeForce RTX 4090 Laptop GPU (16,376 MiB, Windows WDDM driver 621.47) ran the fits and evaluations serially. The existing uv environment used Python 3.11.8, PyTorch 2.14.1+cu130, CUDA 13.0, tokenizers 0.21.4 and NumPy 2.4.6. Training throughput excludes loading and validation. The job-level wall times below include setup and persistence, with total measured CUDA job time of **4.92 h**. Peak allocation and reservation come from PyTorch. Device memory was sampled with `nvidia-smi` about every half second. Reused seed-421 O and OD costs are excluded.

| New fit | Training s | Steps/s | Targets/s | Clipped /703 | Parameter fingerprint (first 16 hex) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SO 421 | 1,495.7 | 0.470 | 42.79 | 670 | `7dd0f0078945287c` |
| SO low 421 | 1,498.5 | 0.469 | 42.71 | 687 | `c5d694a8e1959933` |
| O 422 | 1,506.3 | 0.467 | 42.49 | 686 | `356579a11810f1d3` |
| OD 422 | 1,563.2 | 0.450 | 40.94 | 670 | `a9f7ff8cb63d08ea` |
| SO low 422 | 1,583.6 | 0.444 | 40.41 | 687 | `c5d694a8e1959933` |
| O 423 | 1,541.8 | 0.456 | 41.51 | 686 | `356579a11810f1d3` |
| OD 423 | 1,626.8 | 0.432 | 39.34 | 678 | `2a60549571ee7a68` |
| SO low 423 | 1,567.0 | 0.449 | 40.84 | 687 | `c5d694a8e1959933` |

| Job | Count | Wall s | Allocated MiB | Reserved MiB | Device MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| O fits | 2 | 3,152.5 | 10,097.6 | 13,262.0 | 13,538 |
| SO fits, both rates | 4 | 6,353.8 | 10,122.4 | 13,306.0 | 13,582 |
| OD fits | 2 | 3,304.3 | 10,232.9 | 13,434.0 | 13,710 |
| Generation and 512 | 16 | 3,906.2 | 10,396.5 | 11,128.0 | 11,472 |
| Full prefills and half validation | 16 | 926.7 | 10,651.2 | 12,752.0 | 13,018 |
| Export and parity | 1 | 58.4 | 9,458.4 | 9,556.0 | 9,832 |

**All 32 completed CPU grading passes agreed in pairs** across the 16 newly evaluated endpoints. Grading took 4,539.5 s in total and overlapped subsequent GPU work. No infrastructure retry was needed. A separate numerical check recomputed 50 exact paired tests from matched flags, 348 document intervals with integer-index resampling, 140 seed summaries and 80 ablation overlap cells. It also verified each training trace, checkpoint fingerprint, prompt budget and all 16 parity records.

The full pytest suite finished with **517 passed and six Mac-only tests skipped**. All 20 new B4 tests passed. Synthetic fixtures contributed no reported scores.

### Reproduction

Use the local B4 corpora, pinned model and tokenizer, verified B1 cache and A/B1/B2b/B3 archives. Start in a fresh B4 output location under `runs/aim2/b4` with the repository environment active and pinned Node on PATH. The [driver](../looplab/b4_stage.py) dispatches fit, generation, two grades, long scoring, selection, analysis and export. We used the same commands with a local timing wrapper that started the primary pilot separately and reused its completion. The final two module commands can rebuild the aggregates and verify the exports against completed local journals.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='37'
$env:CUDA_VISIBLE_DEVICES='0'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
uv run --active --offline python -B -m looplab.b4_stage
uv run --active --offline python -B -m looplab.b4_stats
uv run --active --offline python -B -m looplab.b4_export
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
uv run --active --offline python -B -c "import sys;sys.path.append(sys.base_prefix+'/Lib/site-packages');import pytest;sys.exit(pytest.main(['-q','--capture=sys','-rs','tests']))"
```

Weights, datasets, exports, program journals and per-document arrays remain local. The branch adds only Python modules, tests and this aggregate report. CUDA kernels are unchanged.
