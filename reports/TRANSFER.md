# Can frozen attention make fresh experts learn faster?

[Hypothesis and planned controls](ADAPTATION.md) · [Source models](ATTENTION.md) · [Synthetic task generator](../looplab/adaptation_tasks.py)

**Neither saved attention adapter showed a clear learning-speed advantage.** All twelve fits chose A on every four-choice query at 0, 1, 4 and 16 training examples. At 64 examples C answered four more questions correctly than the control with the planned scoring rule. Changing how tied scores are resolved put C one question behind.

A [linear classifier](#diagnostic-with-a-linear-classifier) trained on the frozen final state reached 74/96 correct after 64 examples per task with all three attention sources. It already got 50–51/96 after four examples, when the experts were at 24/96.

The Mac pilot compared Dory with unchanged attention, C's attention factors alone and D's attention factors alone. C originally trained attention with routed FFNs. D trained it with static FFNs. In **every** transfer condition the new learner is a fresh routed FFN bank. Prior FFNs, routers and optimizer state are discarded.

The source adapters were trained for ordinary text prediction. This experiment tests transfer to a new learning problem. Explicitly training an adapter to improve future learning is a [separate follow-up](ADAPTATION.md#a-direct-test-of-learning-to-learn).

## How quickly did they learn?

Each cell counts correct answers on 24 held-out records. The last row sums the same 96 queries across four tasks. The earlier 0, 1 and 4 checkpoints all matched the 16-example column. Each model trained on a single example per update.

| Task | 16, none | 16, C | 16, D | 64, none | 64, C | 64, D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Field | 6 | 6 | 6 | 9 | 8 | 7 |
| Threshold | 6 | 6 | 6 | 18 | 18 | 18 |
| Order | 6 | 6 | 6 | 5 | 8 | 6 |
| Filter | 6 | 6 | 6 | 22 | 24 | 24 |
| **Total** | **24** | **24** | **24** | **54** | **58** | **55** |

For all three, 64 was the first measured checkpoint above 50% aggregate accuracy. We did not score held-out questions between 16 and 64. The clearest learning occurred on numeric ranges and filtering, where all three used all four labels by 64. Both attention sources solved two more filter records than the control. On field mapping and ranking all three still used just two labels.

For each source count corrections and losses against the unchanged-attention control. The gap is the difference in accuracy. Extra learning subtracts the corresponding gap at zero examples. Both are in percentage points. The bootstrap resamples whole tasks.

| Examples | Attention | Fixed | Lost | Gap, pp | Extra, pp | 95% range, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | C | 0 | 0 | +0.00 | +0.00 | [0.00, 0.00] |
| 16 | D | 0 | 0 | +0.00 | +0.00 | [0.00, 0.00] |
| 64 | C | 6 | 2 | +4.17 | +4.17 | [-2.08, 10.42] |
| 64 | D | 5 | 4 | +1.04 | +1.04 | [-5.21, 6.25] |

The zero-width intervals at 16 reflect identical constant predictions in four tasks. They tell us nothing about other tasks or seeds. At 64 both intervals include zero.

## Why the ranking depends on ties

At 64 examples, the answer tokens together had at least 97.9% probability in every one of the 288 evaluations. We computed their mass as exp(four-choice loss − full loss) for each record. A token outside A–D therefore could not win. The two ways of scoring use the same logits but order the candidates differently.

| Frozen attention | A, B, C, D | Vocabulary order A, C, B, D | Records changing correctness | Mean of both scores |
|---|---:|---:|---:|---:|
| None | 54 | 52 | 8 | 53.0 |
| C | 58 | 51 | 11 | 54.5 |
| D | 55 | 52 | 7 | 53.5 |

Scores are out of 96. We checked every nonempty subset of the four answers as tied maxima on Metal, at the actual batch size of eight and vocabulary size of 131,072. The first maximum wins in either order. The two orders reverse only B and C. In every case where correctness changed, alphabetical order selected B and the correct label was B or C. For example, on the ranking task C scored 8/24 in alphabetical order and 4/24 in vocabulary order, while the control scored 5/24 both ways. The mean above averages two tie policies. It cannot correct for ties that both orders resolve the same way.

## Loss and timing

Full loss is mean negative log probability of the correct token in nats. A–D loss conditions on the four allowed tokens. Lower is better. “Any token” counts exact hits when the entire vocabulary competes. Seconds average the synchronized training steps per task and exclude scoring and setup.

| Examples | Attention | A–D % | Any token % | Full loss | A–D loss | Training s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | none | 25.00 | 16.67 | 3.697 | 2.679 | 0.0 |
| 0 | C | 25.00 | 13.54 | 3.650 | 2.616 | 0.0 |
| 0 | D | 25.00 | 14.58 | 3.659 | 2.630 | 0.0 |
| 1 | none | 25.00 | 15.62 | 3.694 | 2.679 | 1.1 |
| 1 | C | 25.00 | 15.62 | 3.658 | 2.626 | 1.1 |
| 1 | D | 25.00 | 15.62 | 3.657 | 2.623 | 1.1 |
| 4 | none | 25.00 | 18.75 | 3.650 | 2.651 | 4.4 |
| 4 | C | 25.00 | 16.67 | 3.612 | 2.601 | 4.5 |
| 4 | D | 25.00 | 15.62 | 3.611 | 2.598 | 4.3 |
| 16 | none | 25.00 | 25.00 | 1.915 | 1.605 | 17.3 |
| 16 | C | 25.00 | 25.00 | 1.907 | 1.596 | 17.7 |
| 16 | D | 25.00 | 25.00 | 1.915 | 1.605 | 17.3 |
| 64 | none | 56.25 | 54.17 | 1.127 | 1.120 | 68.8 |
| 64 | C | 60.42 | 53.12 | 1.087 | 1.079 | 69.4 |
| 64 | D | 57.29 | 54.17 | 1.069 | 1.061 | 68.8 |

At 16 examples the four-way loss was still worse than a uniform guess (1.386 nats) in all conditions. C already began 0.046 nats ahead on full loss and D began 0.037 ahead. After accounting for those starting advantages, by 64 examples C had reduced full loss by 0.006 nats **less** than the control and D by 0.021 nats **more**. The respective descriptive 95% intervals for additional loss reduction were [−0.043, 0.031] and [−0.041, 0.095].

In an exploratory timing comparison, the latest available checkpoint at 25 training seconds was 16 examples for all 12 fits. At 90 seconds it was 64 for every fit. Reaching 16 examples took 15.8–20.2 seconds and reaching 64 took 63.0–76.0 seconds. The 768 training updates took 828 seconds in total. Peak memory reported by MLX was 9.55 GiB. We retained zero-valued attention updates in the control to match the extra computations.

### Between checkpoints

This exploratory check averages the full loss on each new training label **before** updating on it. The blocks contain eight examples per task. These are successive predictions on the training stream, separate from the held-out scores.

| Attention | 1–8 | 9–16 | 17–24 | 25–32 | 33–40 | 41–48 | 49–56 | 57–64 | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 3.612 | 2.647 | 1.727 | 1.462 | 1.436 | 1.412 | 1.356 | 1.245 | 1.862 |
| C | 3.579 | 2.632 | 1.722 | 1.463 | 1.437 | 1.393 | 1.344 | 1.208 | 1.847 |
| D | 3.602 | 2.640 | 1.727 | 1.462 | 1.429 | 1.397 | 1.347 | 1.214 | 1.852 |

On numeric ranges alone, each condition first beat the uniform four-choice loss in block 33–40. Across the four tasks all three first beat it in block 49–56. The common pattern suggests that more frequent evaluations between 16 and 64 would be useful.

## Tasks and measures

[Four record tasks](../looplab/adaptation_tasks.py) use a common prompt ending in “Code”. The model chooses one of A, B, C or D. Each support record teaches exactly one label. The prompt lists the possible responses and includes no rule description or demonstrations. Separate tasks always start from scratch.

| Task | Hidden rule | Generalization check |
|---|---|---|
| Field | Map four colors to arbitrary codes | New combinations of animal, color and site |
| Threshold | Bin integer weights into four ordered ranges | Previously unseen weights |
| Order | Select the letter attached to the second-largest value | New sets of four distinct values |
| Filter | Map two binary flags to a code | New ticket identifiers |

Each task contributes 64 different support records in a fixed order and 24 separate evaluation records. Every consecutive training block of four starting at examples 1, 5, 9 and so on contains all four labels once. Each held-out set has six of each. The early prefixes can leave the rule ambiguous. A constant answer scores 25%. These tasks test new records from four specific rules. They do not measure generalization to new rule families after meta-training.

The [planned primary comparison](ADAPTATION.md#what-would-persuade-us) asks whether C improves four-choice accuracy from zero to 16 examples more than no attention update does. Weight the four tasks equally. Require higher absolute accuracy as well. D is secondary. Also check 1, 4 and 64 examples, unrestricted top-token accuracy, loss over the full vocabulary and loss conditional on the four allowed answers. One label per example means the example count is also the number of supervised tokens and optimizer steps.

## Diagnostic with a linear classifier

After seeing the first task's predictions, we added a diagnostic for whether the frozen model already represents information useful to these tasks. This is an exploratory comparison. The primary test above stays fixed. Each model's initial predictions and full losses were reproduced before scoring the classifier. Here are the correct counts out of 96 by number of labels per task.

| Attention | 1 | 4 | 16 | 64 |
| --- | ---: | ---: | ---: | ---: |
| none | 24 | 51 | 53 | 74 |
| C | 24 | 50 | 55 | 74 |
| D | 24 | 51 | 55 | 74 |

Correct counts out of 24 show where the readout worked.

| Task | 16, none | 16, C | 16, D | 64, none | 64, C | 64, D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Field | 4 | 4 | 4 | 19 | 19 | 19 |
| Threshold | 17 | 17 | 17 | 21 | 22 | 22 |
| Order | 9 | 10 | 10 | 10 | 9 | 9 |
| Filter | 23 | 24 | 24 | 24 | 24 | 24 |

The classifier already got 19–20 of the numeric ranges right with just four examples. For field mapping, it got only 4/24 at 16 examples and then 19/24 at 64. Ranking remained difficult. The identical final totals across sources mask small differences on individual tasks.

Take the 3,072 features at the last real prompt token after the final norm, before the vocabulary projection. Hold all of Dory and both kinds of adapters fixed at their zero-step values. Use the identical nested sets of 1, 4, 16 and 64 labels. The [ridge classifier](../looplab/adaptation_probe.py) predicts four one-hot target components, with an unpenalized intercept. Center using the training prefix alone. In the sum-of-squares objective the ridge penalty is the mean squared norm of those centered features. With just one label predict that class. No settings are chosen on query accuracy. The [CPU test](../tests/test_adaptation_probe.py) checks the implementation against an independent solution in feature space.

The classifier could use information in the frozen state. It also had a dedicated four-way head and access to the full training prefix at once. The comparison does not isolate the effect of routing, the output head, loss function or optimizer.

## What to test next

First repeat the comparison with several new rules, label permutations and seeds. Add checkpoints at 24, 32, 40, 48 and 56. Preserve all four logits, split credit across tied maxima and check a higher-precision vocabulary projection separately. Keep the original full-vocabulary objective as the reference. Compare restricting the loss to the four answers and training a dedicated linear head alone or together with the experts. Match the same conditions with static FFN learners to test what routing contributes.

The [explicit meta-training study](META.md) tests one attention and FFN pair on new rules. A purpose-trained initializer would need to improve a fresh learner's performance on disjoint queries after updates on each task. These source adapters saw only 32 text windows, without that learning objective. The pilot leaves that hypothesis open.

## Implementation

* The Mac uses MLX with the pinned BF16 model, K=4. Each of ten recurrent FFNs has an independent bank of 16 rank-4 experts for each pass. Two experts are selected per token. Train 80,609,280 FP32 factors and router entries. Keep the entire backbone frozen.
* The 96 FP32 factors of each source cover Q, K, V and O at P20, P27 and P34 on each visit. Verify each tensor against the original fit. The baseline uses a zero change of identical shape. The gradient function receives only fresh FFN and router parameters. Verify the frozen tensors by checksum at every measurement.
* Use expert and router seeds 31001, 41001, 51001 and 61001 for field, threshold, order and filter respectively. Match the complete initial parameter checksum across all three sources within each task. Rotate source order between tasks. Start with zero optimizer state each time.
* Check zero-update logits against the same attention source with zero FFN changes. Compare the unmodified baseline with native Dory at identical output shape. Computing only the last logit row versus projecting the entire prompt differed by up to 0.03125 logits on the first parity example. Training and evaluation always use the last real prompt position. Compare whole sequences for native parity.
* Prepend BOS and train on the single answer token following the prompt, with full-vocabulary cross-entropy plus 0.01 times the router balance term. No prompt prediction losses. AdamW uses 0.0001 learning rate, decay 0.1, betas 0.9 and 0.95, epsilon 1e−8 and global gradient clipping at 1. Training is unpadded. Score the last real position of each query, in right-padded batches of eight.
* Every concatenated prompt and answer tokenizes as the original prompt followed by one token. The four answer IDs are 1349, 1398, 1359 and 1407. All 352 records are distinct. The [CPU tests](../tests/test_adaptation_tasks.py) check every label against an independent reading of the displayed fields.
* An independent CPU audit re-encoded every prompt, checked all 768 updates for finite values and positive gradient norms, reconstructed the frozen attention checksums from the source files and reproduced the task scores, macro averages, paired differences and intervals. Each task's three initial learner checksums matched and all 12 trained checksums differed.
* Resample whole tasks together across conditions and budgets. Enumerate all 256 ordered bootstrap samples of four tasks. Intervals are descriptive because there is only one rule and one initialization per family. Holding the 24 queries fixed across checkpoints makes this a development sample. Keep the same scoring protocol on new tasks before making broader claims.
