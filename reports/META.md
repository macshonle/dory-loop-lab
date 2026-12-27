# Can learning to adapt save labeled examples?

[First transfer pilot](TRANSFER.md) · [Hypotheses](ADAPTATION.md) · [Episode generator](../looplab/meta_tasks.py) · [Task tests](../tests/test_meta_tasks.py)

Can training a reusable attention adapter specifically for adaptation make fresh routed experts and a linear classifier more accurate with eight new labels than the same classifier alone? The previous pilot used attention changes learned on text. Here the outer optimizer sees how well each temporary learner performs on queries after it adapts.

## Result across four initializations

**Meta-training helped the classifier on this panel. Adding fresh experts at evaluation brought no clear further benefit.** With eight labels, the classifier on jointly trained attention scored 68.88% alone and 68.29% with experts. The classifier on unchanged attention scored 59.64% with eight labels and 64.06% with sixteen. Some tasks benefited substantially more than others.

The [first fit](#first-outer-fit) was the planned test. We then repeated joint, ridge-only and detached meta-training three times, changing both the attention initialization and the fresh expert seeds used during training. The training stream, order, evaluation records, evaluation expert seeds and settings stayed fixed. These are exploratory repeats on the same 384 queries. We averaged accuracies, keeping all runs and seeds within each family for the descriptive bootstrap. The effective family count remains four.

| Features and learner | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Final BF16 state | 48.44 | 53.91 | 59.11 | 73.44 | 77.86 |
| Unchanged P34 | 51.82 | 59.64 | 64.06 | 75.26 | 80.47 |
| Unchanged P34 with experts | 51.82 | 58.59 | 64.84 | 76.82 | 80.99 |
| Ridge meta-training | 65.76 | 67.77 | 71.74 | 76.17 | 79.82 |
| Ridge meta-training with experts | 65.76 | 67.84 | 71.48 | 75.85 | 80.34 |
| Joint meta-training | 67.64 | 68.88 | 73.31 | 75.72 | 78.78 |
| Joint meta-training with experts | 67.12 | 68.29 | 73.18 | 75.78 | 78.97 |
| Detached updates | 67.71 | 68.68 | 72.59 | 77.15 | 81.38 |
| Detached updates with experts | 66.99 | 68.16 | 73.18 | 77.41 | 81.05 |

Each column is accuracy in percent at that many support examples per task. Apart from the final BF16 reference, all classifiers read the last prompt token after P35 on pass four. “Unchanged P34” means that the preceding attention block has no learned update. Every learner fits ridge. “With experts” adds two expert updates per support set.

### Which part helped?

* **Use experts on the new task?** On the same jointly trained features the incremental eight-label effect of experts was −0.59 points [−1.17, 0.00]. Adding experts helped once in four outer initializations. The effect relative to adding experts to unchanged attention was +0.46 points [−1.76, 3.13].
* **Use experts while meta-training?** At eight labels the classifier alone on jointly trained features averaged 1.11 points above the classifier on ridge-only meta-training. The difference ranged from −3.65 to +5.99 across initializations. Exact differentiation through the expert steps with experts retained beat the detached version by 0.13 points [−0.59, 0.98].
* **Use fewer labels?** The combination at eight beat the unchanged classifier at sixteen by 4.23 points [−7.62, 17.19]. It trailed the classifier on jointly trained attention at sixteen by 5.01 points. At none of the four half-budget comparisons did it exceed that matched classifier on average.
* **Does the effect generalize?** At eight labels, using jointly trained attention for the classifier alone improved field mapping from 65.63% to 100%, ranges from 36.46% to 45.31% and filtering from 96.88% to 100%. Ranking fell from 39.58% to 30.21%. The average advantage was 9.24 points [−4.82, 26.56]. A replication with additional families, especially ones away from ceiling, is needed to estimate transfer more broadly.

These are the eight-label scores underlying the averages. The last column is the gain in percentage points from adapting fresh experts on the same jointly trained attention.

| Outer initialization | Unchanged | Ridge meta | Joint | Joint with experts | Detached with experts | Added experts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 59.64 | 63.80 | 69.79 | 69.53 | 66.93 | -0.26 |
| Repeat 1 | 59.64 | 69.27 | 69.01 | 68.75 | 69.79 | -0.26 |
| Repeat 2 | 59.64 | 69.01 | 71.35 | 71.61 | 70.05 | 0.26 |
| Repeat 3 | 59.64 | 69.01 | 65.36 | 63.28 | 65.89 | -2.08 |

Each reusable adapter was meta-trained on 768 labeled records disjoint from evaluation. Any label savings on a new task depend on being able to amortize that cost. For now, keep a classifier-only inference path in comparisons, even when experts participated in training.

## First outer fit

**The experts did not buy a reduction in labeled examples on this panel.** At eight labels per task the combination solved 267/384 queries (69.53%). Keeping the same meta-trained attention and dropping the fresh experts solved 268 (69.79%). The experts corrected three answers and lost four. Their paired gain was −0.26 percentage points with a descriptive family bootstrap range of [−0.78, 0.00]. Their log loss was 0.052 nats higher.

In the first fit the combination beat ridge on unchanged P35 features by 9.90 points [−4.69, 26.56]. This compares two changes together. The added value of experts relative to their effect on unchanged attention was +0.78 points [−0.78, 3.12]. A better representation alone could explain the gain. Exact joint training with experts exceeded detached training with experts by 2.60 points [0.00, 7.81]. The [repeats](#which-part-helped) substantially reduced that difference.

### Matched budgets

All rows use the same ridge fitting rule. “With experts” means updating a fresh routed bank on the support examples and refitting ridge. Otherwise only the classifier adapts. Entries are percent correct for 384 queries, plus eight-label loss in nats. C and D use only one visit here.

| Starting features | 4 | 8 | 16 | 32 | 64 | 8-label loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Final BF16 state | 48.44 | 53.91 | 59.11 | 73.44 | 77.86 | 1.144 |
| Native BF16 P35 | 51.82 | 59.64 | 64.32 | 75.52 | 80.47 | 1.065 |
| Unchanged P34 | 51.82 | 59.64 | 64.06 | 75.26 | 80.47 | 1.064 |
| Unchanged P34 with experts | 51.82 | 58.59 | 64.84 | 76.82 | 80.99 | 1.045 |
| C, one visit | 51.82 | 59.64 | 64.06 | 75.26 | 80.47 | 1.064 |
| C, one visit with experts | 51.82 | 59.11 | 65.10 | 77.08 | 81.25 | 1.044 |
| D, one visit | 51.82 | 59.64 | 64.06 | 75.26 | 80.47 | 1.064 |
| D, one visit with experts | 51.82 | 59.11 | 65.10 | 77.08 | 81.25 | 1.045 |
| Ordinary training | 43.49 | 52.60 | 66.41 | 77.60 | 79.43 | 1.132 |
| Ordinary training with experts | 43.75 | 51.04 | 69.27 | 78.13 | 79.43 | 1.142 |
| Ridge meta-training | 65.63 | 63.80 | 69.27 | 73.96 | 79.17 | 0.874 |
| Ridge meta-training with experts | 63.54 | 63.80 | 69.01 | 73.44 | 79.43 | 0.876 |
| Joint meta-training | 68.49 | 69.79 | 75.52 | 77.08 | 80.47 | 0.782 |
| Joint meta-training with experts | 67.71 | 69.53 | 75.26 | 77.08 | 80.73 | 0.834 |
| Detached updates | 66.41 | 67.71 | 71.09 | 77.34 | 81.77 | 0.830 |
| Detached updates with experts | 67.19 | 66.93 | 71.35 | 77.60 | 81.25 | 0.845 |

### Half as many examples

Only the combination in the first score column uses the smaller budget. Each other column gives the indicated ridge classifier twice as many labels. The combination with eight labels beat unchanged P35 with 16 by 5.47 points [−3.91, 17.19]. It trailed the classifier on the **same jointly trained features** with 16 by 5.99 points [−17.97, 0.00].

| Labels | Joint with experts | Joint | Ridge meta | Unchanged P35 | Final BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 vs 8 | 67.71 | 69.79 | 63.80 | 59.64 | 53.91 |
| 8 vs 16 | 69.53 | 75.52 | 69.27 | 64.06 | 59.11 |
| 16 vs 32 | 75.26 | 77.08 | 73.96 | 75.26 | 73.44 |
| 32 vs 64 | 77.08 | 80.47 | 79.17 | 80.47 | 77.86 |

### Where the eight-label difference came from

Each family contributes 96 queries across four new task instances. Joint attention helped field mapping and ranges compared with unchanged attention. Ranking went the other way. Field and filter were already at ceiling with joint attention and the classifier alone.

| Family | Unchanged P35 | Ridge meta | Joint | Joint with experts |
| --- | ---: | ---: | ---: | ---: |
| Field | 65.63 | 100.00 | 100.00 | 100.00 |
| Threshold | 36.46 | 31.25 | 48.96 | 48.96 |
| Order | 39.58 | 23.96 | 30.21 | 29.17 |
| Filter | 96.88 | 100.00 | 100.00 | 100.00 |

## Comparisons chosen before evaluation

* **Primary.** Freeze the jointly meta-trained attention. At eight labels compare fresh experts plus centered linear ridge with centered ridge alone at the same readout. This is the budget used in meta-training.
* **Added value of meta-training.** Subtract the corresponding expert advantage with unchanged attention. Compare against a separately meta-trained ridge-only attention adapter and a frozen final-layer classifier. Compare exact differentiation with detaching the expert updates.
* **Fewer labels.** Compare the combination at 4, 8, 16 and 32 labels with the classifier at twice that budget on the same questions. Report the full matched 4, 8, 16, 32 and 64 curves. A single favorable comparison is exploratory.
* Average task families equally, keep each family's four evaluation seeds together, and use paired whole-family resampling. Give fractional credit for tied maxima. With four families and one originally planned outer run per objective, uncertainty estimates describe this panel only.

## Episodes

The 48 outer training episodes rotate among identifying a repeated symbol, computing a remainder modulo four, finding the largest value's location and counting active flags. Each has eight labeled support records and eight separate labeled queries. Only the outer optimizer may use the query labels. Reset the expert parameters and linear readout on each episode.

Evaluation uses four other rules, each with four seeds that change records, codebooks and initial experts together. Map a color to a class, group weights by ranges, find the second-smallest value's location, or classify two binary flags. Per episode, reserve 24 records for evaluation and use balanced nested prefixes of the other 64. All 2,176 prompts are unique and disjoint from the 352 in the previous pilot. These are related synthetic classification problems in one format. They do not cover open-ended generation. Reuse of the earlier evaluation templates makes this a development study.

## Explicit meta-training on the Mac

Run Dory BF16 with four passes. Cache all tokens after physical layer 33 on pass four, visit 105. Recompute layers 34 and 35 in FP32 using the BF16 weights. A rank-8 update to the Q, K, V and O projections at that one attention visit has 163,840 learned entries. Layer 35 uses 16 fresh rank-4 FFN experts with top-two routing and 2,015,232 parameters including the router. Use the final real prompt token after this FFN at visit 107. All earlier states stay fixed. This small model change permits explicit gradients through both expert steps. The classifier-only arm uses the same features and attention with zero expert change. Also check native BF16 features at this visit and at the final post-norm output.

Fit [centered linear ridge](../looplab/adaptation_probe.py) on each support prefix, with an unpenalized intercept and penalty equal to the mean squared distance from the support centroid. Solve in example space and multiply class scores by four for cross-entropy. Each of two full-support expert updates differentiates the support loss through the fitted classifier. Normalize the entire gradient to an RMS step of 0.0006, with a small denominator floor. Refit the head after the second step. At evaluation reset the same fresh expert bank for each source and budget. No evaluation label enters fitting.

For each training episode the outer objective uses query cross-entropy after support adaptation. Differentiate through the linear solves and expert updates with top-two indices held piecewise constant. Use AdamW for the attention parameters at 0.0007 with betas 0.9 and 0.95, decay 0.1, epsilon 1e−8 and gradient clipping at 1. Keep the last of 48 updates. Compare four attention fits starting from the same zero change.

| Training objective | Reusable component |
|---|---|
| Joint | Optimize performance after expert adaptation and a ridge fit |
| Detached | Same learner, stop the gradient through both expert updates |
| Ridge | Optimize performance after a ridge fit alone |
| Ordinary | Train attention and a shared affine classifier directly on all 16 labels in each episode, then discard the classifier |

For a preflight check we took a directional derivative on one training episode along the difference between the exact and detached gradients. At a perturbation of 0.0005 the centered finite difference was 0.13399, autodiff gave 0.13360 and the detached derivative was 0.02621. The hard router limits this check to the local selection. The minimum cosine of unmodified FP32 replay with native P35 over the evaluation panel was 0.99998. A float64 solve for the classifier agreed with the differentiable FP32 solve to within 0.0000023 in class scores. An independent CPU check reproduced both native controls.

The ordinary baseline has the same labeled records. A single head faces changing codebooks. Training costs differ. Include zero change and the matching P34 pass-four factors extracted from C and D as additional controls. Earlier C and D visits remain unchanged in this local experiment.

## Full network learning curves and objectives

A separate study keeps the [original bank](TRANSFER.md#implementation) at all 40 recurrent FFN visits. It evaluates after 0, 1, 4, 8, 16, 24, 32, 40, 48, 56 and 64 labels. For each of two evaluation seeds and four families, compare full-vocabulary loss, loss restricted to four letter tokens, a freshly initialized affine classifier alone, and the same classifier trained jointly with the experts. Run these comparisons with unchanged attention. Compare full-vocabulary training with C and D's complete frozen attention updates as well. In the head and joint conditions include centered ridge on the corresponding final frozen features as a stronger classifier-only reference. Preserve all four letter logits, split ties and reproject the same hidden state through the four vocabulary rows in FP32 as a check.

This track uses one AdamW step per new label and reads the final normalized state. The affine classifier has 12,292 parameters and its gradient is clipped independently from the expert bank. These learning curves answer a different question from fitting a fresh ridge head to the entire support prefix at visit 107.
