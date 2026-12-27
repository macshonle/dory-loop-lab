# Can learning to adapt save labeled examples?

[Second technical review](REVIEW-02.md) · [First transfer pilot](TRANSFER.md) · [Hypotheses](ADAPTATION.md) · [Episode generator](../looplab/meta_tasks.py) · [Task tests](../tests/test_meta_tasks.py)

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

### Post hoc sensitivity to task choice

We repeated the paired averages with each family omitted in turn. The fits and evaluation records stayed fixed. Each retained family has equal weight. All entries are differences in percentage points. These checks reuse the original queries and cannot confirm transfer to a new family.

| Family omitted | Change attention at 8 | Add experts at 8 | Combination at 8 vs unchanged at 16 |
| --- | ---: | ---: | ---: |
| None | +9.24 | −0.59 | +4.23 |
| Color mapping | +0.87 | −0.78 | −2.00 |
| Weight ranges | +9.38 | −0.35 | +9.72 |
| Ranking | +15.45 | −0.43 | +3.56 |
| Two flags | +11.28 | −0.78 | +5.64 |

The first column of effects keeps ridge and changes only the attention adapter, from unchanged to jointly meta-trained. The second holds that adapter fixed and adds fresh experts. The last gives the unchanged classifier twice as many examples. Removing color mapping reverses the last comparison. Removing ranking increases the apparent benefit of meta-training. Task selection matters in both directions.

### Can a classifier use the fields directly?

The [literal-field control](../looplab/field_overlap.py) fits the [same centered ridge rule](../looplab/adaptation_probe.py) to one binary feature per distinct field in the labeled examples, such as `Color=gray`. The parser uses only the record line. It ignores order, repeated occurrences and unseen strings. A new label budget rebuilds the vocabulary from its own support prefix. Ties within 1e−12 of the maximum split credit equally. This control uses no language model. Run it with NumPy from the repository root.

```sh
python -m looplab.field_overlap
python -m unittest discover -s tests -p 'test_field_overlap.py'
```

| Accuracy (%) | 4 labels | 8 labels | 16 labels | 32 labels | 64 labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Color mapping | 78.99 | 94.79 | 100.00 | 100.00 | 100.00 |
| Weight ranges | 25.00 | 25.00 | 25.00 | 25.00 | 25.00 |
| Ranking | 26.04 | 23.18 | 29.17 | 27.08 | 33.33 |
| Two flags | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Macro | 57.51 | 60.74 | 63.54 | 63.02 | 64.58 |

At eight labels this baseline comes close to the ceiling on two families. On weight ranges the distinct numeric fields yield identical all-zero query features and exactly 25% on balanced queries. The baseline has access to field boundaries by construction. Its scores show what information the task supplies, without identifying which features Dory uses. We chose this control after examining the family results.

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

**All 48 Mac fits completed.** These are six configurations on four families with two task instances apiece, using seeds 0 and 1 from the meta-training evaluation. The same 192 queries recur across fits and budgets. A seed changes records, label mappings and initialization together. These are exploratory comparisons with shared examples. They provide no independent replication of the smaller experiment.

### What the learner sees

Each example supplies one target letter. Every model sees the same sequence of 64 labeled examples within a task, one at a time, with a query check at each listed prefix. Evaluation records supply no updates. At each checkpoint we average the 24 query scores within an instance, then the two instances per family, then the four families equally. A correct letter tied for first among `k` answers earns `1/k`. We resample whole families together for descriptive paired ranges, using the 7th and 250th ordered differences out of all 256 draws with replacement. With four families these ranges are sensitive to task choice.

All readouts use the final normalized state of the last prompt token at four passes. The [banks](TRANSFER.md#implementation) contain 80,609,280 trainable parameters at 40 visits. Each uses top-two routing among 16 rank-4 experts. The online head is an affine map from 3,072 features to four logits, with 12,292 parameters. We start with matched weights and take one AdamW step per labeled example at learning rate 0.0001, betas (0.9, 0.95), decay 0.1 and epsilon 1e−8. We clip the bank and head gradients separately at norm 1. Expert fits add 0.01 times the load-balancing loss.

* **Online** trains the head alone. **Online + experts** trains the head and banks together. **Ridge** fits the entire available prefix to unchanged final BF16 features, using the [CPU rule](../looplab/adaptation_probe.py). Ridge needs at least one example. It can revisit all examples and uses a different objective.
* **Full** and **A–D** train experts with the frozen output projection. Cross-entropy normalizes over the vocabulary or the four answer letters, respectively. Both are evaluated on the four letters. **Full + C** and **Full + D** reuse only the twelve frozen attention changes from the [text pilot](ATTENTION.md). Their experts start fresh. The remaining configurations keep attention unchanged.

### Accuracy by number of labeled examples

| Accuracy (%) | 0 | 1 | 4 | 8 | 16 | 24 | 32 | 40 | 48 | 56 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge | — | 25.00 | 48.96 | 55.73 | 60.42 | 70.83 | 77.60 | 80.73 | 81.25 | 81.25 | 80.21 |
| Online | 25.00 | 25.00 | 25.00 | 28.13 | 27.60 | 30.21 | 32.29 | 41.67 | 42.19 | 41.15 | 48.96 |
| Online + experts | 25.00 | 25.00 | 25.00 | 28.13 | 30.73 | 33.33 | 43.23 | 56.25 | 59.90 | 61.46 | 64.06 |
| Full | 25.00 | 25.00 | 25.00 | 25.00 | 26.82 | 31.16 | 32.20 | 36.20 | 39.93 | 46.01 | 51.30 |
| A–D | 25.00 | 25.00 | 25.00 | 25.00 | 25.26 | 26.30 | 32.47 | 41.32 | 43.23 | 45.05 | 49.48 |
| Full + C | 25.00 | 25.00 | 25.00 | 25.00 | 25.52 | 31.68 | 32.29 | 34.81 | 39.58 | 46.61 | 51.30 |
| Full + D | 25.00 | 25.00 | 25.00 | 25.00 | 26.56 | 31.77 | 31.21 | 33.51 | 38.80 | 46.35 | 50.52 |

### Paired differences at 64 labels

| Comparison (percentage points) | Gap | Lower 95% | Upper 95% |
| --- | ---: | ---: | ---: |
| Online + experts minus online | +15.10 | +1.04 | +34.90 |
| Online + experts minus ridge | -16.15 | -35.94 | 0.00 |
| A–D minus full | -1.82 | -10.42 | +6.77 |
| Full + C minus full | -0.00 | -0.78 | +0.78 |
| Full + D minus full | -0.78 | -2.34 | +0.52 |

The first two comparisons use the same joint fit. The comparison against ridge also changes how the reference classifier learns. Neither comparison isolates the value of learning a router. That requires, at minimum, a direct comparison against fixed routing with identical banks and against a tuned static adapter.

| At 64 (%) | Ridge | Online | Online + experts | Full | A–D | Full + C | Full + D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Color mapping | 100.00 | 54.17 | 100.00 | 44.79 | 57.29 | 43.75 | 41.67 |
| Weight ranges | 79.17 | 29.17 | 31.25 | 32.29 | 33.33 | 33.33 | 33.33 |
| Ranking | 41.67 | 25.00 | 25.00 | 28.13 | 17.71 | 28.13 | 27.08 |
| Two flags | 100.00 | 87.50 | 100.00 | 100.00 | 89.58 | 100.00 | 100.00 |

Experts gave the online head a net 29 extra correct answers out of 192, with no top ties in either head. The family contributions were +22, +1, 0 and +6 in table order. The [literal-field control](#can-a-classifier-use-the-fields-directly) solved every color and flag query at this budget. Together those two families account for 28 of the 29 net additional answers. On the two remaining families combined, the difference was one answer in 96. These are post hoc breakdowns.

### Ties and loss at 64 labels

Four-way loss is mean negative log likelihood in nats over the answer letters. The FP32 diagnostic takes each existing hidden state and casts it and the four BF16 vocabulary rows to FP32 before multiplying. It leaves training and earlier computations unchanged. The separate online head already runs in FP32.

| Readout | Loss | Accuracy (%) | Tied (%) | FP32 accuracy (%) | FP32 tied (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Online | 1.275 | 48.96 | 0.00 | — | — |
| Online + experts | 0.728 | 64.06 | 0.00 | — | — |
| Full | 1.053 | 51.30 | 15.63 | 50.00 | 0.00 |
| A–D | 1.092 | 49.48 | 14.58 | 50.00 | 0.00 |
| Full + C | 1.054 | 51.30 | 15.63 | 50.00 | 0.00 |
| Full + D | 1.053 | 50.52 | 14.06 | 49.48 | 0.00 |

The [review questions](REVIEW-02.md#which-test-would-change-your-mind) cover stronger controls. We have no measurements beyond 64 labels here. The program that produced the full-network fits and the per-query records remain local. The shared code reproduces the tasks, ridge rule and literal-field control.
