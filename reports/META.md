# Can learning to adapt save labeled examples?

[First transfer pilot](TRANSFER.md) · [Hypotheses](ADAPTATION.md) · [Episode generator](../looplab/meta_tasks.py) · [Task tests](../tests/test_meta_tasks.py)

Can training a reusable attention adapter specifically for adaptation make fresh routed experts and a linear classifier more accurate with eight new labels than the same classifier alone? The previous pilot used attention changes learned on text. Here the outer optimizer sees how well each temporary learner performs on queries after it adapts.

## Comparisons chosen before evaluation

* **Primary.** Freeze the jointly meta-trained attention. At eight labels compare fresh experts plus centered linear ridge with centered ridge alone at the same readout. This is the budget used in meta-training.
* **Added value of meta-training.** Subtract the corresponding expert advantage with unchanged attention. Compare against a separately meta-trained ridge-only attention adapter and a frozen final-layer classifier. Compare exact differentiation with detaching the expert updates.
* **Fewer labels.** Compare the combination at 4, 8, 16 and 32 labels with the classifier at twice that budget on the same questions. Report the full matched 4, 8, 16, 32 and 64 curves. A single favorable comparison is exploratory.
* Average task families equally, keep each family's four evaluation seeds together, and use paired whole-family resampling. Give fractional credit for tied maxima. With four families and one outer run per objective, uncertainty estimates describe this panel only.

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

The ordinary baseline has the same labeled records. A single head faces changing codebooks. Training costs differ. Include zero change and the matching P34 pass-four factors extracted from C and D as additional controls. Earlier C and D visits remain unchanged in this local experiment.

## Full network learning curves and objectives

A separate study keeps the [original bank](TRANSFER.md#implementation) at all 40 recurrent FFN visits. It evaluates after 0, 1, 4, 8, 16, 24, 32, 40, 48, 56 and 64 labels. For each of two evaluation seeds and four families, compare full-vocabulary loss, loss restricted to four letter tokens, a freshly initialized affine classifier alone, and the same classifier trained jointly with the experts. Run these comparisons with unchanged attention. Compare full-vocabulary training with C and D's complete frozen attention updates as well. Preserve all four letter logits, split ties and reproject the same hidden state through the four vocabulary rows in FP32 as a check.

This track uses one AdamW step per new label and reads the final normalized state. The affine classifier has 12,292 parameters and its gradient is clipped independently from the expert bank. These learning curves answer a different question from fitting a fresh ridge head to the entire support prefix at visit 107.
