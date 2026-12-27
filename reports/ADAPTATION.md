# Does a reusable LoRA make new experts easier to train?

[Architecture matrix](PLAN.md#where-should-the-experts-go) · [Mac attention pilot](ATTENTION.md) · [Task designs](PROTOCOL.md)

**Hypothesis.** A static adapter learned across tasks could put Dory in a state where a fresh expert bank can learn an unfamiliar rule from fewer examples. We would count this as an improvement in adaptation speed. A model that starts five points ahead and stays five points ahead has shown a useful transfer benefit. Its learning rate on the new task could be unchanged.

In the [first Mac transfer pilot](TRANSFER.md), fresh routed experts with either saved attention update and the matched control all scored 25% through 16 examples. At 64, C's four-choice accuracy advantage changed sign under a second tie rule. The wider controls and explicit meta-training below are proposed. The earlier A–D fits jointly trained their active components on one text stream and cannot establish learning to learn.

## Two ways to combine the adapters

* **Across components.** Use C's static updates in full attention as the reusable component. Train a new routed FFN bank on each task. Use D's static attention with new static FFN updates as a control.
* **Within an FFN.** Keep one static LoRA on the path of every token and add a routed correction to each projection. Start with static rank 4 plus two selected rank-2 experts. Compare static rank 8 alone, two selected rank-4 experts alone and a second static rank-4 correction in place of routing. This matches nominal active factor counts. Also report stored values, execution cost and effective update size. A separate higher-capacity study can lift the rank constraint.

“Static” describes the selection rule. Its weights can learn across training tasks and then stay fixed while the learner adapts to each new task.

## What the first fits can tell us

The Mac saved the 96 FP32 attention factors from C and D separately. Each set has 1,966,080 entries, with no FFN factors, routers or optimizer state. We checked every exported value against its original checkpoint. At each visit and projection we compared the actual matrix changes, using the Frobenius cosine of the two low-rank products. We independently verified the calculation by forming the changes in blocks of rows.

| Comparison across 48 matched changes | Minimum | Median | Maximum |
|---|---:|---:|---:|
| Cosine between C and D | 0.9952 | 0.9986 | 0.9996 |
| Norm of C change divided by norm of D change | 0.9926 | 1.0017 | 1.0079 |
| Norm of their difference relative to the D change | 3.0% | 5.4% | 9.8% |

The two FFN designs produced closely aligned attention changes in this short run. They also shared attention initialization, the same 32 training examples in the same order and nearly identical early predictions. This post hoc observation cannot distinguish a reusable learning mechanism from a common response to the same data, including window resets. Repeat with independent initializations and different sources. Include a norm-matched random attention change and a BOS-trained source in the transfer controls. Measure behavior directly because similar changes in weight space can have different effects across four passes.

## First experiment with the Mac checkpoints

Use synthetic tasks with many possible rules, such as converting records into a new schema. For each task choose a fresh mapping of field names, a unit conversion and a filtering rule. Provide enough examples to identify the mapping. Keep query records disjoint from demonstrations and validate them with a reference interpreter. Make ambiguous early budgets visible. Use exact output agreement after canonicalization, with invalid outputs scored as failures.

1. Split by task family and rule combinations before drawing records. Hold back entire families for confirmation. Keep query labels out of prompts, adapter updates and hyperparameter selection.
2. Create three starting conditions from the Mac fits. Use no attention update, only C's attention factors, or only D's attention factors. Remove every fitted FFN update and router. In each condition start identical fresh FFN factors, router and optimizer state for the same seed. Freeze the attention factors throughout each adaptation. The zero-update parity check is against that condition's own starting logits.
3. Cross all three conditions with static and routed FFN learners so the attention source and the new learner can vary independently. Include frozen prompt-only and demonstration-only controls. Evaluate the intact jointly trained checkpoints separately. Stripping a component can break co-adaptation, which is why a negative result here is inconclusive about a purpose-trained initializer.
4. For each task, measure success on the same held-out queries before adaptation and after nested sets of 1, 4, 16 and 64 examples. Keep assignments, order, supervision and search budgets paired. Log supervised tokens, updates, elapsed time, memory and K. Include both equal-example and equal-time comparisons. Discard learned task state before the next task.
5. To distinguish acquiring a skill from choosing an existing one, also keep a previously trained expert bank fixed and update only a fresh router. Compare against reusing its original router and against adapting fresh experts. Record the extra training cost of the reused bank.
6. Start at fixed K=4. Once the effect is reproducible, test K=2 and K=4 with native conditioning and matched mixed-budget training. Test whether a shared initialization benefits later passes specifically. A single-visit ablation within K=4 answers a different question.

### What would persuade us?

For a fixed learner let S(source, n) be query success after n examples. The proposed primary exploratory comparison is C attention versus no attention update with the same fresh routed learner at 16 examples.

```text
extra learning = [S(C, 16) − S(C, 0)] − [S(none, 16) − S(none, 0)]
```

Report all starting scores and absolute 16-example success. Require both a positive learning difference and a better final score. A lower start can make the difference look large. Check full learning curves, ceiling effects, time to a fixed success target and performance on unrelated tasks. Compare this difference for routed versus static learners before attributing a benefit to experts. Pair by task and resample independent families, keeping queries, seeds and budgets together. Freeze the comparison before an untouched replication.

## A direct test of learning to learn

The [Mac meta-training study](META.md) takes the next step with one attention visit, one routed FFN and a differentiable ridge classifier. Its primary comparison tests the incremental value of experts at eight labels on new tasks.

The goal is to train a common static adapter to optimize performance **after** the experts adapt. For each training task, take a few gradient updates on its support examples using temporary experts. Evaluate the adapted model on disjoint queries. Use that query loss to update the reusable adapter across tasks, then discard the temporary weights. At test time freeze the reusable adapter and give each unseen task the same adaptation budget as the controls.

Compare this objective with ordinary joint training on the same available examples and with a compute-matched multitask baseline. Start with a small number of layers and one differentiable inner step. The exact gradient includes how changes in the static adapter affect expert learning. Detaching the inner step removes that dependence and should be reported as an approximation. For a hard top-two router, gradients also condition on the selected expert indices. Keep a static inner learner as a simpler reference.

This follows the post-adaptation objective in [Finn et al., Model-Agnostic Meta-Learning](https://proceedings.mlr.press/v70/finn17a.html). [Raghu et al., Rapid Learning or Feature Reuse?](https://arxiv.org/abs/1909.09157) motivates the frozen-feature and simpler learner controls. The question is whether training for adaptation buys anything beyond reusable features, extra data or a better initial prediction.
