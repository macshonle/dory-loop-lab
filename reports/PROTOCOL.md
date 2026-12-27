# How we would test routed LoRA in Dory

[Research brief](REVIEW.md) · [Current commands](../README.md) · [Resource limits](PLAN.md) · [Input and scoring recipe](BOUNDARY.md)

**Status after review.** The original 64k comparison remains a reference for one training recipe. A [new eight-window BF16 diagnostic](STARTUP.md) motivates checking the start of each training window before scaling. We propose a second, independent test on mixed tasks. Neither test can settle every application of routing. New fits, controls and task generators below are proposals. The measurements use no new validation data.

[Text prediction](#1-does-routing-help-beyond-the-first-few-tokens) · [Routing controls](#2-what-do-the-experts-contribute) · [Knowledge](#3-can-it-acquire-knowledge-or-combine-it-better) · [Tool use](#4-can-a-specialist-execute-a-new-workflow) · [Effort](#5-does-extra-thinking-pay-for-itself) · [Scaling](#6-how-would-we-decide-whether-to-scale) · [Prior work](#prior-work-that-could-change-the-interpretation)

## 1. Does routing help beyond the first few tokens?

**Primary development comparison.** At 64,000 training targets and four passes, compare separate banks of 16 rank-4 experts with static rank 8 per visit. For each validation document and initialization compute

```text
D = mean negative log probability of targets 5–64 with separate banks
  − mean negative log probability of the same targets with static LoRA
```

Average paired differences equally over documents and seeds. Negative D favors the routed design. This comparison changes storage, the number of nonlinear paths and the training objective. A win here alone cannot establish that the model learned a useful routing rule. Use natural logs. Exclude the training penalty. Score all 128 windows, including the 12 actual document openings. Each has 65 tokens and 64 predictions. Count predictions from one. Keep the entire input. Excluding early *scores* leaves their context available.

* **Inputs.** Use [curve-v1](BOUNDARY.md#build-the-development-stream), a pinned FineWeb-Edu sample. Freeze row order, offsets, tokenizer, split and manifest across methods. The 1,000 training windows are a prefix of 15,625. Validation contains 8,192 targets. The overlap checks cover this split and the 384 QA prompts. They cannot rule out pretraining exposure, paraphrases or overlap with new evaluations.
* **Fits.** Compare frozen, static, separate, pooled 64 and shared 16 at identical budgets. Use [the reference trainer](../looplab/train.py), BF16 base, FP32 updates, batch one, 1,000 steps, AdamW at 0.0001 and initialization seeds 421–423. The routed objective adds 0.01 times the balancing penalty. Verify zero-update parity, gradients, reload and identical frozen scores first. Preserve each endpoint before any continuation.
* **Diagnosis.** Also report all positions, 1–4 and 5–64 separately for opening and interior windows. For finalists, rescore position 1 separately from 2–4 with and without a beginning-of-sequence marker using [matched shapes](BOUNDARY.md#score-existing-fits-without-retraining). Test adding the marker during training and masking the first target loss in separate fits. Account for both processed and supervised tokens. If the advantage vanishes after warm-up, prioritize window construction.
* **Persistence.** Even interior windows restart the model. A gain entirely at targets 5–8 can win the screen. For a persistence claim, rescore interior targets 33–64 with the same immediate context, once from the window start and once restoring 64 preceding source tokens. Restrict both arms to identical eligible windows, retain source offsets and report coverage. Repeat on a fresh source. This requires recovering the preceding text beyond the saved arrays.

### Before extending a recipe

The [startup probe](STARTUP.md) found that the first target can drive the router disproportionately even when scoring later targets at evaluation. Preserve existing runs. These additional training policies require a new version of the trainer. For a fresh series, start with static rank 8 and separate 16 × rank 4. Compare three policies on identical training windows.

| Training history | Scored targets | What it tests |
|---|---|---|
| Original, no marker | 1–64 | Reproduce the reference |
| BOS then original tokens | Same 1–64, omit prediction of the first input token | Supply a predecessor at fixed supervision |
| Original, no marker | 2–64, retain every input | Remove the first direct loss while preserving context |

Use the mean over supervised targets. Report prediction counts, processed tokens and elapsed time. Exclude padding from router statistics and balance. For BOS, specify whether the extra position contributes to balance. Exclude it in the main contrast. Evaluate every fit under both matched histories on targets 5–64. For routed fits cross each policy with penalty coefficients 0 and 0.01. Examine gradient norms, alignment, effective support and cumulative expert loads. A four-target mask is a sensitivity check. Keep both the original and any revised recipe visible.

### Which model advances to 1M?

Apply this proposed rule only to FineWeb-Edu. Preserve the original comparison separately when changing the training recipe. The thresholds are practical screening choices. A negative result here leaves the mixed-task study open.

1. At 64k, rank separate, pooled and shared by mean loss on targets 5–64. For each, compute its paired gap to static as above. Always publish the primary separate comparison.
2. To qualify on quality, require at least 0.005 nats improvement over static on average (about 0.5% lower perplexity) and improvement on at least two of three seeds. Flag for review any candidate whose mean [QA](../QA.md) score trails either static or frozen by more than four of 384 answers. This is a warning threshold of roughly one percentage point, far too coarse for a claim of preserved accuracy.
3. Extend static and the lowest-loss qualifying candidate without a warning. Break ties by lower measured training time. If none clears the screen, keep static as the default. A separately labeled study of a possible late crossover could still be worthwhile if the deficit is shrinking from 16k to 64k. Declare it before running longer.
4. At 1M, report the paired change in the selected model's gap from 64k. A shrinking deficit suggests convergence. A crossover requires a reversal in ordering. Check the gap and its change on fresh data before extrapolation. The cost of this screen is that it can miss a late crossover.

### Independent mixed-task screen

Test whether routing helps when objectives compete. Propose 1,000 windows of 64 supervised targets, 250 each from prose, worked math, code and structured tool workflows. Freeze sources, usage terms, exclusion lists, document and template splits, domain order and preprocessing before fitting. Match loss masking and target counts across methods. Preserve complete task context for supervised examples, charge prompt tokens separately and disclose truncation. No mixed corpus has been cleared or built yet.

Compare jointly trained static and routed models, plus a static specialist per domain trained on its exact quarter of the mixture. For the primary development comparison, average the four within-domain differences in held-out loss, separate rank 4 minus static rank 8. Report every domain and execution or answer accuracy separately. A claim about reduced interference also requires a smaller joint-versus-specialist deficit, with matched domain exposure and total training cost disclosed. Add matched single-domain routed fits to estimate that interaction.

## 2. What do the experts contribute?

The [A–H placement plan](PLAN.md#where-should-the-experts-go) prioritizes a four-way Mac pilot. Arms C and D add the same static LoRA to full attention, paired with routed and static FFNs respectively. A and B keep attention frozen. Compare the attention gain in each pair and C against D directly. These arm labels apply only to the placement study, separate from the 64k comparison in section 1.

A result against static rank 8 alone cannot identify the cause. Change one factor at a time where possible.

| Question | Comparison | Remaining limitation |
|---|---|---|
| Would a larger static update work? | With 16 experts of rank r, use static rank 2r for equal selected factor counts and 16r for equal stored factors. At r=4 these are 8 and 64. At r=32 they are 64 and 512. | Routers cost extra. Neither comparison guarantees equal compute. |
| Does learning the router matter? | Start with identical experts and routers. Train both or freeze the random router. Repeat with the balance penalty off. Also try balanced assignments independent of token content. | A fixed random projection still depends on the token and can produce skewed loads. |
| Does access across passes help? | With the same 64 experts and one 64-output router, compare disjoint fixed masks of 16 per pass, overlapping masks of 16 and unrestricted selection. Compare one router with four at fixed access. | Overlap changes exposure. Four routers add parameters. Report unused capacity. |
| Do later visits benefit from new choices? | Within shared 16, compare recomputing scores, giving each pass its own router, and replaying the first choices **and weights** on current states. | Separate banks assign unrelated meanings to identical expert numbers. |
| More experts or more rank? | First hold factor storage fixed at 4×16, 8×8, 16×4 and 32×2 (experts × rank). Then vary expert count at fixed rank. | The first sweep changes active capacity, the second changes storage. |
| Does recurrence matter? | Repeat a single-site update before, inside and after the loop. Compare one visit with tied visits, then repeat on a similar ordinary decoder. | Position and model family affect results. See [matched channel, rank and dense controls](PLAN.md#compare-the-right-things). |

**Optimization controls.** Current updates have unit gain and one learning rate. Sparse assignment changes exposure and gradient variance. It does not imply an eightfold reduction in AdamW step size. For both static and routed methods, give the same number of development trials to the learning rate, unit gain versus [rank-stabilized scaling](https://arxiv.org/abs/2312.03732) with fixed alpha, and equal versus faster B-factor learning rates ([LoRA+](https://arxiv.org/abs/2402.12354)). Include static ranks 8 and 64. The latter matches stored expert factors and excludes 1,966,080 router entries. Compare expert outputs on common inputs because B-factor similarity depends on the choice of basis.

If the penalty changes results, test [historical load biases](https://arxiv.org/abs/2408.15664) for selection only. Keep mixture weights based on unbiased logits, update the bias once after each training step and save it for resume. Prevent updates during validation or checkpoint recomputation. Retain zero-update parity. [Ortho-Hydra](https://arxiv.org/abs/2605.03252) motivates studying symmetry in diffusion models. A different initialization that changes starting logits needs a separate baseline.

Require the learned versus frozen router comparison before crediting **learning the routing rule**. Measure loads across training, fraction of unused experts, routing concentration, overlap across visits within a bank and results by task and step. The current logger samples counts at endpoints. Full-stream measurement is an extension. For a proposed specialist expert, predict **before testing** which held-out steps should suffer if its choices are reassigned. Compare the loss of success against equally frequent substitutions elsewhere. Check effects across seeds and control for token identity and position. Concentration alone could reflect vocabulary.

## 3. Can it acquire knowledge or combine it better?

Create fictional entities and randomly assigned relations after freezing the checkpoint. Vary the number of distinct facts and repetitions independently, recording the total training tokens. Match exposures across methods. Keep test wording and deduction templates out of training. Include a matched set of random associations never taught to any model to detect leakage or guessing.

| Probe | Information available at test time | Primary score |
|---|---|---|
| Recall | Paraphrased question about a taught fact, no source text | Exact answer accuracy above the untaught control |
| Composition | All required premises in the prompt, with distractors | Accuracy on unseen chains by dependency depth |
| Combined | Taught component facts, unseen chain, no supplied premises | End-to-end accuracy alongside separate recall of each premise |
| Retention | Fixed unrelated tasks before and after fitting | Paired new errors and corrections by task |

Compare one fixed wording with several paraphrases at matched exposure. Vary the order of facts independently. Separate entities used to teach the question format from those used to test extraction of taught facts. Use forward-only chains first, then score [inverse relations](https://arxiv.org/abs/2309.12288) separately. Add [Ouro-style](https://arxiv.org/html/2510.25741v1#S6) modular arithmetic trees with supplied rules. Report the [composition failure rate](https://arxiv.org/abs/2210.03350) among items where every component was answered correctly, its denominator and an analysis on items all models got right at one hop. Separate direct answers from generated intermediate steps.

[Biography extraction](https://arxiv.org/abs/2309.14316), [dense capacity experiments](https://arxiv.org/abs/2404.05405) and [LoRA memorization](https://arxiv.org/abs/2607.21351) use different tasks. Measure acquisition at each budget. A storage ceiling would require a plateau across exposures and optimization settings. Do not multiply the 631M count by a published bits-per-parameter estimate.

A recall gain without a gain given the premises supports a narrower memory claim. Compare capacity curves at the same exposure levels before claiming more storage. Report unconditional composition accuracy even if also conditioning on correct recall. Different models can recall different subsets.

## 4. Can a specialist execute a new workflow?

**Proposed Psychoscript experiment.** Ask the model to write a program against documented tools exposed via a local Model Context Protocol (MCP) bridge. One candidate runtime is [Psychoscript](https://github.com/anomalyco/psychoscript). Pin and verify the runtime, bridge and schemas before use. All fixtures would be simulated, with no live accounts or network access.

> For each customer with an overdue invoice, open one follow-up ticket unless one is already open. Return the affected customer IDs.

Include duplicate invoices, pagination, a customer outside the user's scope and a timeout immediately after a successful write. A retry that creates two tickets fails. A different valid program can pass.

1. Split **workflow templates before instances**. Represent a workflow as operations connected by data dependencies. Hold out entire graph shapes built from familiar operations. Match tool frequencies, call counts and distractors where possible. Include a separate, fully documented unseen domain.
2. Cross familiar versus unseen graphs with original versus randomly renamed tools and arguments. Update documentation consistently and keep aliases out of training. Use fresh hidden database states for every evaluation family. The main transfer score is success on unseen graphs with renamed, documented interfaces. Report all four cells.
3. Compare frozen Dory with schemas and examples, a tuned prompt with retrieved documentation, static LoRA and routed LoRA. Give trained variants the same documentation and prompt controls. First compare one joint model with one specialist per domain on the same union of examples, charging the sum of specialist training costs. Then compare a single domain specialist with the joint model as training time increases. Record when each first reaches a development-set success target and verify those checkpoints on held-out workflows. Report selection with a known domain separately from automatic domain selection.
4. Check an independent reference solution on each fixture. Reset state between trials. Score exact task success only when the returned answer, allowed final state and full trace of permissions and side effects agree with the specification. A forbidden write later undone still fails. Report invalid programs, retries, duplicate actions, cost and repeated success separately.

Give two fixtures the **same timeout**, one before commit and one after. Expose a way to check committed state. A blind retry should fail one case and always giving up should fail the other. Include no-op and read-only controls. Check [required milestones and forbidden events](https://arxiv.org/html/2408.04682v1#S2.SS3) with an independent commit log. Score isolated calls, independent parallel calls and [dependent calls](https://aclanthology.org/2025.emnlp-main.1702/) separately. [Earlier looped-model work](https://arxiv.org/html/2608.18171v2) used static single-turn tests.

For [Psychoscript v0.21.0](https://github.com/anomalyco/psychoscript/blob/v0.21.0/README.md), omit optional recovery suggestions on every split, control clocks and randomness, and run each fixture in an externally time- and memory-limited worker. Keep the MCP bridge separate. Replay permission alone does not deduplicate writes.

A gain confined to familiar graphs or names suggests memorized routines. Success on renamed graphs still depends on reading documentation. Include short, single-call lookup tasks to quantify that burden.

## 5. Does extra thinking pay for itself?

The current [training loop](../looplab/train.py) fixes K=4. A fixed-depth improvement establishes utility at that setting. Dory's [conditioner](../looplab/backbone.py) encodes both progress and total budget. **Run K=2 independently.** Stopping a K=4 execution halfway gives different states.

Use the [384 answer-letter items](../QA.md) as a regression warning. The eight corrections and one loss give an exact two-sided paired McNemar p of 0.0391. With just one more loss it would be 0.1094. Both are descriptive and unadjusted. Counterbalance answer order and check generated answers.

For a more sensitive primary depth test, generate fresh query-first lookup chains with three hops and a single exact answer. Hold maps out by family. Use one-hop controls, vary distractors, and counterbalance lookup versus arithmetic order on matched trajectories. [Reversal Blocking](https://arxiv.org/html/2612.38583v1) motivates this design. Its 16/40/16 model differs from [Dory 2.0](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/blob/main/config.json). Stay within K=1–4. Add [Loop Dropout](https://arxiv.org/html/2609.34218v3) as a control for **shared** updates. Its Ouro experiments distinguish activating an adapter on a particular visit from changing the backbone's configured depth.

For an elastic experiment train both static and routed models on the same mixed-K schedule, initially equal numbers of K=2 and K=4 windows with identical assignments to examples. Log how often each bank trains. Later pass-specific banks get fewer examples. Include a tied static update and a tied bank with a shared router so extra passes can reuse exactly the same weights.

Let S be the fraction of held-out problems solved on the first attempt. Evaluate each item in every condition, then estimate

```text
extra return from routing = (S_routed,4 − S_routed,2) − (S_static,4 − S_static,2)
```

For example, routed accuracy rising from 60% to 70% while static rises from 66% to 71% gives a positive five-point interaction. Routed still loses at four passes. Conversely, a routed model falling from 74% to 72% against static falling from 74% to 69% has a positive interaction and still does worse with more passes.

For a claim of better returns to extra passes, require all four checks on the same held-out items.

1. Routed K4 beats routed K2.
2. Its gain exceeds the static gain.
3. Routed K4 beats both static K4 and frozen K4.
4. Routed K2 stays within a predeclared harm margin of both static K2 and frozen K2.

Report every correct-to-wrong and wrong-to-correct count, including losses on formerly stable items. For the original rescue question, define eligible cases using **frozen** K2 successes lost at frozen K4 and report their denominator. Score all items as well.

Also compare a fixed-K4 fit with the mixed-K fit at K4, once at equal tokens and again at equal training time. This measures the price of retaining flexible depth.

A separate compression study would teach K2 from a frozen K4 teacher. Give static and routed students the same teacher outputs and include teacher-free controls. Compare with native K2 and K4 at measured cost, including teacher generation during training. Faster K2 at comparable accuracy and better K4 reasoning answer different questions.

## 6. How would we decide whether to scale?

* **Independent tests.** Freeze the selected comparison, equal learning-rate search budgets, prompts, decoding, stopping rules and evaluation code before opening a fresh source. Screen that source against all available adaptation data and disclose any unknown exposure during pretraining. Use generated math, executable code with hidden tests and reading comprehension alongside new task families. See [candidate suites and known reuse](PLAN.md#outcomes-that-would-change-the-decision). Reused public benchmarks are secondary checks.
* **Uncertainty.** Show every seed delta. For text, average paired deltas over seeds within each document, then bootstrap whole documents together across methods and budgets for a 95% interval. For generated tasks resample independent problem families, keeping variants, states and retries together. These intervals condition on the fitted models and data order. The [current initializer](../looplab/updates.py) uses adjacent offsets for different tensors, so neighboring runs can reuse random seeds across roles. Preserve the screen and use distinct streams by run, site, pass and role for confirmation, with new data orders.
* **Thresholds.** Use development variance to size the independent sample. Before collecting confirmation scores, specify the smallest worthwhile gain, maximum acceptable loss on protected tasks and a cost ceiling. Require intervals to clear the relevant margins. If too wide, call the result unresolved. Choose one primary contrast per claim and adjust multiple confirmatory comparisons within each family, for example with Holm's procedure. Other analyses remain exploratory.
* **Larger references.** Compare frozen and adapted Dory with stock Qwen3.5-9B and Gemma 4 12B where feasible. Match task content, tools, examples, trials and limits while using each model's native template. Report tuned rivals separately. Compare equal output budgets and equal wall time on the same hardware. Record peak memory, generation length, tool calls, latency and total cost per success including failures. Keep per-task outcomes visible.
* **Spending.** Repeat promising equal-token results at equal training time on the same hardware, counting search and evaluation separately. For a priced 10M pilot, require a confirmed gain over a tuned static control on independent mixed-domain or task outcomes, acceptable retention and a favorable cost comparison. A 0.005-nat win on the educational text screen alone is insufficient. If only the tool study succeeds, pursue that application. A 100M or 1B run still requires sustained gains, screened data with suitable usage terms and a new spending decision. [Resource plan](PLAN.md#stages-and-stopping-rules).

## Prior work that could change the interpretation

* [Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) motivates the pass-specific static control. [Improving Recursive Transformers with Mixture of LoRAs](https://arxiv.org/html/2512.12880v2) already combines recurrence and low-rank experts in compact encoders. [LOOM](https://arxiv.org/abs/2610.01153) studies repeated expert choices in looped MoEs. Our question concerns adapting a frozen, budget-conditioned decoder.
* [MixLoRA, Table 2](https://arxiv.org/html/2404.15159v3#S4.SS2) reports a five-task mixed-training average of 75.3 versus 65.5 for LoRA on Llama 2 7B. In [ReMix, Table 1](https://arxiv.org/html/2603.10160v1#S4), MixLoRA trails rank-stabilized LoRA on GSM8K and HumanEval despite using more trainable parameters. The training recipes differ. Include a tuned static baseline.
* [Ouro, section 6](https://arxiv.org/html/2510.25741v1#S6) motivates separating factual recall from composition. [NVIDIA's Dory report](https://research.nvidia.com/labs/nemotron/dory2.0/) motivates depth distillation. The released model already received this kind of training.
* The [compositional split proposed by Keysers et al.](https://arxiv.org/abs/1912.09713) motivates holding out combinations of familiar operations. [τ-bench](https://arxiv.org/abs/2406.12045) motivates final-state checks and repeated trials. [AI Agents That Matter](https://arxiv.org/abs/2407.01502) motivates explicit cost comparisons. Our proposed simulated suite would adapt these ideas.
