# Can Dory learn to use four passes better?

**Follow-up** · [The second review](REVIEW-02.md) reports the first gradient checks, attention controls and few-shot adaptation tests. This first proposal records the original questions and parameter budgets.

**Research brief for review** · [Proposed tests](PROTOCOL.md) · [BF16 gradient check](STARTUP.md) · [Measurements](MAC.md) · [Window controls](BOUNDARY.md) · [Compute and staging](PLAN.md)

A small language model can spend more time on a problem by running the same layers again. What if, on each visit, each token could also choose two small changes to those layers? Would that help the model remember more facts, execute unfamiliar combinations of tools, or make better use of extra thinking time?

Our first decision is narrower. **Does a routed model beat a static update at the same training budget?** In a short Mac pilot the static update won on text prediction. In a separate follow-up, almost all of one routed model's gain over frozen Dory came from the first prediction after a context reset. We now score later predictions separately. Isolating the value of learning the routing rule requires a further control.

This is a proposal informed by exploratory results. A critical read requires no downloads or access to a GPU. Jump to the [review questions](#questions-for-reviewers) or the [prior work](PROTOCOL.md#prior-work-that-could-change-the-interpretation).

## What actually changes

[NVIDIA Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) stores 52 transformer blocks. We number physical blocks from one. The model executes the middle 24 blocks **K** times, with K from one to four.

```text
Input → [P1–14] → [P15–38] × K → [P39–52] → next-token scores
                     │
                     └─ 10 feed-forward networks per pass
                        40 opportunities to choose experts at K=4
```

The [backbone](../looplab/backbone.py) stays frozen. We change how its recurrent feed-forward networks (FFNs) transform each token. Low-rank adaptation (LoRA) represents a change to a large matrix as the product of two narrow matrices. The inner dimension is the rank. One expert supplies such a change to **both** the expanding and contracting projections. All tokens still use the original dense weights.

In the [routed version](../looplab/updates.py), a learned linear router scores the token's normalized, loop-conditioned representation. We take the two highest scores, apply softmax to those two and mix the two expert outputs. Each path has its own squared ReLU activation. The native gate and residual follow the mixture. No token is dropped. At initialization both updates are zero and the model must reproduce the frozen logits.

| Design | What one physical FFN can use over four passes | What the comparison can tell us |
|---|---|---|
| Static | One dedicated LoRA per pass | How far can a token-independent update per pass go? |
| Separate | Four banks of 16, each with its own router | How does a larger routed update compare with static? |
| Pool | One bank of 64 and one router, reused each pass | Does free access to the same total capacity help? |
| Shared | One bank of 16 and one router, reused each pass | How much do we lose with a smaller bank? |

No bank crosses physical layers. Pool versus separate also changes the number of candidates scored per visit and the number of routers. The [proposed controls](PROTOCOL.md#2-what-do-the-experts-contribute) separate router learning, access to experts and storage.

## How large is 631 million?

For the proposed separate design at rank 32, each expert has `2 × (3,072 + 12,288) × 32 = 983,040` coefficients. Each router has `3,072 × 16 = 49,152`. A token visits 40 distinct banks and selects 80 experts over four passes.

| Added values | Stored | Used for one token at four passes |
|---|---:|---:|
| Expert factors | 629,145,600 | 78,643,200 |
| Routers | 1,966,080 | 1,966,080 |
| **Total** | **631,111,680** | **80,609,280** |

This adds **15.3%** to the checkpoint's 4,116,202,816 values, bringing it to 4,747,314,496. Stored in 16-bit bfloat (BF16), the extra weights occupy 1.18 GiB. The count used per token excludes the backbone and does not predict latency. For example, the router must score all candidates, and two nonlinear paths differ from a single path of twice the rank.

The [training estimate](PLAN.md#what-can-fit-on-the-laptop) is 17.07 GiB including the base, FP32 updates, gradients and AdamW moments, before activations. That exceeds a 16 GB laptop GPU. **The rank-32 design has passed initialization checks only.** The laptop study starts at rank 4 with 80,609,280 stored trainable values. That coincides with the per-token count for rank 32.

Data may constrain the experiment first. With balanced top-two routing, a given expert in a separate bank sees about one eighth of the training positions. That is 256 assignments in the pilot, 8,000 at 64k targets, 125,000 at 1M and 125M at 1B. Assignments may be highly correlated or uneven. No parameter count alone tells us how much knowledge the model will acquire.

## What we know so far

| Evidence | Observation | Limit |
|---|---|---|
| [Mac training](MAC.md) | Mean next-token loss in nats fell from 2.310 frozen to 2.231 static, 2.273 separate and 2.271 pooled. Lower is better. | Mixed 6-bit backbone, one seed, 2,048 training targets from Cosmopedia openings, 20 validation documents. |
| [Matched restarts](BOUNDARY.md) | On 48 other documents the first prediction accounted for 98.2% of the pooled gain and 65.5% of the static gain over frozen Dory across 32 targets after reset. On the remaining 31, changes were −0.0012 nats pooled and −0.0298 static. | Post hoc. An unrelated preceding token also reduced the effect. Context and position changed together. This does not explain the original 20-document result by itself. |
| [Answer letters](MAC.md#four-passes-and-a-fixed-bank-at-each-visit) | Frozen Dory at K=1 through K=4 scored 314, 332, 340 and 339 of 384. From K2 to K4 eight answers improved and one broke. No adapter repaired that one loss. | One eligible regression leaves the rescue rate highly uncertain. The [four-task test](../QA.md) omits generated reasoning. |
| [BF16 gradient check](STARTUP.md) | On steps 2–8, the first target produced a larger task gradient on the routers than the other 63 combined. Adding BOS reduced this effect in seven matched probes at fixed weights. | The effect differed across parameter groups. Short, exploratory Mac check on training rows with separate banks. No comparison of completed fits. |
| [Mac full-attention pilot](ATTENTION.md) | Adding static attention LoRA helped both FFN designs. Static FFNs with static attention beat routed FFNs with static attention on 120 of 128 windows over targets 5–64. | One seed, 2,048 targets. The [learning-to-learn hypothesis](ADAPTATION.md) needs a separate experiment with new tasks. |
| [RTX 4090 Laptop GPU](RTX.md) | Static LoRA led on predictions 5–64 in both BF16 pilots. Frozen three-pass Dory led the 384-question check with 339 correct. | Each routing fit saw 2,048 targets and one seed. The [64k and 1M streams](BOUNDARY.md#build-the-development-stream) were prepared only. Compare methods within each series. |

### What changed after review

A single stream of educational text may give little reason for experts to specialize. We will keep that comparison interpretable by separating it from a [proposed test mixing prose, math, code and tool use](PROTOCOL.md#independent-mixed-task-screen). The latter can proceed even if the static update wins on prose. Before scaling a fit, we would compare training with different starts to each window and check what the router learns with and without the balancing loss.

## What would count as progress?

* **Generalist.** A routing gain that persists well into unseen text and transfers to independent tasks would justify testing larger budgets. A gain confined to context resets would favor a cheaper change to how examples begin.
* **Knowledge.** Teach invented facts and ask for them in new words. More reliable recall at a fixed exposure count would support added factual storage. Separately test deductions from facts supplied in the prompt.
* **Specialist.** Let the model write a program that uses documented tools. Success on unfamiliar workflows with renamed APIs would be stronger evidence of transferable skill than memorizing the usual call sequence.
* **Computation.** Determine whether a routing decision improves a particular step by changing that decision and measuring the consequence. A colorful map of expert preferences alone cannot establish specialization.
* **Effort.** Measure whether four passes solve more problems than two within the routed model and whether the improvement exceeds the static model’s. Protect two-pass performance. A separate experiment asks whether the deeper model can teach a cheaper one.

### Could it compete with larger models?

The starting point already depends on the task. In [NVIDIA's benchmark table](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16#benchmarks), unmodified four-pass Dory scored 77.4 on LiveCodeBench v6 versus 66.5 for Qwen3.5-9B. On GPQA Diamond the same comparison went the other way, 75.6 versus 80.9. These are vendor results. They give us no estimate of the gain from adding experts.

We would report two numbers side by side on the **same items**. How much did the adapter improve Dory? How much of a gap to a larger reference remained? A win on a particular workflow is a useful result even if broader reasoning scores stay flat. The [evaluation protocol](PROTOCOL.md) sets out how to distinguish these claims.

## Questions for reviewers

1. What cheaper control could explain an apparent routing advantage, especially at the first few predictions?
2. Which existing benchmark or paper best separates acquiring facts, composing known operations and spending more computation per problem? Where does our design duplicate earlier work?
3. Which comparisons fairly price the extra parameters, search time and dispatch overhead? What effect would justify a 10M-target run?
4. What failure could pass the proposed tool or depth tests? Which single change would make the result more convincing?

A useful review can be short. Name the claim at risk, describe a way the experiment could mislead us, and suggest the smallest discriminating test or a reference. Corrections to arithmetic, prior work and implementation details are welcome.
