# What changes after the second review?

[Independent review, as received](EXTERNAL-REVIEW-02.md) · [Brief under review](REVIEW-02.md) · [Few-shot results](META.md) · [Text controls](PROTOCOL.md#before-extending-a-recipe)

**Handoff for the Mac and Razer.** The reviewer makes a strong case for a better static baseline and a check on training history before spending 64,000 targets per fit. The earlier pilots remain useful references. The proposed runs below have not started. The independent review is archived unchanged at `94aab1d`.

## Narrow the claim about meta-training

The reusable attention adapter improved **eight-example ridge accuracy on these four synthetic families** by 9.24 percentage points. The gain fell to 0.87 points without color mapping. At 64 examples it was −1.69 points with all four families. This is compatible with learning where to find a literal field. The measurements cannot tell us whether Dory lost relational information or whether this classifier had more difficulty reading it. Varying field order while holding the rule fixed would help distinguish those explanations.

Pause further two-step sweeps on these templates as evidence for persistent experts. For future adaptation tests, compare ridge, a linear head trained to a fixed convergence criterion and in-context examples matched for records, order and label budget. Report the context and time costs. The [one-pass online head](META.md#full-network-learning-curves-and-objectives) remains a reference for streaming use. Its gap to ridge alone cannot tell us how much extra optimization would close it.

## Did ridge fit the examples too closely to learn?

**High classification accuracy hid substantial residual error.** We checked the eight labeled examples in each evaluation task, before the first expert step. We replayed P34 and P35 on CPU from cached P33 states, then differentiated the support cross-entropy through the centered ridge solve. Each row averages over the same 16 support sets. The second row also averages over four saved attention initializations.

| Attention at P34 | Support accuracy | Relative residual | Cross-entropy (nats) | Feature gradient norm |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | 99.22% | 56.19% | 0.41776 | 0.003700 |
| Jointly meta-trained | 99.22% | 44.20% | 0.28670 | 0.001093 |

The residual is the Frobenius norm of the difference between one-hot targets and the fitted ridge scores, divided by the norm of centered targets. We multiply scores by four for cross-entropy only. The gradient is with respect to the eight P35 feature vectors. Across the 64 evaluations with trained attention, residuals ranged from 31.68% to 61.93%. The feature gradients were smaller on average and always nonzero. The CPU replay matched all 1,920 saved query decisions across the five settings, with maximum absolute score discrepancy below 0.00121. These are repeated checks on 384 queries.

The [ridge penalty](../looplab/adaptation_probe.py) explains why a 3,072-dimensional feature vector does not guarantee interpolation here. For centered features X, divide the Gram matrix XXᵀ by its mean diagonal to obtain K with trace 8. For centered targets Y the residual is (I + K)⁻¹Y. Two examples of each of four labels give Y three equally weighted orthogonal directions. The relative residual is smallest when all eight units of trace are split equally among those directions, giving a lower bound of 1 / (1 + 8/3) = **27.27%**. This follows from convexity of (1 + x)⁻² applied to the squared residual. Constant features give a residual of 100%.

In the original first evaluation run the router weights moved on all 16 tasks after two steps, with L2 changes from 0.108 to 0.812. Identical initial expert outputs still leave only the second step with a possible router task gradient. The optimizer normalizes the entire bank gradient. Movement alone says little about useful specialization. These checks concern the final adapters at evaluation. We did not reconstruct the changing outer-loop states during training. A future test could cross-fit the support loss and compare learned routing, fixed random routing and a static adapter at equal step counts.

## What to test before a longer run

1. **Change the history first.** On the same short windows, train C and D with a beginning-of-sequence marker and the original 64 targets. Keep the historical no-marker fits and a separate mask of the first four targets. Report processed and supervised counts, exclude padding and the marker from load statistics, and score predictions 5–64 and 33–64 with both histories. The [fixed-weight gradient check](STARTUP.md) measured sensitivity. Training with the marker could have a different effect.
2. **Isolate the router change.** Compare the current 0.01 penalty, no penalty and [selection bias from past loads](https://arxiv.org/abs/2408.15664). Keep the bias out of the selected mixture weights, update it only after observing a training batch and freeze it for evaluation. Log gradient alignment as well as norms. Preserve the zero-change initial reference. [Ortho-Hydra](https://arxiv.org/html/2605.03252v1) also starts with a zero output scale. Orthogonal directions alone cannot supply a first-step router task gradient while all expert outputs coincide.
3. **Tune the static comparison fairly.** Keep D at rank 8 for nominal active rank. Add rank 64 on the FFNs with the same rank-8 attention. That matches C’s stored expert factors. Including attention, D64 trains 80,609,280 values and C trains 82,575,360. The difference is 1,966,080 router entries. Give each method equal search budgets, test [rank-stabilized scaling](https://arxiv.org/abs/2312.03732) and [separate factor learning rates](https://arxiv.org/abs/2402.12354) explicitly, then lock settings before comparing seeds.
4. **Separate text from task diversity.** Keep FineWeb-Edu as a reference. A second stream needs pinned, licensed prose, math, code and tool examples, held-out sources and fixed mixture weights. At 16k and 64k, report paired per-domain losses, time and retention at independently configured K2 and K4. Use a fresh confirmation split for any apparent domain advantage.

The reviewer proposes a 0.01-nat advantage on predictions 5–64 over tuned D64 in at least two of three seeds, a one-point retention margin at each depth and effective support above 1.3. These are proposed screens. Report all seeds and paired uncertainty. A widening gap on a domain picked after inspection needs replication. For [ReMix effective support](https://arxiv.org/html/2603.10160v1#S2.SS2), a router that always picks the same two experts with equal weights scores the maximum of 2. Also measure per-expert load, dead experts and similarity of expert outputs on shared inputs. Comparing B factors alone depends on the basis chosen for each low-rank update.

## Two inexpensive architectural controls

The [backbone](../looplab/backbone.py) and BF16 checkpoint shapes distinguish trainable values from added storage. The following counts cover recurrent P15–38 only.

| What changes | Trainable values |
| --- | ---: |
| Only the native adapter gate, weight and bias, 24 sites | 1,579,008 |
| All four native affine heads at those sites | 58,423,296 |
| Full native conditioning modules including down and up projections | 96,172,032 |
| One initial GDP state per recurrent GDP site | 2,162,688 |
| Separate initial GDP states for four passes | 8,650,752 |

Only the narrow gate control among the three conditioning options is cheaper to optimize than D’s 11,796,480 values. These native parameters already exist. [Initial-state tuning](https://arxiv.org/html/2604.01168v2) suggests another control before routing GDP projections. Dory has 11 recurrent GDP sites with a 96 × 32 × 64 state each. Validate zero-state parity, resets and continuation across cache boundaries. Measure initialization and memory traffic, especially on short requests.

## A depth benchmark worth reproducing

[Reversal Blocking, Appendix F, Table 18](https://arxiv.org/html/2612.38583v1#A6) reports 11, 26 and 44 correct out of 50 at one, two and four passes on three-hop queries. The corresponding four-hop counts are 11, 15 and 24. The model described in that paper is [Dory 1.0](https://arxiv.org/abs/2611.03998). Establish the [Dory 2.0](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) baseline independently using the same problems at every configured depth, with the query first, two demonstrations, 20 rows per table and five choices. Track forced choices, generated answers and refusals separately. For nested tools, [NESTful](https://aclanthology.org/2025.emnlp-main.1702/) requires later calls to use earlier results.
