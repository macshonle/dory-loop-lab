# What reaches Dory's router on the first few updates?

[Research brief](REVIEW.md) · [Revised protocol](PROTOCOL.md) · [Earlier reset tests](BOUNDARY.md) · [PyTorch diagnostic](../looplab/startup.py)

A reviewer raised two testable concerns. Can the router learn if all the experts initially produce identical outputs? Does the unusually difficult prediction at the start of a window dominate learning? We measured the gradients directly on the Mac.

**The router received a task signal after one update. The signal was small compared with the balancing gradient and unusually sensitive to the first prediction.** Adding a beginning-of-sequence marker (BOS) sharply reduced that sensitivity in a paired check. The evidence covers the beginning of training on one configuration. It tells us which comparisons to do next.

## Eight successive updates

We used native BF16 Dory 2.0 4B in MLX at four passes. Each recurrent FFN had separate banks of 16 rank-4 experts per pass, with two selected per token. Seed 421, FP32 trainable weights, batch one, first eight [curve-v1 training windows](BOUNDARY.md#build-the-development-stream) in order. Each provided 64 targets. The zero-based document offsets were 28, 988, 53, 0, 0, 208, 167 and 100. No validation or QA examples were used.

The actual step used mean negative log likelihood (NLL) plus 0.01 times the balancing loss, global gradient clipping at 1 and AdamW with learning rate 0.0001, betas (0.9, 0.95), epsilon 1e−8 and decay 0.1. We also differentiated each loss component separately **before** updating. All norms below are Euclidean norms across the indicated tensors before clipping or optimizer rescaling.

| Step | Router task norm | Router balance norm including 0.01 | First / rest, routers | First / rest, all trainables |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0.02452 | undefined | 0.314 |
| 2 | 0.000410 | 0.02336 | 1.51 | 0.161 |
| 3 | 0.001414 | 0.02232 | 4.76 | 0.250 |
| 4 | 0.003546 | 0.02295 | 8.02 | 0.247 |
| 5 | 0.002259 | 0.01807 | 2.52 | 0.107 |
| 6 | 0.002936 | 0.01697 | 5.75 | 0.209 |
| 7 | 0.003372 | 0.01815 | 3.94 | 0.097 |
| 8 | 0.004166 | 0.01689 | 4.16 | 0.166 |

For “first / rest” we divide the norm of the gradient from prediction 1 by the norm of the **summed** gradient from predictions 2–64. Both loss contributions have denominator 64. This retains the actual per-position weighting. BF16 rounding can introduce small differences when differentiating terms separately. Vectors can reinforce or cancel, so the ratios are not fractions of an update.

* At initialization the zero B factors give identical expert outputs. Changing the mixture has zero first-order task effect. The up and down B factors already received task gradients with norms 0.1182 and 0.0513. Random A factors and different assignments allow experts to diverge. The zero router gradient lasted one backward pass in this run.
* On steps 2–8, the weighted balancing gradient on routers was **4.05–57.04 times** the task gradient, median 6.47. Its relative size varied by step and by example. The two vectors might align or oppose one another. Large magnitude alone cannot establish harmful interference.
* On those seven steps, the first target's task gradient exceeded that from the remaining 63 combined on the routers every time, median ratio **4.16**. Across all trainable tensors the first target was smaller every time, median ratio **0.19** over all eight steps. A large token loss by itself cannot tell us which weights it affects.

## Matched histories at fixed weights

We repeated just the first update and held that parameter setting fixed for windows 2–8. Both conditions used 65 input positions and identical targets. The original history had a trailing pad after the last scored position. The other had BOS (ID 1) on the left. We ignored the extra logit in each case. Only task gradients were measured here.

| Metric over seven paired training windows | Original | With BOS |
|---|---:|---:|
| Mean loss on prediction 1, nats | 13.866 | 7.473 |
| Mean loss per target on predictions 2–64, nats | 3.167 | 3.182 |
| Median first / rest task gradient norm on routers | 1.520 | 0.112 |
| Windows where first exceeded rest on routers | 5 of 7 | 0 of 7 |

The first prediction's router gradient was smaller with BOS in all seven pairs. The median **within-window** original-to-BOS norm ratio was 20.6. The remaining predictions had slightly higher mean loss with BOS. This fixed-weight comparison differs from the eight-step trajectory above because the weights no longer evolve and the input length changes.

This is an exploratory diagnostic on training rows, with one initialization and no comparison of completed fits. It does not show that training with BOS improves validation scores or that an attention sink caused the effect. A preceding token also changes position and the state of Dory's recurrent and convolutional layers. [StreamingLLM](https://arxiv.org/abs/2309.17453), [Gu et al.](https://arxiv.org/abs/2410.10781) and [Barbero et al.](https://arxiv.org/abs/2504.02732) motivate measuring attention directly. A causal account would also need interventions on the proposed mechanism.

## Replicating the measurement

The following PyTorch commands use the [existing environment](../README.md) and never save weights or modify a fit. The first uses random synthetic data and a tiny random backbone. The others use the verified development stream and BF16 checkpoint on a CUDA device. They are proposed replications. MLX and PyTorch use different random generators and kernels, so exact norms will differ.

```sh
python -m looplab.startup --tiny --steps 2
python -m looplab.startup --data data/curve-v1 --checkpoint --steps 8
python -m looplab.startup --data data/curve-v1 --checkpoint --steps 8 --pairs
```

The default is separate banks, rank 4, seed 421. With `--pairs`, eight rows mean one update and seven paired probes. For a separate trajectory without the penalty use `--balance 0`. The diagnostic runs multiple backward passes per example. Its speed is unsuitable for estimating training throughput.

JSON lines report aggregate measurements. The `first` and `rest` losses sum to the mean task loss. Multiply by 64 and 64/63 respectively to recover the two per-target means for this sample. The router's effective support is `1 / (w₁² + w₂²)` for the two selected weights. It ranges from one dominant path to two equally weighted paths. The portable probe reports its mean and fraction below 1.1 across all token visits for each step. [ReMix](https://arxiv.org/pdf/2603.10160#page=4) motivates inspecting the distribution. The MLX check above did not measure support.

## Decision

Keep the original fixed recipe as a reference. Compare BOS and masking the first target during **training** before extending that recipe. Test balancing off and on with the same initialization and training rows. Evaluate later targets, actual expert utilization, and task retention. The [protocol](PROTOCOL.md#1-does-routing-help-beyond-the-first-few-tokens) describes how those checks affect the larger study.
