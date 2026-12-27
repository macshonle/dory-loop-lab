# Milestone 2 · Opt-in training controls

The reference is `6e7734646082217baffb29ffd7cc02e16c49bf53`. The frozen [pointer baseline](POINTERS.md) used that tree. These tests exercise synthetic CPU fixtures only. They leave the hypothesis about learning rates and the Razer's late loss increase open.

## Configuration

| Option | Default | Effect |
| --- | --- | --- |
| `--schedule` | constant | Cosine decays from the peak to the minimum ratio at the final step. A single step uses the peak. |
| `--warmup-steps` | 0 | Use a linear ramp from 1/W to 1 over W steps. |
| `--min-lr-ratio` | 0 | Cosine floor as a fraction of peak. |
| `--schedule-steps` | Total steps for cosine | Fix this horizon on both commands to resume a partial cosine run. |
| `--bos` | Off | Prepend token 1 on training and validation. Discard its logit. Omit BOS from balancing and routing statistics. |
| `--mask-first N` | 0 | Skip N direct training losses while retaining the full input, routing and validation targets. |
| `--balance-mode` | loss | Original 0.01 auxiliary penalty, no penalty with `none`, or selection bias with `bias`. |
| `--bias-step` | 0.001 | Step size for the per-expert selection offsets. |
| `--rslora` | Off | Scale each LoRA projection change by the inverse square root of its rank. |
| `--lora-plus-ratio` | 1 | Multiply B factor rates by this ratio. A, routers and other parameters retain the base rate. |

[Loss-free balancing](https://arxiv.org/abs/2408.15664) uses biased top-two selection and the original logits for mixture weights. For each router, sum training assignments across its distinct decisions and add the bias step times sign(mean load minus expert load) after the optimizer step. A replay reuses the original choice. Biases persist in checkpoints. Validation and backward recomputation cannot advance them. [Rank stabilization](https://arxiv.org/abs/2312.03732) and [LoRA+](https://arxiv.org/abs/2402.12354) are independent experimental controls.

The summary keeps `targets` as original target slots. `processed_tokens` includes BOS and `supervised_targets` excludes masked losses. The comparator checks the evaluation history and flags unequal supervision. The QA loader restores scaling and routing state. Existing source checks apply. Use the original tree for old checkpoints. The accelerated CUDA path at `7acc510` has only been validated for 64 inputs. Use the reference path for BOS until 65-input parity is verified.

## Checks

```sh
git log -1 --format=%H -- looplab/train.py
python -m unittest discover -s tests -v
python -m looplab.train --tiny --mode shared --steps 4 --batch 2 --checkpoint --bos --mask-first 4 --balance-mode bias --bias-step 0.001 --schedule cosine --schedule-steps 4 --warmup-steps 2 --min-lr-ratio 0.2 --rslora --lora-plus-ratio 3 --out runs/sprint01-recipe-final
```

All 81 tests passed. Two default steps on all 11 modes matched the reference on trainable tensors, optimizer tensors, non-timing traces and validation. On the tiny network we checked bytewise zero-change logits under the same input history, including 65 inputs with 64 scored predictions. A four-step checkpointed run and a two-plus-two resume with bias, BOS, masking, scaling, asymmetric rates and cosine produced identical trained and optimizer states. These are numerical checks of the implementation.

The combined shared-bank example above processed 56 tokens, exposed 48 original target slots and supervised 16 predictions. The four base rates were 0.00005, 0.00010, 0.00006 and 0.00002. Each B rate was three times the base rate.

| Last training batch, mean across 40 visits | Value |
| --- | ---: |
| Effective support per token | 1.8566 |
| Experts with zero assignments per visit | 4.275 |
| Assignment entropy in nats | 2.3044 |
| Pairwise expert output cosine | 0.0127 |

These measurements describe the final training batch before its optimizer step. Effective support is the mean of 1 / (w₁² + w₂²) over tokens. Entropy uses frequencies of hard assignments. Each visit probes up to four common non-BOS inputs, spaced by ceil(N/4) from the first. For each expert, evaluate both low-rank projections and the intervening squared ReLU, then subtract the frozen branch output. Average cosine over unordered nonzero pairs on the same input. The value is null if no valid pairs exist. A dead expert here means unused on that visit and batch only.
