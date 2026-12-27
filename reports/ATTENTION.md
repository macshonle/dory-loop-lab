# Mac attention pilot and Razer handoff

[Eight designs and priorities](PLAN.md#where-should-the-experts-go) · [BF16 startup gradients](STARTUP.md) · [Razer reference](RTX.md) · [Training controls](PROTOCOL.md#before-extending-a-recipe)

## What the Razer can use now

The Mac is testing whether adding static LoRA to full attention changes the relative performance of routed and static FFNs. The Razer can continue optimizing the GDP recurrence independently. These experiments make no changes to the reference PyTorch training path. They use the same pinned BF16 model and first 32 curve-v1 training windows. Compare effects within each platform because the numerical kernels and random generators differ.

For an active Windows worktree, read this branch without switching branches or merging into a performance experiment.

```powershell
git fetch origin
git show origin/mac/curve-v1:reports/ATTENTION.md
git show origin/mac/curve-v1:reports/STARTUP.md
git show origin/mac/curve-v1:reports/PLAN.md
```

If the recurrence changes, check full-model outputs, gradients and a short fit against the reference. Include the [startup diagnostic](STARTUP.md#replicating-the-measurement) if useful. Verify the size of the first prediction's gradient on routers separately from the rest of the trainable tensors. Measure the weighted balancing gradient separately from next-token loss.

## Initial Mac checks

C and D are first in the queue. Both reproduced their zero-update reference logits exactly on the first training window, under both inference and differentiable recurrence. All 48 new attention output factors received nonzero gradients in each fit on step one. C and D each finished 32 steps and reproduced their end-of-fit logits after reload. Training took 73.1 s for C and 51.0 s for D, with measured MLX peaks of 10.58 and 9.47 GiB. Matched A and B controls, validation under two histories and forced-choice transfer are next. These checks establish that the interventions run. A quality comparison is pending.

## Design

Use full BF16 Dory 2.0 4B in MLX at four passes. Keep the dense backbone, loop conditioning and all eleven recurrent GDP blocks frozen. A and D use static rank-8 FFN updates. B and C use per-visit banks of 16 rank-4 FFN experts with learned top-two routing. C and D add static rank-8 query, key, value and output updates independently at P20, P27 and P34 on every pass. Store and evaluate FP32 adapters. The local MLX harness and fitted weights stay on the Mac.

Each fit uses seed 421, one 64-target window per update, no BOS at training, unit LoRA gain, AdamW at 0.0001 with betas (0.9, 0.95), epsilon 1e−8, decay 0.1 and global norm clipping at one. Routed fits add 0.01 times the balancing penalty. Each model sees 2,048 targets. The primary endpoint is mean loss on predictions 5–64 of 128 reused validation windows, with whole windows paired across arms. This is a one-seed development pilot.
