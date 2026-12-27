# Mac attention pilot and Razer handoff

[Eight designs and priorities](PLAN.md#where-should-the-experts-go) · [BF16 startup gradients](STARTUP.md) · [Razer reference](RTX.md) · [Training controls](PROTOCOL.md#before-extending-a-recipe) · [Learning to learn](ADAPTATION.md)

## What the Razer can use now

The Mac has trained A through D to test whether adding static LoRA to full attention changes the relative performance of routed and static FFNs. The Razer can continue optimizing the GDP recurrence independently. These experiments make no changes to the reference PyTorch training path. They use the same pinned BF16 model and first 32 curve-v1 training windows. Compare effects within each platform because the numerical kernels and random generators differ.

For an active Windows worktree, read this branch without switching branches or merging into a performance experiment.

```powershell
git fetch origin
git show origin/mac/curve-v1:reports/ATTENTION.md
git show origin/mac/curve-v1:reports/STARTUP.md
git show origin/mac/curve-v1:reports/PLAN.md
```

If the recurrence changes, check full-model outputs, gradients and a short fit against the reference. Include the [startup diagnostic](STARTUP.md#replicating-the-measurement) if useful. Verify the size of the first prediction's gradient on routers separately from the rest of the trainable tensors. Measure the weighted balancing gradient separately from next-token loss.

## Initial C versus D results

On predictions 5–64 of 128 matched windows, the model with static updates in both components (D) beat the model with routed FFNs and static attention (C) on 120 windows. Frozen loss was 3.15029 nats per target. C reduced it by 0.01478 and D by 0.02780. D led by 0.01302 nats. With BOS at scoring, D led by 0.01430 on average and won 123 windows. This is a comparison of two complete designs at the same number of training targets. The paired control comparisons and downstream QA results will follow.

[The saved attention components](ADAPTATION.md#what-the-first-fits-can-tell-us) were closely aligned across the two fits. The next transfer study asks whether this helps new FFNs adapt to new tasks. The current pilot measured joint fitting only.

## Initial Mac checks

All four arms reproduced their zero-update reference logits exactly on the first training window, under both inference and differentiable recurrence. In C and D, the zero-initialized B factors for all 48 attention projections received nonzero gradients on step one. All four completed 32 updates and reproduced their end-of-fit logits after reloading the saved parameters.

## Design

Use full BF16 Dory 2.0 4B in MLX at four passes. Keep the dense backbone, loop conditioning and all eleven recurrent GDP blocks frozen. A and D use static rank-8 FFN updates. B and C use per-visit banks of 16 rank-4 FFN experts with learned top-two routing. C and D add static rank-8 query, key, value and output updates independently at P20, P27 and P34 on every pass. Store and evaluate FP32 adapters. The local MLX harness and fitted weights stay on the Mac.

Each fit uses seed 421, one 64-target window per update, no BOS at training, unit LoRA gain, AdamW at 0.0001 with betas (0.9, 0.95), epsilon 1e−8, decay 0.1 and global norm clipping at one. Routed fits add 0.01 times the balancing penalty. Each model sees 2,048 targets. The primary endpoint is mean loss on predictions 5–64 of 128 reused validation windows, with whole windows paired across arms. This is a one-seed development pilot.
