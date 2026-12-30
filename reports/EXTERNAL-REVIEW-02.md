# External Review 02: Response to *What do fresh experts add to Dory?*

**Scope.** Independent technical review of [REVIEW-02.md](REVIEW-02.md) (`dory-loop-lab-review-02.pdf`), the attention/GDP expansion proposal, and the implementation in `looplab/backbone.py` and `looplab/updates.py` on `mac/curve-v1` (commit `1b00d3f`).

## Executive Summary

The Page 4 diagnostics are a model example of empirical verification:

- **Router startup domination confirmed:** Step 1 task gradient into the router was identically zero, and on updates `2–8` the `0.01`-weighted balancing gradient was **`4.05×` to `57.04×` larger** than the task gradient in norm.
- **Reset / BOS gradient spike confirmed:** Prepending BOS cut the median ratio of position 0's router gradient norm to the other 63 positions combined from **`1.520` to `0.112`** (`13.6×` reduction).
- **Static still leads when those confounders remain:** On Mac BF16, `D` (`Static FFN + attention`, `11.80M`) beat `C` (`Routed FFN + attention`, `82.58M`) on **120 of 128 windows** (`0.01302 nats`, 95% CI `[0.01136, 0.01471]`).

At this point, the primary risk is spending compute on either (a) a low-diversity few-shot meta-training harness that cannot expose expert specialization, or (b) longer runs of `C` vs. `D` before fixing BOS/masking in training and removing the `4×–57×` balance-loss domination at startup.

## 1. One Claim to Challenge: "Meta-training improved the starting features"

Two measurements already in the brief undercut interpreting the 8-label jump (`59.64% → 68.88%`, `+9.24 pp`) as generally better starting features:

1. **Higher-sample regression:** At 64 labels, meta-trained attention (`78.78%`) trailed unchanged attention (`80.47%`, `-1.69 pp`).
2. **Task-family trade-off:** At 8 labels, `Color mapping` jumped `65.63% → 100.00%`, while `Ranking` dropped `39.58% → 30.21%` (`-9.37 pp`). Omitting color mapping reduced the meta-training gain from `+9.24 pp` to `+0.87 pp` and flipped the 8-vs-16 advantage from `+4.23` to `-2.00`.

**Mechanism.** Meta-training `P34` attention over 48 episodes of fixed-template `Key=Value` records learned a **template-aligned linear readout** that made literal slot values linearly separable at 4–8 shots while compressing away relational/order features needed for `Ranking` and higher-sample regimes.

Similarly, the `-0.59 pp` delta from adding fresh experts at `P35` does not rule out routed LoRA—the inner loop could not train them:

- **Feature reuse dominates by construction:** The setup reproduces **ANIL** (*Rapid Learning or Feature Reuse?*, Raghu et al., ICLR 2020, [arXiv:1909.09157](https://arxiv.org/abs/1909.09157)) paired with **R2-D2** (*Meta-Learning with Differentiable Closed-Form Solvers*, Bertinetto et al., ICLR 2019, [arXiv:1805.08136](https://arxiv.org/abs/1805.08136)), where outer-loop feature reuse accounts for virtually all gains and inner-loop body updates add little (matching the `+0.13 pp [-0.59, +0.98]` stop-gradient check).
- **In-sample ridge interpolation starves the inner gradient:** Fitting ridge to `8` examples in `d = 3,072` dimensions interpolates the 8 support points with near-zero residual. Combined with zero router task gradient on step 1 and only `16` top-2 assignments across `16` experts on step 2 (from the last prompt token only), there is almost no usable specialization signal.

## 2. Which Classifier Is the Right Control? (Page 3)

Use **closed-form Ridge on frozen features (`80.21%`)**—plus an **In-Context Learning (ICL)** baseline that places the same 8–64 examples in the prompt.

The `Online head` (`48.96%`) takes 1 AdamW step per label (1 epoch over 64 points in 3,072 dimensions) and is severely under-converged. Adding `80.61M` expert parameters (`64.06%`) mostly acts as an effective-LR / feature-norm booster on the two linearly trivial tasks (`28 of 29` net wins came from `Color mapping` and `Two flags`). An under-converged online head should not be the bar for justifying `80.61M` adapter parameters when a convex batch solve on frozen features reaches `80.21%` at zero backbone cost.

## 3. One Experiment to Cut, One Experiment to Add

### Cut
Pause further iterations of the **2-step meta-trained fresh-expert + fixed-template `Key=Value` classification harness** as a proxy for Dory's routed FFN question. It measures few-shot feature reuse on template-exploitable tasks rather than whether persistent routed experts improve Dory's 4-pass recurrence.

### Add (Highest-Leverage Next Run Before 1M Tokens)
Run one clean `64k` screen comparing `D` (`Static FFN + attention`, plus a storage-matched `r=64` static `rsLoRA` control) vs. `C` (`Routed FFN + attention`) **after applying three fixes**:

1. **Fix training inputs:** Prepend BOS (or mask positions `0–3`) during **training**, not only evaluation, eliminating the `1.520×` position-0 router gradient spike at the source (cf. StreamingLLM [arXiv:2309.17453](https://arxiv.org/abs/2309.17453); Gu et al., ICLR 2025, [arXiv:2410.10781](https://arxiv.org/abs/2410.10781)).
2. **Fix router startup & scaling in `looplab/updates.py`:**
   - Replace `0.01 * balance_penalty` with **aux-loss-free bias balancing** ([arXiv:2408.15664](https://arxiv.org/html/2408.15664v1); DeepSeek-V3 [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)) so load balancing never opposes task gradients.
   - Break zero-init expert symmetry (disjoint SVD slices per **Ortho-Hydra**, [arXiv:2605.03252](https://arxiv.org/html/2605.03252v1), or tiny orthogonal init) and add `rsLoRA` ($1/\sqrt{r}$, [arXiv:2312.03732](https://arxiv.org/abs/2312.03732)) + `LoRA+` ($\eta_B = \lambda \eta_A$, [arXiv:2402.12354](https://arxiv.org/abs/2402.12354)).
   - Log **Effective Sample Size (ESS)** ([ReMix, arXiv:2603.10160](https://arxiv.org/html/2603.10160v1)) and pairwise expert cosine similarity in `updates.py:stats()` to detect soft-routing collapse.
3. **Test on a heterogeneous mixture:** Run prose + math + code + tool traces alongside FineWeb-Edu. Token routing wins in the literature primarily by resolving multi-domain gradient interference; homogeneous prose at 64k tokens penalizes routed experts with an `8×` token-exposure tax without strong specialization pressure.

## 4. Direct Answers to Page 5 Questions (`01`–`04`)

1. **Public tasks beyond templates (`Q01`):**
   - For few-shot adaptation: **BIG-Bench Hard (BBH)** or **ConceptARC**, benchmarked against prompt ICL, **Context Tuning / CT-KV** ([OpenReview](https://openreview.net/pdf?id=vREbTuy408)), and **Test-Time Training (TTT) with LoRA** ([arXiv:2611.19700](https://arxiv.org/html/2611.19700v1)).
   - For Dory's actual *4-pass depth* question: **query-first 1D multi-hop pointer chains** from *Reversal Blocking* ([arXiv:2612.38583](https://arxiv.org/html/2612.38583v1), where frozen Dory-4B scales `11/50 → 26/50 → 44/50` from $K=1 \to 2 \to 4$) and **nested tool-calling** (`BFCL v3` / `NESTful`, [arXiv:2608.18171](https://arxiv.org/abs/2608.18171)).
2. **Can two updates expose specialization? (`Q02`):** No. If inner-loop adaptation is revisited later, **leave-one-out cross-fit the ridge support loss** first, run enough inner steps to clear router cold-start, and include both a **frozen random router** and a **single static LoRA** control.
3. **Which optimization matching criterion matters most? (`Q03`):** **Equal per-method LR search + `rsLoRA` ($1/\sqrt{r}$) scaling + a storage-matched static `rsLoRA` control.** Matching nominal active rank (`static r=8` vs. `16 × r=4`) hides an `8×` token-exposure deficit per expert and unscaled rank mismatch.
4. **Minimum evidence to advance from 64k → 1M (`Q04`):** On the BOS-fixed, bias-balanced **heterogeneous mixture**, advance routed LoRA only if it:
   - Beats tuned storage-matched static `rsLoRA` by **`≥ 0.01 nats`** on positions `5–64` across ≥ 2/3 seeds (or shows a *widening* advantage from 16k → 64k on at least one domain slice without degrading others),
   - Demonstrates non-collapsed routing (**`ESS > 1.3`** for top-2 and low pairwise $B_i, B_j$ cosine similarity), and
   - Preserves frozen Dory's $K=2$ and $K=4$ accuracy within a `≤ 1 pp` harm margin (using **Loop Dropout**, [arXiv:2609.34218](https://arxiv.org/abs/2609.34218), when training across depths to prevent late-loop LoRA bias).

## 5. Architectural Notes on Attention & GDP Expansion (`looplab/backbone.py`)

- **Attention LoRA parameter count verified:** Dory's 3 recurrent full-attention blocks (`P20`, `P27`, `P34`) use 3:1 GQA (`24` Q heads, `8` KV heads, `head_dim = 128`), so pass-specific rank-8 LoRA across 12 visits is indeed **`1,966,080`** parameters (`3.75 MiB` BF16).
- **Cheaper pass-specialization control already inside Dory:** Every recurrent block (`site > 14`) already has a pretrained pass-conditioned **rank-256** `_Conditioning` module (`down_proj`, `up_proj`, `adapter_gate`, plus FiLM `gamma_head`, `beta_head`, `gate_head`). Unfreezing just those existing conditioning heads is an even cheaper control than `D`.
- **Attention routing (E/F):** Alongside **BAM** ([arXiv:2408.08274](https://arxiv.org/abs/2408.08274)), see **SwitchHead** ([arXiv:2312.07987](https://arxiv.org/abs/2312.07987)) for KV-cache-preserving attention experts. Note that soft-routed linear LoRA on `Q`/`O` lacks per-expert nonlinearity and only touches 3 of 24 recurrent blocks.
- **GDP working-memory control before routing (G/H):** Rather than routing inside `_GDP`'s 7 projections and 3-step Householder loop first, test **`S0 Tuning`** ([arXiv:2604.01168](https://www.alphaxiv.org/abs/2604.01168))—learning only the initial matrix state $\alpha \cdot S_0^{(\ell)} \in \mathbb{R}^{96 \times 32 \times 64}$ across the 11 GDP blocks (`~2.16M` shared / `~8.65M` pass-specific) at **zero extra inference FLOPs**—plus static LoRA on GDP `q/k/v/out_proj`.
