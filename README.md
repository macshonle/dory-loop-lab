# Dory Loop Lab

**[Mac Sprint 04](reports/MAC-SPRINT-04.md)** · [Bindings and blocked requests](reports/HATEOAS-V2.md) · [Order-invariant joins](reports/LOGIC-INVARIANT.md) · [Verified PTC training pack](reports/PTC-PACK.md)

**[Mac Sprint 03](reports/MAC-SPRINT-03.md)** · [Autonomous scripts](reports/PTC-BASELINE.md) · [Contextual tools](reports/HATEOAS-AB.md) · [Graph traversal](reports/LOGIC-PTC.md)

**[Mac Sprint 02](reports/MAC-SPRINT-02.md)** · [S0 over 512 tokens](reports/S0-DECAY.md) · [Psychoscript harness](reports/PTC.md) · [Local store and edits](reports/STORE.md)

**[Mac Sprint 01](reports/MAC-SPRINT-01.md)** · [Pointer depth](reports/POINTERS.md) · [Training options](reports/RECIPES.md) · [32-step controls](reports/CONTROLS.md) · [Four-source stream](reports/MIX.md)

Can a token router make four passes through Dory's recurrent block more useful than a static low-rank update? This single-device PyTorch lab tests a frozen [NVIDIA Nemotron-Labs Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) with pass-specific and shared experts, plus four ways to change one feed-forward network.

**[Second technical review](reports/REVIEW-02.md)** · What do fresh experts add to Dory? The review compares online and ridge classifiers, checks how much the results depend on a single synthetic task and revisits the router’s first gradients. It closes with [four questions for reviewers](reports/REVIEW-02.md#which-test-would-change-your-mind).

**[External feedback](reports/EXTERNAL-REVIEW-02.md)** · The independent review covers controls, literature and the PyTorch implementation. The [team response](reports/RESPONSE-02.md) checks the ridge residuals, conditioning costs and published depth baseline.

**First result.** Static LoRA led the small Mac pilot on next-token loss. None of the routed updates clearly improved question answering. Most of their text gain came from the first few predictions. The useful next test measures what happens deeper into text at equal training budgets.

**Follow-up on BF16.** In [eight training windows](reports/STARTUP.md), the router received a task gradient after the first update. The first prediction then contributed an unusually large part of that signal. A matched check with a beginning-of-sequence token changed the pattern. The [standalone probe](reports/STARTUP.md#replicating-the-measurement) can check a new run without changing the training code or saving a model.

**[Mac A–D pilot](reports/ATTENTION.md).** Full-attention LoRA improved both FFN designs on held-out text. Static LoRA in both components led. Neither combination improved the 384-question score.

**[Fresh experts on the Mac](reports/TRANSFER.md).** Reusing either frozen attention adapter gave no accuracy advantage after 16 labeled examples. At 64 examples C's four-choice lead depended on how tied logits were resolved. A linear classifier on frozen features got 74/96 with every attention source, ahead of all three expert fits.

**[Explicit meta-training](reports/META.md).** Across four starting seeds and 384 held-out records, a linear classifier on jointly meta-trained attention averaged 68.88% with eight labels. Adding fresh experts at evaluation yielded 68.29%. Unchanged attention with the classifier scored 59.64%. The gain varied by task, with a decline on ranking.

**Review the study.** The [research brief](reports/REVIEW.md) explains what 631 million extra parameters could buy and where the pilot fell short. The [proposed tests](reports/PROTOCOL.md) separate factual recall, tool use and the value of extra passes. Suggestions for stronger controls, missed prior work and cheaper ways to disprove a claim are welcome.

[Mac attention pilot and Razer handoff](reports/ATTENTION.md) · [Mac evidence](reports/MAC.md) · [Window controls and 64k recipe](reports/BOUNDARY.md) · [Research plan](reports/PLAN.md) · [Laptop handoff for Codex](AGENTS.md) · [Training data](DATA.md) · [Question evaluation](QA.md) · [Sources and notices](THIRD_PARTY_NOTICES.md)

This port uses a native PyTorch forward pass with BF16 Dory weights. It supports CPU and a single CUDA device. The original Mac experiments used MLX and mostly mixed 6-bit weights. Treat new runs as a replication under changed numerics. The [RTX laptop pilot](reports/RTX.md) ran on native Windows 11 and measured how much of each gain came from the first prediction.

## Set up

Use Python 3.11 or 3.12 and run from this directory. Choose the commands for your shell.

Linux or WSL

```sh
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For CUDA, run `nvidia-smi` and install the compatible PyTorch wheel inside that environment using the [PyTorch selector](https://pytorch.org/get-started/locally/). Then run these commands. The tiny checks require no model, dataset or GPU. The tokenizer package is pinned to the interface tested with the model.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m looplab.train --tiny --mode static --steps 2 --checkpoint --out runs/test-static
python -m looplab.train --tiny --mode separate --steps 2 --checkpoint --out runs/test-separate
python -m looplab.compare runs/test-static runs/test-separate
```

The untrained fixture retains all 52 physical sites with narrower layers. Its output checks the software only. For fresh runs choose unused output directories.

## First GPU run

The [pinned NetProjects BF16 conversion](https://huggingface.co/netprojects/Nemotron-Labs-Dory2.0-4B-MLX-bf16/tree/af684721c4ab7e71eb63fb60b70146f2faae8aa5) uses about 7.67 GiB for model tensors alone. The [training memory estimates](reports/PLAN.md#what-can-fit-on-the-laptop) put rank-4 routed banks at 8.87 GiB including the base and AdamW training tensors, before activations. Read the [notices](THIRD_PARTY_NOTICES.md) before downloading. The fetcher downloads eight checksum-pinned files, including the license and notices. It skips upstream Python files. No MLX installation or remote model code is required.

```sh
python -m looplab.fetch
python -m looplab.probe
python -m looplab.data pilot --model checkpoints/dory --out data/pilot
python -m looplab.train --mode static --data data/pilot --steps 2 --valid-windows 2 --checkpoint --out runs/smoke
python -m looplab.train --mode static --data data/pilot --steps 3 --valid-windows 2 --checkpoint --out runs/smoke --resume
```

Use `python -m looplab.fetch --check` to verify local files offline. A nondefault checkpoint folder can be specified with `--out` when fetching and `--model` when using it. CUDA is the real-model default. Pass `--device cpu` explicitly for very slow CPU diagnostics. The probe compares last-token scores with MLX at one and four passes. Training requires **bitwise equality** to the native PyTorch logits at zero update and finite nonzero gradient norm.

### Optional fused CUDA checks

For the [batch-one GDP trainer](reports/RTX.md#gdp-validation-on-the-rtx), run `python -m looplab.check_gdp --steps 3 --bos` before a BOS experiment. Use the same `--bos` setting in `looplab.train` and `looplab.train_gdp`. Prepending BOS increases the input length to 65. Each window still scores 64 next-token targets and excludes BOS from router load statistics.

Compare saved fits with `python -m looplab.check_gdp --saved REFERENCE FUSED`. This checks each checkpoint against its own summary before excluding timing, throughput and peak memory from the cross-run comparison. The fused trainer records its source hashes. Use fresh output directories after changing the backend, or use the original revision to resume or compare older fused runs.

## Compare three fits

After checking time and VRAM, run serially. With batch one, 32 steps use all 2,048 training targets. All 20 validation rows are scored at the beginning and end.

```sh
python -m looplab.train --mode static --data data/pilot --steps 32 --checkpoint --out runs/static
python -m looplab.train --mode separate --data data/pilot --steps 32 --checkpoint --out runs/separate
python -m looplab.train --mode pool --data data/pilot --steps 32 --checkpoint --out runs/pool
python -m looplab.compare runs/static runs/separate runs/pool
```

To check whether improvements survive on the [384 original questions](QA.md), regenerate the test locally and compare adapted four-pass runs against the unmodified model at **each** pass budget. This can take considerably longer than training. The QA command uses full prefills and reads the candidate answer-letter logits. It does not generate programs or reasoning traces.

```sh
python -m pip install pyarrow
python -m looplab.questions --model checkpoints/dory --out data/qa --fetch
python -m looplab.qa --questions data/qa/questions.jsonl --runs runs/static runs/separate runs/pool --out runs/qa.json
```

## What changes

Every fit uses four passes. The seven multi-site methods target all ten recurrent FFNs. A bank always belongs to one physical FFN. A routed token selects two paths, each with its own squared-ReLU activation. The same selection drives both linear projections. No tokens are dropped.

| `--mode` | Banks per site | Experts per bank | Default rank | Decision |
|---|---:|---:|---:|---|
| `static` | 4 | 1 | 8 | One fixed update per visit |
| `separate` | 4 | 16 | 4 | Distinct router and bank per visit |
| `more` | 4 | 32 | 2 | More experts at similar storage |
| `shared` | 1 | 16 | 4 | Same router, fresh choices |
| `pass_router` | 1 | 16 | 4 | Same experts, four routers |
| `replay` | 1 | 16 | 4 | Reuse first-pass choices on new states |
| `pool` | 1 | 64 | 4 | Same stored parameter count as separate |

For single-site controls, choose `--site 14` or `39` for flanks, or any recurrent FFN (default 37). Its update is tied across visits. `rank` changes both matrices with low-rank factors, `sparse` changes five random paired channels per rank unit, and `hybrid` splits that parameter budget between the two. The default budget is 128. `dense` trains all coefficients in both matrices through full FP32 additive changes. AdamW decays the deltas. The original Mac full-matrix experiment instead decayed the weights themselves. Single-site methods reconstruct both effective matrices for a common forward calculation.

```sh
python -m looplab.train --mode rank --rank 128 --site 37 --match-rms --data data/pilot --steps 16 --checkpoint --out runs/r128
python -m looplab.train --mode sparse --rank 128 --site 37 --match-rms --data data/pilot --steps 16 --checkpoint --out runs/ch640
python -m looplab.compare runs/r128 runs/ch640
```

## Training and recovery

* The trainer uses one causal window per example. No implicit repeats or prompt template. Default AdamW settings are learning rate 0.0001 (dense 0.00001), betas 0.9 and 0.95, epsilon 1e−8, decay 0.1 and gradient norm cap 1. Routed training adds 0.01 times a load-balancing loss. FP32 trainables and optimizer states are retained for evaluation and resume. `--match-rms` sets a single-site learning rate once from the first clipped gradient, targeting an effective first change of RMS 0.00001 before rounding.
* `--checkpoint` recomputes blocks during backward to save memory. Omit it for `replay`, which shares a graph across visits. Large banks may exceed laptop VRAM. The pilot defaults are intentionally small. This implementation loops over sequence positions in the GDP recurrence and synchronizes for Python expert dispatch. Profile before projecting costs.
* Each run writes a local `summary.json` and replaces `last.pt` at `--eval-every` (default 100 steps) and at completion. The latter contains trainable updates, optimizer state and the summary. The base weights stay outside. Use only trusted local checkpoints. Reissue the same command with `--resume` and a larger **total** `--steps`. Resume checks the data manifest, settings, source hashes, PyTorch build and device type/name. Start new fits for changed machines or software.
* The comparison tool pairs rows and rejects mismatched data and budgets. It shows validation loss for all targets, the first four and later targets, with intervals covering row sampling only. Use `--json` for structured output. Timings include synchronized optimization steps and exclude validation and saving. Peak CUDA bytes are PyTorch allocations during training and evaluation. Reserve extra VRAM for libraries and other work.
* Before moving to longer streams, follow [DATA.md](DATA.md) and [the staged plan](reports/PLAN.md). The repository includes neither a billion-token dataset nor a distributed trainer.
