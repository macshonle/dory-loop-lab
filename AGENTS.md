# Handoff to the laptop session

**Review 02 is available on `mac/curve-v1`.** The [full external note](reports/EXTERNAL-REVIEW-02.md) includes literature pointers and comments on `looplab/backbone.py` and `looplab/updates.py`. Our [follow-up](reports/RESPONSE-02.md) checks the ridge and parameter claims and separates proposed experiments from completed work. Read both from the remote branch without interrupting an active performance run.

The research question is whether four passes of Dory benefit from token routing compared with static updates, and if they prevent losses on questions that fewer passes answer correctly. Read [the Mac measurements](reports/MAC.md) and [the decision criteria](reports/PLAN.md) before interpreting new scores.

## First session

1. Inspect `git status --short`, `git rev-parse HEAD`, disk space, `nvidia-smi`, driver, power constraints and available memory. Record the actual GPU model and VRAM. A laptop and desktop GPU with similar names can have different limits. Use one GPU and one fit at a time. No cloud services or paid compute are needed.
2. Follow [README.md](README.md) for a fresh environment, a CUDA wheel and the offline tests. Log PyTorch, CUDA, tokenizer and driver versions. Record `python -m pip freeze` locally under `runs/`. Use the pinned BF16 files with the built-in PyTorch port. Fetch the exact pilot and QA content using [DATA.md](DATA.md) and [QA.md](QA.md). Check hashes and run `python -m looplab.probe`. If it fails, investigate before fitting. The top pair swapped order at one pass on the Mac.
3. Run the two-step static smoke and one-step extension in the README. Confirm finite nonzero gradients, exact zero-update parity, reload and a changed validation readout. Then test `separate` and `pool` on two steps each, again with `--valid-windows 2 --checkpoint` and fresh output folders. Report elapsed time including evaluation and peak VRAM. The trainer records optimization throughput and peak allocated bytes. Check `nvidia-smi` for device overhead.
4. If feasible, run the full **32-step** static, separate and pool comparison with all 20 validation rows, plus shared if time permits. Use seed 421, batch one and the same source tree. Keep the smoke outputs separate. The QA score command can compare all completed fits in a single run. If time or VRAM is tight, estimate cost with `--per-task 2 --out runs/qa-timing.json` first and keep any such estimates separate from full results. Compare K1–K4 frozen and K4 adapted. Never count a visit inside K4 as the K2 baseline.
5. In a separate 16-step comparison, test P37 rank 128 vs sparse 640 channels vs hybrid with `--rank 128 --match-rms`, then dense if memory permits. Use seeds 421 and 422 for partial updates. Retain a P14/P16/P37/P39 placement study for the next pass. Use the same tokenizer and starting precision in every comparison. The portable dense update applies decay to deltas and starts from all-BF16 Dory, so use its own frozen baseline.
6. Summarize gains on all positions and positions 5 onward, corrections and losses against K2 and K4, steps/s, targets/s, elapsed and peak memory. Explicitly separate CPU fixture results from real weights. Save a short report of aggregate measurements, the commit, command lines and limitations under `reports/`. Keep private paths, personal identifiers, credentials, raw data, predictions, arrays, environments and weights out of commits.

## Longer series

The initial practical budget is 64,000 targets in a nested one-million-target stream. Build the stream once with varied offsets and benchmark exclusions. Freeze the input and preserve its manifest. For a budget of 64,000 with 64-target windows and batch one, a representative command is

```sh
python -m looplab.train --mode static --data data/curve --steps 1000 --eval-every 250 --checkpoint --seed 421 --out runs/curve-static-421
```

Repeat for separate, pool and shared with the same stream. Compare equal-length runs. Repeat the screen for seeds 422 and 423. Archive the summaries locally before extending finalists to 15,625 total updates with `--resume`. The trainer overwrites the latest state and keeps aggregate validation curves. Reuse the validation set only for development. Hold out independent source material for confirmation.

If performance is dominated by the Python recurrence or per-expert dispatch, profile those two paths separately. Validate any optimization on tiny outputs, gradients and a short BF16 fit against the original code. Preserve the reference implementation. New numerical paths require a fresh matched series. If a full-sized test fails, report the exact failure and highest successful configuration.

This repository does not contain a distributed trainer, model files or a cleared billion-token corpus. Report the evidence and cost estimate before proposing a rental.
