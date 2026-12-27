# Laptop follow-up · first predictions and the screened learning curve

These additions leave the original source files unchanged. The new scoring commands reuse completed runs. Keep the original inputs and training commands for comparisons already in progress. Finish current GPU work before scoring on the same device.

## What changed on the Mac

We took the 48 Cosmopedia rows 32–79 that were outside both the original training and validation samples. Using the saved mixed 6-bit Dory pilot with and without its BF16 updates, we compared the **same targets** under two histories. For tokens 33–64, retain all earlier document tokens or restart at token 32. All indices start at zero. Neither condition adds a special marker.

For all seven adapters, the gain on 33–36 was larger after restarting. For the 64-expert pool, the reset change minus the continued change was −0.5114 nats per target [−0.6104, −0.4151]. For static LoRA it was −0.4048 [−0.4880, −0.3235]. These are paired document bootstrap intervals adjusted across seven comparisons. Frozen loss was much lower with full context. The larger improvement on a restart still left the adapted model worse than the frozen model with the full prefix.

Looking at individual positions afterward, the first prediction accounted for **98.2%** of the pooled adapter's total loss reduction across the 32 predictions after restart, versus 65.5% for static LoRA. On the other 31 targets the changes were −0.0012 for pooled and −0.0298 for static. This is why we should track later positions separately.

### A one-token control

Prepend either Dory's beginning-of-sequence marker (BOS, ID 1), a token from a different document, or the true previous token. Keep the first scored target identical. Hold batch and input shapes fixed across all four conditions. The table shows mean loss on that one interior prediction in nats. Negative changes favor the trained update. The last three columns compare fitted models with the matching **mixed 6-bit** frozen model.

| Context before scoring | Frozen BF16 | Frozen 6-bit | Static Δ | Pooled 64 Δ | Separate 16 Δ |
|---|---:|---:|---:|---:|---:|
| Token 32 only | 12.237 | 12.946 | −1.754 | −2.067 | −1.828 |
| BOS, then token 32 | 6.077 | 6.041 | −0.028 | −0.010 | −0.014 |
| Unrelated token, then token 32 | 5.953 | 5.948 | −0.027 | −0.009 | −0.004 |
| True token 31, then token 32 | 4.281 | 4.274 | −0.015 | +0.003 | −0.005 |

The large first-prediction effect survives in the BF16 baseline. The BOS minus unrelated-token difference for frozen BF16 was +0.124 [−0.287, +0.523]. The reduction in the pooled adapter's advantage with BOS was 2.057 [1.773, 2.344] on mixed 6-bit. These follow-up intervals are unadjusted paired resamples of the 48 documents. Individual scores changed by up to 0.131 nat between execution shapes, so compare within the same shape. One seed, one source and a short pilot limit interpretation. Adding a token changes context and position together. No mechanism, required prompt format or general reasoning improvement follows from this.

## Score existing fits without retraining

Run from the original project root with the training environment. Use the exact data directory and source versions used for fitting. Choose fresh output names. The example assumes two completed pilot runs. Omit the debug limit to evaluate every validation window.

```sh
python -m looplab.boundary --data data/pilot --runs runs/static runs/separate --valid-windows 2 --out runs/boundary-debug.json
python -m looplab.boundary --data data/pilot --runs runs/static runs/separate runs/pool --out runs/boundary.json
```

This scores each run and frozen BF16 at four passes, twice per input. The ordinary case pads one token on the right. The BOS case adds ID 1 on the left. Both sides score the same targets and have the same tensor shape. Check first, 2–4, 5 onward and total. Positive interaction means that the fitted gain decreased when BOS was present. Keep the full original pilot score. Use this post hoc breakdown to decide whether to test BOS during training or masking the first prediction in the training loss. Do not silently change the old recipe.

## Build the development stream

This recipe uses the [FineWeb-Edu sample-10BT release](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT) from Hugging Face and the [four QA sources](../QA.md). Review [the FineWeb-Edu dataset card and attribution](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) before use. This is sampled educational web text. There is no assurance that it was absent from pretraining. The exclusions cover only the 384 questions. A future code or math test requires separate screening.

Build once in **a separate CPU environment**. With uv installed, the following works from the repository root with the checkpoint at its normal location. Only its tokenizer file is required. If using pip, create a separate Python 3.11 environment and install [requirements-curve.txt](../requirements-curve.txt) there. Avoid updating the training environment in place.

```sh
uv run --no-project --isolated --python 3.11 --with-requirements requirements-curve.txt python -m looplab.curve --out data/curve-v1
python -m looplab.curve --check --out data/curve-v1
```

The second command is offline and also runs in the ordinary training environment. The builder downloads and checks the five small QA sources, then streams a slice of FineWeb-Edu. The underlying reader may prefetch beyond the sample. On the Mac, Arrow sometimes hung on shutdown after producing correct arrays. This command isolates the reader. It waits for a success message after all files are closed, independently verifies the output and allows ten seconds for reader shutdown before stopping that child if necessary. The output folder is installed only after validation.

| Sample | Documents | Prediction targets | Actual openings | Interior windows |
|---|---:|---:|---:|---:|
| First 64k | 1,000 | 64,000 | 122 | 878 |
| Complete training | 15,625 | 1,000,000 | 2,007 | 13,618 |
| Validation | 128 | 8,192 | 12 | 116 |

* Keep the original split, sample seed 71, shuffled reader and token offset rules from [DATA.md](../DATA.md). Each example contains 65 Dory tokens and predicts the last 64. The first 1,000 rows are a strict prefix of the larger series.
* For this new version only, require at least five normalized words in a stand-alone benchmark fragment. Join shorter stems with their choices. The original exclusion file contained five single-word prompts. Matching bare words would have rejected 11 of 100 Cosmopedia rows in a retrospective check. This did not affect the original pilot.
* Oversample 128 training rows. Require no contiguous eight-token span shared between training and validation, and no contiguous 13-token span shared with the tokenized QA prompts. Preserve validation. Skip conflicting training rows, retaining the next eligible one in order. This replaced 24 training candidates, including a 40-token overlap that document and URL deduplication missed. This cannot exclude paraphrases or all near duplicates.
* [Pinned checksums](../looplab/curve.py) verify ordered token bytes and per-row provenance including document fingerprints and offsets, independent of JSON formatting and platform metadata. Keep the very same manifest across fits, since resume and comparison use that local file's hash. No corpus, arrays, benchmark examples or adapter checkpoints are distributed here.

## Evaluate the curve

Use the 64k stage from [the handoff](../AGENTS.md) with `--data data/curve-v1`, batch one and 1,000 updates. Compare the same windows and seeds. Keep full validation and save results before resuming finalists to 15,625 total steps. The following example reuses saved summary files and requires no GPU.

```sh
python -m looplab.positions --data data/curve-v1 runs/curve-static-421 runs/curve-separate-421 runs/curve-pool-421
```

This groups scores by actual document opening versus interior start. It pairs whole rows for uncertainty within each group. The opening group has only 12 rows. Treat the interaction as exploratory. Report **positions 5–64** along with all positions, onset behavior, QA flips and cost before any scaling decision. Retain a fresh source for confirmation.
