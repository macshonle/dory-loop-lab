# Dory next-token data

For the heterogeneous comparison, [build mix-v1](reports/MIX.md) after preparing the [pinned curve-v1 stream](reports/RTX.md). The two streams share the 65-token window format. Use all 512 validation windows on mix-v1 to obtain 128 per field.

Prepare each stream once and share the exact same arrays across all arms and training seeds. Run the commands from the repository root after obtaining the checkpoint. Only its `tokenizer.json` is needed here. The [checkpoint manifest](looplab/checkpoint.json) pins the tokenizer shared by the BF16 and 6-bit Mac runs.

## Reproduce the Mac pilot

```sh
python -m looplab.data pilot --model checkpoints/dory --out data/pilot
```

This fetches the [first 100 training records](https://datasets-server.huggingface.co/rows?dataset=HuggingFaceTB%2Fcosmopedia-100k&config=default&split=train&offset=0&length=100) of [Cosmopedia-100k](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia-100k). To replay offline, append `--rows data/cosmopedia-rows.json` pointing to the saved JSON response. Its original SHA-256 was `77852720a340d8b035292429d1ec4d484c1142756e748418e99f82a3278373bb`. The endpoint is live. The command pins the ordered row numbers, all 100 texts and both token arrays by content, tolerating changes in HTTP response formatting.

| Split | Zero-based rows, inclusive | Array shape | Prediction targets |
| --- | --- | --- | ---: |
| Train | 0–31 | 32 × 65 | 2,048 |
| Validation | 80–99 | 20 × 65 | 1,280 |

Every row starts at the document opening. Use this tiny pilot to check the implementation. Gains on openings can disappear deeper into documents.

## Build a nested learning curve

For the [proposed 64k comparison](reports/PROTOCOL.md#1-does-routing-help-beyond-the-first-few-tokens), use the [verified curve-v1 recipe](reports/BOUNDARY.md#build-the-development-stream) and `data/curve-v1`. It adds overlap checks and pins the resulting sample. The general builder below produces a different stream. Keep the same inputs when extending earlier fits.

For local data, use UTF-8 JSON Lines with one document per line. Each object needs a string field `text` and may include a string `url`. Repeat `--jsonl` for multiple files, in the desired order. Pre-mix local sources before the run. The sampler reads them sequentially.

```sh
python -m looplab.data build --model checkpoints/dory --out data/curve --jsonl data/documents.jsonl --exclude data/benchmarks.jsonl --length 64 --train-targets 1000000 --valid-targets 8192 --seed 71
```

For an optional public stream, install the extra dependency and use `--fineweb` in place of the local input files. The command below uses the 384-question [QA exclusions](QA.md). Repeat `--exclude` with any other held-out tasks. This is a candidate development stream. The pinned metadata identified 14 shards during the Mac checks. The initial test of this general builder used mocked records. The separate curve-v1 check streamed real records.

```sh
python -m pip install "datasets>=3"
python -m looplab.data build --model checkpoints/dory --out data/curve --fineweb --exclude data/qa/exclude.jsonl --length 64 --train-targets 1000000 --valid-targets 8192 --seed 71
```

The [FineWeb-Edu sample-10BT snapshot](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT) uses one reader and an approximate shuffle with a 4,096-document buffer. Streaming can fetch extra records and cache metadata. The manifest records the Hub's advertised shard hashes, library versions and actual output hashes. It only reads enough of the stream to fill both quotas. Review the [dataset card and terms](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) before use.

* To screen against benchmarks, prepare one `{"text":"..."}` record per prompt, passage, substantive choice or reference solution. Repeat `--exclude` for additional files. Every matching contiguous 13-word span rejects the entire source document. Shorter exclusion records must match in full within it. Omit bare answer letters and common one-word labels to avoid excessive filtering. Matching uses Unicode NFKC, case folding and word boundaries. Omitting `--exclude` disables benchmark screening.
* Keep the first instance of each normalized document and each usable URL key. Text comparison folds case and whitespace after NFKC normalization. URL comparison uses hostname and path, ignoring `www.`, trailing slash, query, fragment and scheme. Exact duplicate token windows are excluded across both splits. The first 64 bits of the normalized text SHA-256 assign about 1 in 32 documents to validation, independent of the sampling seed. Allow enough input for this smaller split.
* Draw one independent window per eligible document. One eighth of draws force the true opening, with remaining offsets sampled across the entire valid range, including zero. The manifest lists each accepted row in array order, its zero-based source index, one-based line or shuffled stream position, text digest, original token count and zero-based token offset. Separate opening and interior results using the offset. Also evaluate positions after a fixed warm-up.
* Budgets count prediction targets. Each must be a positive multiple of the length. At length 64 the first 1,000 training rows give 64,000 targets and all 15,625 give one million. Use the same 128 validation rows at both budgets. Keep the source order, length, data seed, software and exclusions fixed. If an input runs out, the command fails before writing any arrays.

## Output and limits

Use a new or empty output directory. Each of `train.npy` and `valid.npy` contains little-endian int32 IDs in shape `[windows, length + 1]` with no pickle, chat template, padding or added special tokens. Predict columns 1 onward from all but the final column and reset state between rows. Compare the split hashes in `manifest.json` before comparing runs. The token files can be decoded back into text. Keep them, raw sources, benchmark records and local manifests out of version control.

The builder keeps arrays, accepted-row metadata, duplicate keys and exclusion spans in memory. Its intended scale is the laptop learning curve. A billion-target run would need sharded output and a larger deduplication pipeline. These checks cannot identify all near duplicates, paraphrases, personal data, or prior model exposure. Inspect sources separately and reserve an independent test set before drawing conclusions about transfer.
