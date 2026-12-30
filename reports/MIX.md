# Milestone 4 · The mix-v1 development stream

The CPU builder produced identical arrays and manifests on two builds. The PyTorch training loader accepted both shapes. The first 1,000 rows form the 64,000-target screen. The longer stream is data preparation only. No model was trained on either budget here.

## Composition

| Field | First 64k windows | Full training windows | Distinct training sources | Validation windows | Distinct validation sources |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose | 250 | 3,907 | 3,907 | 128 | 128 |
| Math | 250 | 3,906 | 3,906 | 128 | 128 |
| Code | 250 | 3,906 | 57 | 128 | 32 |
| Tool use | 250 | 3,906 | 3,906 | 128 | 128 |

Each input is a contiguous 65-token window with 64 next-token targets and no added special tokens. Training and validation cycle through the fields in the order shown. Validation has 32,768 targets. Use all 512 windows and group rows by index modulo four for per-field reporting. Training takes the leading windows in order. Fixed cycling also fixes each field's position within every four updates. This is a repeated-measures design across arms. A later replication can rotate the order. Resample files for code uncertainty since four validation windows come from each file.

## Source selection and rights

The [builder](../looplab/mix.py) pins all URLs, licenses and SHA-256 values. All sources remain local. The manifest records source row or filename, group hash and token offset. Use the source materials under their respective terms and retain their notices. The repository distributes neither the source datasets nor the transformed arrays.

* [Salesforce WikiText-103 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1) by Merity et al. draws on Wikipedia contributors' articles. The [card](https://huggingface.co/datasets/Salesforce/wikitext) lists CC BY-SA 3.0 and GFDL. Use the first training shard, group by top-level heading and take one substantial paragraph per article.
* [GSM8K](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) by Cobbe et al. uses the [MIT license](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/LICENSE), © 2021 OpenAI. Only the training split provides examples. Join question and worked answer, omit calculator tags and retain the answer marker. Test data is for exclusion only. Any later GSM8K assessment must disclose task-family exposure.
* [CPython 3.13.5](https://www.python.org/downloads/release/python-3135/) standard library by Python contributors, [PSF-2.0](https://www.python.org/ftp/python/3.13.5/Python-3.13.5.tar.xz.spdx.json). Preserve the archive [license](https://github.com/python/cpython/blob/v3.13.5/LICENSE). Read a conservative subset of top-level Lib modules as text and sample nonoverlapping windows. Reserve entire files before sampling. No code is executed.
* [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE/tree/6bda777c88d21e5a204703c1ee45597a8fa4f734) by Liu et al., Apache-2.0. Omit repetitive system templates and keep role-tagged dialogues whose first assistant turn begins with a bracket. Responses are [simulated](https://arxiv.org/abs/2409.00920). The sampler intersects the first bracketed span with at least eight tokens, or all of a shorter span. It considers up to three offsets for training and keeps at most one per dialogue. A window may capture only a fragment of a call. Loss on this slice measures text prediction. Tool execution requires a separate evaluation.

## Exclusions and verification

The split key for non-code records hashes the normalized title, math question or complete dialogue. One in 24 hash buckets supplies validation candidates. Seed 421 determines offsets and an independent hash ordering before truncation. Validation is fixed first across all four fields. Every accepted training window is disjoint from every validation window at eight consecutive tokens, including cross-field comparisons. Exact duplicate windows and shared document keys are forbidden. The screen rejected 125 prose, 146 math, 94 code and 5,023 tool candidate windows for validation overlap before filling the quotas.

Both splits exclude any 13-token span from the 384 pinned QA prompts, all 100 pointer prompts including demonstrations and the GSM8K test questions with cleaned solutions. The screen indexed 256,502 distinct spans and rejected 113 math candidates. It also removed one duplicate prose window and two duplicate tool windows. Screening against the opposite split of curve-v1 removed a further 36 prose, nine math and 11 tool candidates. These are candidate counts before selecting final rows. Rechecking both splits found zero violations. These are exact token checks on retained windows. Paraphrases, short fragments, repeated templates within a split and possible pretraining exposure remain possible.

| Artifact | SHA-256 |
| --- | --- |
| Prefix token bytes | `67cd8dfbe9abc27150b1ec1c6ade2cd37b51926abb15402f00048ba0880eabf7` |
| Train token bytes | `5c1b931c1d40743df7453d5bb4ada97a28a2f7021d2a412091c2bb3d5e84004f` |
| Validation token bytes | `f52e5dc976c4a9c3a2a585c98f931db02f1da31abe1229ed1c917547c45e1dbd` |
| Manifest | `931cc8506d25149291acee3bed08db61bdcde428946ee4889518e371c3e73bb7` |
| 13-token exclusion index | `fa3c592f7596e4c23ff2d45ee7579205cbc6cf30c202e9c96da3f8af5a936b57` |

## Rebuild on the Razer

Use the pinned Dory tokenizer, [QA panel](../QA.md) and existing [curve-v1](../looplab/curve.py) arrays to protect both directions of cross-stream evaluation. If missing, build curve-v1 with the [data instructions](RTX.md) and the QA panel with the first command below. Skip the first command if the panel exists. The next command downloads missing pinned inputs into the ignored cache. On the Mac we supplied the six verified files under `data/mix-inputs`, substituted `../dory2/bf16` for the checkpoint directory and added `--offline`. We repeated the build with `--out data/mix-rebuild` and compared the three files byte by byte. Offline verification needs only the resulting manifest and arrays. It rechecks the pinned content, split, sources and train versus validation spans. Rebuild to regenerate the benchmark screen.

```sh
uv run --no-project --isolated --python 3.11 --with-requirements requirements-curve.txt python -B -m looplab.questions --model checkpoints/dory --out data/qa --fetch
uv run --no-project --isolated --python 3.11 --with-requirements requirements-curve.txt python -B -m looplab.mix --model checkpoints/dory
uv run --no-project --isolated --python 3.11 --with-requirements requirements-curve.txt python -B -m looplab.mix --check
uv run --no-project --isolated --python 3.11 --with-requirements requirements-curve.txt python -B -m unittest tests.test_mix -v
```

## Sprint provenance

| Record | Git commit |
| --- | --- |
| Sprint instructions | `9debec3fea9d0dbea9f1c71955eb0825e724673d` |
| [Frozen panel](POINTERS.md) | `6e7734646082217baffb29ffd7cc02e16c49bf53` |
| [Recipe controls](RECIPES.md) | `acfa8c92745a3c6251d6152b570d65633321c224` |
| [BF16 experiments](CONTROLS.md) | `bca8c2404d738155bc445994c696f99fc9ffadec` |

Recover the stream commit with `git log -1 --diff-filter=A --format=%H -- looplab/mix.py`. The isolated milestone tree passed 92 CPU tests, with four Metal checks run separately in Milestone 3. The full builds and a separate sliding-window scan checked all four train/validation combinations between the two real data streams. All four had zero shared eight-token spans.
