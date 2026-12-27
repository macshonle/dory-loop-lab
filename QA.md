# Reproduce the 384-question transfer check

Run from the repository root after fetching the checkpoint. The tokenizer alone is sufficient to prepare questions. The downloader checks all five public files against SHA-256 digests before parsing. No remote dataset code is executed.

```sh
python -m pip install pyarrow
python -m looplab.questions --model checkpoints/dory --out data/qa --fetch
```

For offline replay with the original Atlas sample, the command below requires only the normal project dependencies. Choose one preparation route and use a new or empty output directory.

```sh
python -m looplab.questions --model checkpoints/dory --out data/qa --items data/items.jsonl
```

Both routes check the normalized items against SHA-256 `fa35d87fd58f58f56bc111a6adc8aaab504e861de7de2eb4319ee45de528a2c7`. The exact tokenized `questions.jsonl` must match `98fdc5b720ee4d507d1304b11bbb057f560c52cee4d5a902cf76371f5994d44e`. Keep its `manifest.json` alongside it. For a training corpus, pass `--exclude data/qa/exclude.jsonl` to [the data builder](DATA.md). That file contains the selected questions, separate BoolQ passages and choices of at least five words. Short choices are omitted because matching common terms would reject unrelated text. This filter only covers the sampled items and cannot measure pretraining exposure.

Score frozen pass budgets 1–4 with the command below. Append `--runs` followed by one or more trained K4 run directories to compare adapters on the same items.

```sh
python -m looplab.qa --questions data/qa/questions.jsonl --out runs/qa.json
```

To estimate runtime first, add `--per-task 2` and use a different output name such as `runs/qa-timing.json`. This selects two questions per task by a stable hash of task and item ID, without inspecting answers. The report includes the sampled file indices and scoring time by configuration. Omit that flag for all 384 items.

## Selection and scoring

| Source | Split | Selected |
| --- | --- | ---: |
| [AI2 ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) | Test | 96 of 2,376 |
| [AI2 ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | Test | 96 of 1,172 |
| [Google BoolQ](https://huggingface.co/datasets/google/boolq) | Validation | 96 of 3,270 |
| [PIQA](https://yonatanbisk.com/piqa/) | Validation | 96 of 1,838 |

For each split, sort by SHA-256 of UTF-8 `20261226|{task}:{source_id}` and take the first 96. Use ARC's source ID or the zero-based row number for BoolQ and PIQA. Preserve option order and map the original labels to zero-based indices. Include the full BoolQ passage with No then Yes as options. Sort the resulting records stably by token length.

The [preparer](looplab/questions.py) renders the original Dory non-thinking prompt and verifies each valid space-prefixed answer letter occupies one additional token. Each record has `id`, `task`, prompt `ids`, candidate token IDs `letters`, and zero-based `gold`. This measures restricted next-letter accuracy on a repeatedly inspected sample. It does not establish open-ended generation quality or performance on a fresh test set.

Keep raw inputs, token IDs and exclusions locally. ARC is by Clark et al. and AI2 ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)). BoolQ is by Clark et al. and Google with passages by Wikipedia contributors ([CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)). PIQA is by Bisk et al. ([Academic Free License 3.0](https://opensource.org/license/afl-3.0)). The local preparation selects examples, aligns labels, trims whitespace, adds prompt formatting and tokenizes them. See the respective source projects for notices and terms.
