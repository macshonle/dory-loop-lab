# Frozen Dory 2.0 on query-first lookup chains

**Milestone 1.** At four independently configured passes, the frozen BF16 model answered 48 of 50 three-hop questions and 19 of 50 four-hop questions by greedy generation. Four-hop performance leaves considerable room for gains. This is one deterministic development panel. The 100 questions recur across depths, with 20% uniform guessing accuracy.

| Hops | Passes | Forced / 50 | Generated / 50 | Unparsed | Explicit refusal |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | 8 (16%) | 7 (14%) | 0% | 0% |
| 3 | 2 | 22 (44%) | 23 (46%) | 0% | 0% |
| 3 | 3 | 38 (76%) | 36 (72%) | 0% | 0% |
| 3 | 4 | 48 (96%) | 48 (96%) | 0% | 0% |
| 4 | 1 | 8 (16%) | 9 (18%) | 0% | 0% |
| 4 | 2 | 7 (14%) | 7 (14%) | 0% | 0% |
| 4 | 3 | 15 (30%) | 13 (26%) | 0% | 0% |
| 4 | 4 | 18 (36%) | 19 (38%) | 0% | 0% |

Paired on item ID, a win is a K2 error corrected at K4. A loss is a K2 success lost at K4.

| Hops | Forced wins / losses | Generated wins / losses |
| --- | ---: | ---: |
| 3 | 26 / 0 | 25 / 0 |
| 4 | 12 / 1 | 13 / 1 |

## Protocol

We matched [Appendix F, Table 18](https://arxiv.org/html/2612.38583v1#A6) using the [released E02 generator](https://github.com/smart-pigsy/reversal-blocking-cot/blob/54482a764bc34c1f3ba4fe3beca39d64767e38b3/experiments/01_phenomenon/hops/prepare.py). All 100 prompts, chains and labels matched that generator with the native Dory 2.0 non-thinking template. The paper uses an earlier Dory and publishes aggregate Table 18 counts. Exact Table 18 item identity is unverified.

The evaluation and demo seeds are 202612071 and 202612072. Each test query precedes 3 or 4 bijective 20-row tables. Two solved same-depth demonstrations use disjoint five-row vocabularies, query first then query last, following E02. Each answer A–E occurs ten times per split. Independent K1–K4 prefills each start with a new cache. Batches group equal lengths, with 620–626 or 761–768 tokens. No padding or adapter training.

At the final colon of the answer cue, forced scoring combines bare and leading-space single-token logit mass per letter, breaking ties in A–E order. Unrestricted greedy generation stops at EOS or four tokens. We use the [released answer convention](https://github.com/smart-pigsy/reversal-blocking-cot/blob/54482a764bc34c1f3ba4fe3beca39d64767e38b3/core/score.py). Missing leading letters count as refusals, with explicit refusal phrases a subset. A letter outside A–E or leaked thinking cannot earn credit. Generated accuracy includes every item.

## Reproduce

Base tree `9debec3fea9d0dbea9f1c71955eb0825e724673d`. Model revision `af684721c4ab7e71eb63fb60b70146f2faae8aa5`. MLX 0.32.5, mlx-lm 0.32.2, tokenizers 0.23.3. The MLX folder needs the reviewed `dory2.py` at the checkpoint revision. The PyTorch backend also supports the standard repository checkpoint. Compare numerics separately.

```sh
git log -1 --format=%H -- looplab/pointers.py
python -m unittest discover -s tests -v
python -B -u -m looplab.pointers --model ../dory2/bf16 --backend mlx --batch 2 --out runs/pointers
```

All 64 CPU tests passed. SHA-256 of the executed script was `1d8bd30a996f57f8dccded50dcc4b542a6c08f2f34fea7fd4ef9a277c4e54c15`. The tokenized panel digest was `40872df7f38a53287706d63951467107b606a75ce290c941abd0b9ab8b083dae`. Each answer was re-parsed and all 400 records checked against the paired IDs and labels. Only aggregates are shared.
