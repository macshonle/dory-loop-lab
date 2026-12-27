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

We matched [Appendix F, Table 18](https://arxiv.org/html/2612.38583v1#A6) using the [released E02 generator](https://github.com/smart-pigsy/reversal-blocking-cot/blob/54482a764bc34c1f3ba4fe3beca39d64767e38b3/experiments/01_phenomenon/hops/prepare.py). All 100 prompts, chains and labels matched that generator with the native Dory 2.0 non-thinking template. The Dory results in Table 18 are for Dory 1.0. This evaluation uses Dory 2.0. Exact Table 18 item identity is unverified.

The evaluation and demo seeds are 202612071 and 202612072. Each test query precedes 3 or 4 bijective 20-row tables. Both solved demonstrations have the same hop depth as the test. Their tables have five rows and each stage uses a five-word pool. The two demonstrations and their pools are fixed across all 50 questions at a depth. Demo 1 puts its query before its tables. Demo 2 deliberately puts it after them, as in the upstream generator. Each answer A–E occurs ten times per split. Independent K1–K4 prefills use fresh state. K changes the loop conditioning budget (passes / 4) and the progress code (visit / passes). K2 therefore requires its own execution. Batches group equal lengths, with 620–626 or 761–768 tokens. No padding or adapter training.

At the final colon of the answer cue, forced scoring combines bare and leading-space single-token logit mass per letter, breaking ties in A–E order. Unrestricted greedy generation stops at EOS or four tokens. We use the [released answer convention](https://github.com/smart-pigsy/reversal-blocking-cot/blob/54482a764bc34c1f3ba4fe3beca39d64767e38b3/core/score.py). The original summary grouped missing leading letters with refusals. Rechecking all 400 saved texts with separate categories changed no generated letters or counts. Every text parsed as a valid answer. Generated accuracy includes every item.

## Reproduce

Base tree `9debec3fea9d0dbea9f1c71955eb0825e724673d`. Model revision `af684721c4ab7e71eb63fb60b70146f2faae8aa5`. MLX 0.32.5, mlx-lm 0.32.2, tokenizers 0.23.3. The MLX folder needs the reviewed `dory2.py` at the checkpoint revision. The PyTorch backend also supports the standard repository checkpoint. Compare numerics separately.

```sh
git log -1 --format=%H -- looplab/pointers.py
python -m unittest discover -s tests -v
python -B -u -m looplab.pointers --model ../dory2/bf16 --backend mlx --batch 2 --out runs/pointers
```

All 64 CPU tests passed. SHA-256 of the executed script was `1d8bd30a996f57f8dccded50dcc4b542a6c08f2f34fea7fd4ef9a277c4e54c15`. The tokenized panel digest was `40872df7f38a53287706d63951467107b606a75ce290c941abd0b9ab8b083dae`. Each answer was re-parsed and all 400 records checked against the paired IDs and labels. Only aggregates are shared.

## Retention gate for the Razer

The original panel was recorded at `6e7734646082217baffb29ffd7cc02e16c49bf53`. The retention changes follow the mix-v1 commit `583782029b6bd01ddcab4e24d5c594a78e9ec5fe`. Get the exact pointer implementation revision with `git log -1 --format=%H -- looplab/pointers.py`. The [upstream tree](https://api.github.com/repos/smart-pigsy/reversal-blocking-cot/git/trees/54482a764bc34c1f3ba4fe3beca39d64767e38b3?recursive=1) has 233 entries, including [LICENSE](../LICENSE-Reversal-Blocking.txt) and no NOTICE file. Attribution and changes are listed in [third-party notices](../THIRD_PARTY_NOTICES.md).

Use a fresh output directory for each arm and seed. CUDA is the default. The first command establishes a frozen CUDA reference once, using the same implementation and batch size as the adapted panel. The second shows one checkpoint. Repeat for static, shared, pass_router, replay and separate as each trained arm becomes available.

```sh
python -m looplab.pointers --model checkpoints/dory --passes 2 4 --out runs/pointer-frozen
python -m looplab.pointers --model checkpoints/dory --passes 2 4 --updates runs/static-421/last.pt --frozen runs/pointer-frozen --out runs/pointer-static-421
```

The PyTorch loader checks the adjacent training summary, source fingerprints, checkpoint revision, parameter count and state. Use the matching training tree. It restores the learned routing bias and LoRA scaling and keeps them fixed. Each generated token gets an independent full-prefix computation at the requested K with fresh route state. For a K4-trained separate bank, K2 uses visits 1 and 2 under K2 conditioning. This tests retention at a changed budget without fitting a new K2 adapter. The pointer prompts stay identical across training recipes, including runs using BOS for text windows.

Each adapted K has two pairs of counts in `against_frozen`, one against frozen K2 and one against frozen K4, separately for forced and generated answers. Each pair gives corrected items then lost items. Within-run `flips` still compares K2 with K4. Pairing checks IDs, answer keys and the exact tokenized prompt digest. Use matched backends for primary conclusions. Old frozen files still permit item comparisons across backends, with the backend recorded.

### Continuous scores and formatting

Store all five log-sum-exp scores from the same final prompt logits used to choose the forced letter. For each item subtract the largest distractor score from the gold score. The shared vocabulary log normalizer cancels. Positive margin means the correct letter strictly outranks the alternatives. Equal scores can produce zero margin and a tie-broken letter. Summaries include mean margin in nats by hop and K plus the mean paired K4 minus K2 change, counts increasing and decreasing, and a 95% percentile interval over 20,000 resamples of paired items per hop with seed 421. The interval conditions on the demonstrations, model, panel construction and training seed.

**The 400 original records retained the winners and generated texts only.** A winning letter cannot recover these margins. The historical paired margin field is null. The ten-item parity panel has no K2 arm. We did not repeat the original panel to fill missing scores. New runs write the five scores directly into the ignored pass files. A resumed evaluation reuses complete rows and refuses a changed run signature.

EOS and turn-end IDs come from the verified tokenizer. The parser separates explicit refusals, leaked thinking, out-of-range letters, a missing letter at the token cap and a missing letter before the cap. Only an explicit refusal counts toward the new refusal rate. A valid leading letter can still earn credit at the cap. Each new record includes a separate cap flag.

### Offline analysis of the original panel

```sh
python -B -m looplab.pointers --analyze --out runs/pointers
```

All four original files were read without calling a model. Three-hop forced accuracy rose from 13/27 to 26/27 when the first lookup was in positions 0–9 and from 9/23 to 22/23 in positions 10–19. Both halves improved on every subsequent lookup too. On four-hop items, 7 of 32 K4 forced errors were compatible with a slip in an intermediate table, compared with 10.5 expected from uniform distractor guessing on those misses. Including the final table adds one compatible error. These results do not locate the internal failure. The panel gives one final prediction per item. It cannot establish whether K4 extends the executed chain or improves the first lookup. Each penultimate value is a legitimate key in the final table and yields the correct answer when followed. A skipped stage would supply a key outside the next applicable vocabulary. The `early_stop` count is therefore unavailable.

## Which wrong answers fit a neighboring lookup?

For each lookup we tried the preceding and following pair, without wrapping, then followed the remaining maps exactly. Adjacent (`off_by_one_row`) counts wrong choices consistent with a single slip before the final table. Other (`unrelated`) covers the remaining wrong letters. Both is the subset of Adjacent that also fits a final slip. Final only is a subset of Other. Missing responses count separately.

| Hops | K | Readout | Right | Missing | Wrong | Adjacent | Other | Both | Final only | Expected adjacent |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | forced | 8 | 0 | 42 | 7 | 35 | 1 | 2 | 7.25 |
| 3 | 1 | generated | 7 | 0 | 43 | 7 | 36 | 1 | 2 | 7.50 |
| 3 | 2 | forced | 22 | 0 | 28 | 7 | 21 | 1 | 3 | 4.00 |
| 3 | 2 | generated | 23 | 0 | 27 | 7 | 20 | 1 | 3 | 4.00 |
| 3 | 3 | forced | 38 | 0 | 12 | 4 | 8 | 0 | 0 | 2.50 |
| 3 | 3 | generated | 36 | 0 | 14 | 4 | 10 | 0 | 1 | 2.75 |
| 3 | 4 | forced | 48 | 0 | 2 | 0 | 2 | 0 | 0 | 0.00 |
| 3 | 4 | generated | 48 | 0 | 2 | 0 | 2 | 0 | 0 | 0.00 |
| 4 | 1 | forced | 8 | 0 | 42 | 12 | 30 | 2 | 1 | 13.75 |
| 4 | 1 | generated | 9 | 0 | 41 | 12 | 29 | 2 | 1 | 13.25 |
| 4 | 2 | forced | 7 | 0 | 43 | 16 | 27 | 0 | 0 | 14.00 |
| 4 | 2 | generated | 7 | 0 | 43 | 16 | 27 | 0 | 0 | 14.00 |
| 4 | 3 | forced | 15 | 0 | 35 | 11 | 24 | 1 | 1 | 11.50 |
| 4 | 3 | generated | 13 | 0 | 37 | 14 | 23 | 1 | 1 | 12.50 |
| 4 | 4 | forced | 18 | 0 | 32 | 7 | 25 | 0 | 1 | 10.50 |
| 4 | 4 | generated | 19 | 0 | 31 | 8 | 23 | 0 | 1 | 10.50 |

Expected counts assume uniform guessing among the four distractors on each item with a wrong letter. We count distinct matching options per item before dividing by four. More hops give more chances for a coincidental match. This reference ignores answer biases. It cannot identify the actual lookup that failed.

**Early stopping is unidentifiable.** Vocabularies at different stages are disjoint. Only final values are offered, so an intermediate value cannot be selected. Each table is one-to-one, so every distractor also has a unique predecessor at every stage. A wrong choice alone cannot distinguish a premature stop from another error.

## Forced accuracy by target position

Each cell gives correct final answers at K1, K2, K3 and K4 in order, then the common question count after the slash. Position counts lookup pairs from 0 to 19 in printed order, four per line. Each lookup column regroups the same 50 questions. With two or three examples per cell these post hoc counts cannot establish a position effect.

### 3 hops

| Position | Lookup 1 | Lookup 2 | Lookup 3 |
| ---: | ---: | ---: | ---: |
| 0 | 0 1 1 2 / 2 | 0 1 2 2 / 2 | 1 0 0 2 / 2 |
| 1 | 1 1 2 3 / 3 | 1 1 2 2 / 2 | 0 2 3 3 / 3 |
| 2 | 0 1 2 3 / 3 | 0 0 1 2 / 3 | 0 1 1 1 / 2 |
| 3 | 1 2 2 3 / 3 | 0 2 2 2 / 2 | 0 1 3 3 / 3 |
| 4 | 0 2 3 3 / 3 | 0 1 2 3 / 3 | 0 1 1 2 / 2 |
| 5 | 0 1 2 2 / 2 | 1 2 3 3 / 3 | 1 1 2 2 / 2 |
| 6 | 1 1 2 2 / 3 | 0 1 2 2 / 2 | 0 2 3 3 / 3 |
| 7 | 0 1 3 3 / 3 | 0 3 3 3 / 3 | 1 2 2 3 / 3 |
| 8 | 0 1 2 2 / 2 | 0 1 1 1 / 2 | 0 1 1 2 / 2 |
| 9 | 1 2 2 3 / 3 | 1 0 1 3 / 3 | 0 0 1 3 / 3 |
| 10 | 0 0 1 2 / 2 | 0 1 2 3 / 3 | 1 1 2 2 / 2 |
| 11 | 0 0 1 2 / 2 | 1 0 1 2 / 2 | 0 2 2 2 / 2 |
| 12 | 0 2 2 2 / 2 | 0 0 1 2 / 2 | 0 1 2 3 / 3 |
| 13 | 1 0 1 2 / 3 | 1 2 2 3 / 3 | 1 1 3 3 / 3 |
| 14 | 0 0 2 2 / 2 | 1 2 2 2 / 2 | 0 2 2 2 / 2 |
| 15 | 1 2 2 2 / 2 | 1 2 3 3 / 3 | 1 2 2 2 / 2 |
| 16 | 0 2 2 3 / 3 | 1 1 3 3 / 3 | 1 0 2 3 / 3 |
| 17 | 0 1 1 2 / 2 | 0 1 2 2 / 2 | 0 0 2 3 / 3 |
| 18 | 1 2 3 3 / 3 | 0 1 2 3 / 3 | 1 1 2 2 / 3 |
| 19 | 1 0 2 2 / 2 | 0 0 1 2 / 2 | 0 1 2 2 / 2 |

### 4 hops

| Position | Lookup 1 | Lookup 2 | Lookup 3 | Lookup 4 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 1 1 1 / 2 | 1 0 2 2 / 3 | 1 0 1 1 / 2 | 1 0 0 0 / 2 |
| 1 | 0 1 0 1 / 3 | 2 1 2 2 / 3 | 0 0 0 0 / 2 | 0 0 0 0 / 3 |
| 2 | 0 0 0 0 / 2 | 0 1 1 1 / 3 | 1 0 1 0 / 3 | 1 1 2 3 / 3 |
| 3 | 0 1 2 2 / 3 | 1 1 1 1 / 2 | 0 2 0 1 / 2 | 1 1 1 1 / 2 |
| 4 | 1 0 1 1 / 2 | 1 0 1 1 / 2 | 0 0 0 1 / 3 | 0 0 0 0 / 2 |
| 5 | 1 0 1 1 / 3 | 0 2 1 1 / 3 | 0 0 1 2 / 2 | 0 0 2 1 / 2 |
| 6 | 1 0 0 0 / 3 | 0 0 0 0 / 2 | 1 1 2 2 / 3 | 0 0 0 0 / 2 |
| 7 | 0 0 0 0 / 2 | 0 0 0 0 / 2 | 0 0 0 0 / 2 | 2 1 2 2 / 2 |
| 8 | 0 0 2 2 / 3 | 0 0 0 1 / 3 | 2 1 1 1 / 3 | 0 0 2 2 / 3 |
| 9 | 0 0 0 0 / 3 | 1 1 0 1 / 2 | 0 0 0 0 / 3 | 0 0 0 0 / 3 |
| 10 | 0 0 2 1 / 3 | 0 0 0 1 / 2 | 0 1 2 2 / 2 | 0 1 1 1 / 3 |
| 11 | 0 0 0 1 / 2 | 0 0 1 1 / 3 | 0 0 1 1 / 2 | 0 0 0 1 / 2 |
| 12 | 0 0 0 0 / 2 | 1 1 1 1 / 2 | 1 1 1 1 / 2 | 0 0 1 1 / 3 |
| 13 | 2 1 1 1 / 2 | 0 0 1 0 / 3 | 1 0 1 1 / 3 | 0 0 0 0 / 3 |
| 14 | 1 1 1 1 / 2 | 0 0 1 1 / 2 | 0 0 0 0 / 3 | 1 0 0 0 / 2 |
| 15 | 0 0 0 1 / 2 | 0 0 0 0 / 2 | 1 0 1 1 / 2 | 0 0 1 1 / 2 |
| 16 | 1 1 1 1 / 3 | 0 0 2 3 / 3 | 0 0 1 1 / 3 | 1 0 1 1 / 3 |
| 17 | 0 0 1 1 / 2 | 1 0 0 0 / 2 | 0 1 1 2 / 3 | 0 0 0 1 / 3 |
| 18 | 0 1 1 1 / 3 | 0 0 1 1 / 3 | 0 0 0 0 / 3 | 1 2 1 1 / 2 |
| 19 | 1 0 1 2 / 3 | 0 0 0 0 / 3 | 0 0 1 1 / 2 | 0 1 1 2 / 3 |

## Cross-backend check

We took the first five items of the most common prompt length in each split, before inspecting logits. Lengths were 623 and 764 tokens. Each backend used one unpadded batch of five per cell, independent K1 and K4 conditioning, the native BF16 checkpoint and just the first prediction. A raw difference is the largest absolute logit difference over both single-token variants of all five letters. A letter difference uses the five combined log-sum-exp scores. Agreement counts identical forced letters regardless of correctness.

| Passes | Hops | Maximum raw difference | Maximum letter difference | Forced agreement |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 0.250 | 0.25000000 | 5/5 |
| 1 | 4 | 0.375 | 0.37499996 | 5/5 |
| 4 | 3 | 0.625 | 0.62499989 | 5/5 |
| 4 | 4 | 0.250 | 0.24999996 | 5/5 |

All 20 paired decisions agreed across the ten distinct questions. Absolute logits differed by up to 0.625. Close margins on other questions may change the winner.

These are Mac MLX 0.32.5 and Mac PyTorch 2.10.0 CPU measurements. The check does not measure CUDA rounding or adapter behavior on the Razer. Use a frozen reference from the same backend when measuring retention. For a private training wrapper, confirm that one short checkpoint reloads under the matching source hashes before the 64k screen. Save the adjacent summary with the checkpoint before resuming the fit. Pointer inference runs the full prompt through the standard PyTorch implementation.

```sh
python -B -u -m looplab.pointers --parity --model ../dory2/bf16 --backend mlx --out runs/parity
OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -B -u -c 'import torch; torch.set_num_threads(4); from looplab.pointers import parity, Path; parity(Path("../dory2/bf16"), "cpu", Path("runs/parity"))'
python -B -m looplab.pointers --parity-report --backend cpu --out runs/parity
python -m unittest discover -s tests -v
```

The isolated CPU suite passed 103 tests. The four additional opt-in Metal tests passed separately. Tiny training checkpoints exercised static, shared, pass_router, replay and separate at independent K2 and K4. A fake runner resumed a partial file without duplicating completed scores. The tested pointer source has SHA-256 `beb03f1c1038fd767c9dd8f00754b6123e78a7d74d2ed6d2a07176c5a7f86316`.
