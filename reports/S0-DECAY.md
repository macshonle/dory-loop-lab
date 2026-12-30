# Mission 1 · S0 over longer text and lookup chains

**About one-third of the original S0 advantage over D-bos persists in the last 256 predictions.** On the 512-target panel, S0 saved 0.06703 nats at positions 5–64 and 0.02203 at 257–512. The paired drop was 0.04500 [0.03194, 0.05715]. The gain leveled off after the first 128 predictions in this sample. S0 also retained a 0.04096-nat advantage over frozen at the end. We have no measurement beyond 512 targets.

Training S0 with BOS saved an additional 0.01316 nats [0.00861, 0.01787] at 5–64. The final-band difference was only −0.00016 [−0.00140, +0.00096]. This supports BOS for matched boundary behavior. The experiment leaves the best strategy for longer tasks open. The two independent prefill shapes can give slightly different BF16 results on the same prefix.

## Depth retention

S0 preserved every correct K4 answer from frozen on this panel and gained one four-hop answer under each scoring rule. K2 lost one three-hop generated answer. The between-model changes are too small to claim an improvement. Within the S0 model, increasing depth helped strongly on the easier split. On four hops the mean margin remained negative even at K4.

| Hops | K | Forced / 50 | Generated / 50 | Mean margin | Forced wins / losses vs same K frozen | Generated wins / losses vs same K frozen |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 2 | 23 | 22 | −0.0100 | 1 / 0 | 0 / 1 |
| 3 | 4 | 48 | 48 | +3.9900 | 0 / 0 | 0 / 0 |
| 4 | 2 | 8 | 7 | −1.1475 | 1 / 0 | 0 / 0 |
| 4 | 4 | 19 | 20 | −0.3300 | 1 / 0 | 1 / 0 |

| Hops | Forced K2→K4 wins / losses | Generated K2→K4 wins / losses | Mean K4 minus K2 margin [95% interval] | Margins up / down |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 25 / 0 | 26 / 0 | +4.0000 [3.5075, 4.4625] | 50 / 0 |
| 4 | 12 / 1 | 14 / 1 | +0.8175 [0.4875, 1.1675] | 36 / 14 |

Zero refusals or other non-answers. All five scores for each of 200 decisions were saved locally. We rechecked their winners, parse outcomes, reference pairings and summary. The CPU suite passed 115 tests with six optional Metal tests skipped. The two new Metal checks passed separately. The S0-bos fit passed zero-change and reload checks, had nonzero first gradients at all 11 sites and took 48.1 seconds of training.

BOS evaluation. Mean NLL in nats per prediction. Lower is better.
Negative differences favor the first arm. Brackets give paired 95%
percentile intervals from 20,000 draws of 32 documents, seed 421.
Both lengths use nested windows from the same documents. These diagnostic
intervals cover document sampling only and omit training uncertainty.

Panel SHA-256 `7a86d608ac84db8cdb958cf2a24f7e247902b0841f295c51c229521080e0c5ec`

## 256 targets

| Arm or difference | 5–64 | 65–128 | 129–256 |
| --- | ---: | ---: | ---: |
| frozen | 3.07644 | 2.77458 | 2.67078 |
| D-bos | 3.03480 | 2.74942 | 2.65213 |
| s0 | 2.96701 | 2.71989 | 2.63043 |
| s0-bos | 2.95584 | 2.71863 | 2.63049 |
| s0 − frozen | -0.10943 [-0.12690, -0.09248] | -0.05468 [-0.06653, -0.04322] | -0.04036 [-0.04931, -0.03272] |
| s0 − D-bos | -0.06779 [-0.08045, -0.05507] | -0.02952 [-0.03683, -0.02217] | -0.02170 [-0.02616, -0.01747] |
| s0-bos − frozen | -0.12060 [-0.14047, -0.10164] | -0.05595 [-0.06945, -0.04286] | -0.04029 [-0.04955, -0.03225] |
| s0-bos − D-bos | -0.07896 [-0.09351, -0.06475] | -0.03079 [-0.03958, -0.02207] | -0.02164 [-0.02620, -0.01732] |
| s0-bos − s0 | -0.01117 [-0.01641, -0.00631] | -0.00127 [-0.00481, +0.00227] | +0.00006 [-0.00205, +0.00210] |

## 512 targets

| Arm or difference | 5–64 | 65–128 | 129–256 | 257–512 |
| --- | ---: | ---: | ---: | ---: |
| frozen | 3.07624 | 2.77328 | 2.67007 | 2.66065 |
| D-bos | 3.03537 | 2.74859 | 2.65230 | 2.64173 |
| s0 | 2.96834 | 2.71721 | 2.62961 | 2.61969 |
| s0-bos | 2.95518 | 2.71670 | 2.63120 | 2.61954 |
| s0 − frozen | -0.10790 [-0.12496, -0.09095] | -0.05607 [-0.06799, -0.04409] | -0.04046 [-0.04885, -0.03298] | -0.04096 [-0.05049, -0.03313] |
| s0 − D-bos | -0.06703 [-0.07898, -0.05493] | -0.03137 [-0.03900, -0.02374] | -0.02269 [-0.02745, -0.01802] | -0.02203 [-0.02697, -0.01778] |
| s0-bos − frozen | -0.12106 [-0.14066, -0.10198] | -0.05658 [-0.07049, -0.04280] | -0.03887 [-0.04814, -0.03098] | -0.04112 [-0.05108, -0.03319] |
| s0-bos − D-bos | -0.08019 [-0.09400, -0.06647] | -0.03189 [-0.04142, -0.02257] | -0.02110 [-0.02624, -0.01635] | -0.02219 [-0.02762, -0.01783] |
| s0-bos − s0 | -0.01316 [-0.01787, -0.00861] | -0.00051 [-0.00473, +0.00354] | +0.00158 [-0.00080, +0.00385] | -0.00016 [-0.00140, +0.00096] |

On the 512-target panel, the early advantage of S0 over D-bos minus its last-band advantage is +0.04500 [+0.03194, +0.05715] nats.

## Design

Starting tree `a396e0e1a9dad7a23a2c0ac6ea3754e45d3e2895`. The [Sprint 01 checkpoints](CONTROLS.md) used seed 421, K4, 32 windows and 2,048 training targets. S0 learns 11 initial GDP matrices, 2,162,688 FP32 numbers shared across visits, and initializes each recurrent GDP site afresh on each independent pass. D-bos uses static FFN and attention updates trained with BOS. Frozen uses the original Dory 2.0 BF16 weights. We also fit just one S0-bos arm on the same ordered examples, optimizer and budget with BOS prepended. This keeps the history comparison separate from the question of composing S0 and D. We did not fit a joint adapter.

### Long-window panel

We reloaded the 128 validation documents from the pinned [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9) sample used for curve-v1, checking content, distinct URLs and 65-token prefixes. Of 40 sufficiently long continuations at the original offset, nine failed overlap screening. The selection rule preserved 31 original offsets and moved one start 14 tokens earlier. All 32 documents passed the eight-token training and 13-token QA checks. These are development examples held out from fitting, selected for length from previously evaluated documents. They do not establish cross-domain generalization.

Each model receives token 1 followed by the original 256 or 512 inputs. We drop the BOS logit and score the same 256 or 512 shifted targets with an FP32 vocabulary reduction. MLX ran each length separately with batch two. The short window is the exact prefix of the long window. Sampling uncertainty is paired by document. A contrast measures net predictive effect, including changes transmitted to downstream attention, residuals and loop visits. It does not measure a GDP decay constant.

### Pointer retention

Only the original unmarked S0 checkpoint was scored on the full [pointer protocol](POINTERS.md). We initialize the state slot of each fresh recurrent GDP cache, leaving the convolution, all surrounding blocks and attention caches alone. K2 gets 22 seeded slots and K4 gets 44. Later generated tokens use the updated cache. The K4 seeded prefill matched the separate adapter implementation exactly on two real windows and changed frozen logits. K2 and K4 each start a new execution with the corresponding budget conditioning. No BOS was added to the original pointer prompts.

Each letter combines the bare and space-prefixed variants by log-sum-exp. The margin is the gold score minus the highest distractor score in nats. A positive paired change favors K4. Confidence intervals use 20,000 paired bootstrap resamples within each hop count, seed 421. The original frozen files have no scores, so only discrete flips against frozen are available. A corrected item is a win and a newly incorrect item is a loss. The same prompts recur across fits and depths.

## Reproduction

Use the local archive from [Sprint 01](CONTROLS.md), verified Dory revision `af684721c4ab7e71eb63fb60b70146f2faae8aa5`, curve-v1 and the [frozen pointer files](POINTERS.md). The MLX commands used MLX 0.32.5 and mlx-lm 0.32.2 on one Mac, with one job at a time and an exclusive Metal lock. From the repository root with the respective Python environments active, the equivalent commands are

```sh
uv run --no-project --isolated --python 3.11 --with-requirements requirements-curve.txt python -m looplab.decay_data --model ../dory2/bf16
python -m looplab.decay_data --check
DORY_TEST_METAL=1 DORY_S0_ARCHIVE=runs/sprint-03 DORY_MLX_DIR=../dory2/bf16 python -B -m unittest tests.test_decay_mlx -v
python -B -u -m looplab.decay --model ../dory2/bf16 --lock ../atlas/.metal.lock
python -B -m looplab.decay_summary --out runs/decay
python -B -u -m looplab.pointers --model ../dory2/bf16 --backend mlx --batch 2 --passes 2 4 --s0 runs/sprint-03/s0.safetensors --frozen runs/pointers --out runs/decay/pointers
python -m unittest discover -s tests -v
git log -1 --diff-filter=A --format=%H -- looplab/decay.py
```

| Input | SHA-256 |
| --- | --- |
| Original S0 | `9700bb7cb737493b4beb6b662eb88db525a9c59ff69d6ae351179c7cb9b030e1` |
| D-bos | `976c5e163ece0d9246b34561cb1c592bbe5711fc7038bc597a85c3bc9c1cc2d1` |
| Decay manifest | `f4da49278fc4670d143fde3598f98950cfa754a498b2c00a9695597016334998` |
| Nested prefix tokens | `7ac0c0542ba47164b147cb84b2083f0b95f86e551c8025acb37c5989947983f2` |
| Pointer script | `9034adc8a6848258428b56a406d2c90658239f5bc17d82df074e028b384efa2f` |
| S0-bos | `e4eef33929cd044758f5fc402e94c196701dbac23ca8986a22d8660dd9a07ac9` |
