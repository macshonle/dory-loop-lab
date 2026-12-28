# A2 · Does graph offloading beat an equally long direct answer?

**The ranking changes with the direct baseline.** On these 80 new worlds the solver-backed program scored 49, above the eight-token arm's 16 (41 gains, 8 losses, exact p = 1.96e-6) but below the 192-token reasoning arm's 62 (4 gains, 17 losses, p = .00720). Moving from short to extended direct responses yielded 49 gains and three losses (p = 1.04e-11). These are paired world-level results. The advantage over short answers and deficit versus reasoning both weaken under template clustering.

Reachability was nearly saturated for both longer arms. **Joins account for the reversal.** Direct reasoning passed 24/40 joins despite 16 capped joins. Programs passed 9/40, with two gains and 17 losses relative to reasoning (p = .000729). Among programs, all nine passing joins and three wrong answers called the owner rule successfully from the requested start. All 23 schema or grounding failures lacked such a call. Four programs hit the cap and one failed extraction or syntax. The pass/fail decisions were identical after order reversal. That agreement alone cannot establish the reasoning strategy.
## Accuracy and paired tests at K4

Each count is out of N. The primary logic score requires the same generated program to pass in both orders. W/L counts gains and losses for that score against each direct baseline, followed by the two-sided exact McNemar p-value. Caps remain in N. Tests are unadjusted.

| Family | Hops | N | Direct 8 | Direct CoT 192 | Normal | Reversed | Both | vs 8 W/L, p | vs CoT W/L, p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reach | 3 | 10 | 3 | 8 | 10 | 10 | 10 | 7/0, 0.015625 | 2/0, 0.5 |
| Reach | 4 | 10 | 2 | 10 | 10 | 10 | 10 | 8/0, 0.0078125 | 0/0, 1 |
| Reach | 5 | 10 | 2 | 10 | 10 | 10 | 10 | 8/0, 0.0078125 | 0/0, 1 |
| Reach | 6 | 10 | 1 | 10 | 10 | 10 | 10 | 9/0, 0.00390625 | 0/0, 1 |
| Reach | All | 40 | 8 | 38 | 40 | 40 | 40 | 32/0, 4.65661e-10 | 2/0, 0.5 |
| Join | 3 | 10 | 3 | 6 | 1 | 1 | 1 | 1/3, 0.625 | 0/5, 0.0625 |
| Join | 4 | 10 | 3 | 4 | 1 | 1 | 1 | 1/3, 0.625 | 1/4, 0.375 |
| Join | 5 | 10 | 2 | 7 | 3 | 3 | 3 | 3/2, 1 | 1/5, 0.21875 |
| Join | 6 | 10 | 0 | 7 | 4 | 4 | 4 | 4/0, 0.125 | 0/3, 0.25 |
| Join | All | 40 | 8 | 24 | 9 | 9 | 9 | 9/8, 1 | 2/17, 0.000728607 |
| All | 3 | 20 | 6 | 14 | 11 | 11 | 11 | 8/3, 0.226562 | 2/5, 0.453125 |
| All | 4 | 20 | 5 | 14 | 11 | 11 | 11 | 9/3, 0.145996 | 1/4, 0.375 |
| All | 5 | 20 | 4 | 17 | 13 | 13 | 13 | 11/2, 0.0224609 | 1/5, 0.21875 |
| All | 6 | 20 | 1 | 17 | 14 | 14 | 14 | 13/0, 0.000244141 | 0/3, 0.25 |
| All | All | 80 | 16 | 62 | 49 | 49 | 49 | 41/8, 1.96465e-06 | 4/17, 0.00719738 |

### Order and grouping sensitivity

Normal to reversed W/L and p are 0/0, 1. The clustered rows use an exact two-sided sign test on net wins per group. Tied groups drop out of the test. Only two task families contribute.

| Logic criterion | Unit | N | vs 8 W/L, p | vs CoT W/L, p |
|---|---|---:|---:|---:|
| Normal | World | 80 | 41/8, 1.96465e-06 | 4/17, 0.00719738 |
| Reversed | World | 80 | 41/8, 1.96465e-06 | 4/17, 0.00719738 |
| Both | Family | 2 | 2/0, 0.5 | 1/1, 1 |
| Both | Family by depth | 8 | 6/2, 0.289062 | 1/4, 0.375 |

## Generation costs and truncation

Tokens are means per generation and include EOS when emitted. Prefill and decode are total driver seconds including padding. Amortized generation excludes loading, tokenization and CPU grading. Replay adds no model calls.

| K4 arm | Prompt | Emitted | Caps / N | Rate | Prefill s | Decode s | ms/item |
|---|---:|---:|---:|---:|---:|---:|---:|
| `direct_8` | 371.9 | 2.0 | 0/80 | 0.00% | 180.5 | 5.1 | 2319 |
| `direct_cot_192` | 390.9 | 109.2 | 16/80 | 20.00% | 165.4 | 299.3 | 5808 |
| `logic_ptc_192` | 541.9 | 65.8 | 4/80 | 5.00% | 189.7 | 235.8 | 5318 |

## Primary outcomes by execution

| K4 condition | Extraction / syntax | Runtime / budget | Schema / grounding | State / minefield | Wrong value | Pass |
|---|---:|---:|---:|---:|---:|---:|
| `direct_8` | 0 | 0 | 0 | 0 | 64 | 16 |
| `direct_cot_192` | 0 | 16 | 0 | 0 | 2 | 62 |
| `normal` | 1 | 4 | 23 | 0 | 3 | 49 |
| `reversed` | 1 | 4 | 23 | 0 | 3 | 49 |

## Why these joins are different

The [earlier panel](LOGIC-PTC.md) put an owner only at the end of each chain. Starting a query midway could still find that owner. The [order audit](LOGIC-INVARIANT.md) consequently relied on an additional root check. A2 instead asks for the complete unordered set of owners at positive distance. Each intermediate package has an owner, and all owners on one path are distinct. Restarting from any reached node loses that node's owner and possibly others. No such suffix equals a choice. No special off-root veto enters this score.

Each world contains five disjoint chains of equal depth h. For joins, the first h−2 positions use the same set of teams on every chain, shuffled within each. The last two positions use an unordered adjacent pair from a cycle of five more teams. This gives five distinct h-element options with no unique single-team identifier. Choice order, rows and set elements are shuffled. A shortcut that directly compares a suffix to a full option is wrong. Other heuristics, including inferring the answer from part of a set, can still succeed.

There are ten fresh worlds per family and depth. Every letter occurs twice in each cell. World seeds 70500–70579 and all 2,500 graph identifiers are distinct from the earlier graph panel and the graph examples in both splits of the PTC pack. We verified the absence of seed and identifier overlap offline. The graph generator draws unused three-letter codes from the old alphabet, without replacement.

### Pre-inference checks

A direct walk checks the target independently of the engine. All 180 off-root starts returned proper subsets on the requested join chains. The executable reference passed 80/80 in each order (160/160, 100%). A null return passed 0/80 in each order (0/160, 0%). Tests also execute first- and last-index shortcuts after a valid root read. They fail by returning a wrong value. These controls test the task and interpreter, independently of model accuracy.

### Scoring and interpretation

Every arm sees the same facts, five choices and a small unrelated reach example. A uniform letter guess has probability **1/5 = 20%** throughout. A fixed letter carried through two replays has the same chance of matching the label. A blind constant-return program has 0% verified success because it lacks evidence. There is no uniform distribution over executable programs.

- `direct_8` must emit a single letter. `direct_cot_192` permits visible reasoning, with a single letter alone on the final nonempty line. Both strip exterior whitespace. No letter mining or token-cap rescue.
- `logic_ptc_192` has a preloaded database, a documented namespace and a program example. It must return the correct letter and obtain evidence via a successful reach or owner query from the given start. Both the reach and rule response arrays reverse in the second world. We rerun the exact same program, with no new model samples. Each fresh interpreter uses the same fixed seed.
- K4 is the only depth here. All arms use greedy decoding and an empty private thinking span. Matching the direct reasoning and program caps leaves differences in realized lengths, schema tokens, example content and solver access. These are comparisons of complete procedures. World-level differences describe these two templates. The family-level sign test has very little power.

## Reproduction

Start at `3fdc904` plus the A2 checkpoint. Use the pinned Psychoscript installation and BF16 Dory from [A1](STORE-CONTROL.md), with the same shared lock. The driver uses batches of ten and writes only to ignored `runs/logic-v2`. The first command seals the sources, ordered prompts, graph data and budgets before verifying the controls. Run the second grade to check byte-for-byte replay.

```sh
python -B -m looplab.ptc.logic_v2 freeze
../ouro/.venv/bin/python -B -u -m looplab.ptc.logic_v2 run
python -B -m looplab.ptc.logic_v2 grade
python -B -m looplab.ptc.logic_v2 grade
python -B -m unittest discover -s tests -v
```

| Artifact | SHA-256 |
|---|---|
| Template and generator source | `2946ba96915e9143bd4420b500471a94f25791474016ef40c56852110a367beb` |
| Panel | `65875c8c1b6d5e4f0db6045bc45a70260c6ad3a572f90ce3fee9bdb200f7d8c0` |
| Ordered prompt plan | `c571fc8ae9fa42cdfb9efd70aac500662f9c392f05c0dfb41692ce1248c358b1` |
| Pre-inference seal | `447ffd0ab05999b6296da492a51784bdf75553891f6b4709f1c2e4189de15e68` |
| Replay receipts | `344f39f03a38b6c9b57391e504fcaa9772e67ddd4146bd77f4b7d575f9e3e538` |

Two independent CPU grading passes matched exactly. Full suite passed 266 CPU tests with six optional Metal skips.
