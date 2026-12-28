# A1 · Can Dory return a supplied record without answer choices?

**All three supplied formats scored 84/84.** Frozen Dory copied every label in free text and returned it in a working program. All 84 supplied programs used literal returns. The autonomous arm scored 14/84. On the edited subjects it switched correctly on 2/20 versus 20/20 with a supplied program (two-sided exact p = 7.62939e-6, property-cluster sign test 0 wins and 7 losses among 9 properties, p = .015625). This rules out a need for options or a basic return-syntax failure on this panel. It leaves open whether finding, composing or reading the right calls is hardest.
| Slice | N | Supplied choice | Supplied free-form | Supplied program | Autonomous program |
|---|---:|---:|---:|---:|---:|
| PopQA tail | 20 | 20 | 20 | 20 | 10 |
| Post-checkpoint | 24 | 24 | 24 | 24 | 0 |
| Edit subjects, base | 20 | 20 | 20 | 20 | 2 |
| Originals | 64 | 64 | 64 | 64 | 12 |
| Edited | 20 | 20 | 20 | 20 | 2 |
| All snapshots | 84 | 84 | 84 | 84 | 14 |
| Correct in both worlds | 20 | 20 | 20 | 20 | 2 |

## Paired comparisons

Wins/losses favor the arm on the right. Each cell gives W/L and the exact two-sided p-value, excluding ties. Originals and switches use McNemar on subjects. Across 84 snapshots we first sum the paired changes by subject or property and sign-test those sums. Property grouping is a sensitivity check for repeated relations. All items share one generic question template, so the tests cannot support generalization across prompt templates. Tests are unadjusted.

| Transition | 64 originals | 20 switches | All, 64 subjects | All, 10 properties |
|---|---:|---:|---:|---:|
| forced → auto | 0/52, 4.44089e-16 | 0/18, 7.62939e-06 | 0/52, 4.44089e-16 | 0/9, 0.00390625 |
| forced → freeform | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| forced → program | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| freeform → auto | 0/52, 4.44089e-16 | 0/18, 7.62939e-06 | 0/52, 4.44089e-16 | 0/9, 0.00390625 |
| freeform → program | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| program → auto | 0/52, 4.44089e-16 | 0/18, 7.62939e-06 | 0/52, 4.44089e-16 | 0/9, 0.00390625 |

## Generation limits

| K4, 256 tokens | Caps / scripts | Rate | Driver seconds |
|---|---:|---:|---:|
| supplied_freeform | 0/84 | 0.0% | 60.7 |
| supplied_program | 0/84 | 0.0% | 63.1 |
| autonomous (archive) | 0/64 | 0% | 163.7 |

A cap scores zero. The autonomous scripts yielded 84 attempts, including the 20 replays. No autonomous attempt was capped. Only K4 entered this ladder.

## What each step changes

The [store probe](STORE.md) scores the first answer position at K4 by pooling each letter's bare and space-prefixed scores. **Closed book** keeps the subject, relation and all five options in their original order. The catalog field reads `[no record available]` and the instruction asks for a best guess. We grade against the original snapshot only. Supplying the field takes 21/64 to 64/64 (43 wins, 0 losses, exact two-sided p = 2.27374e-13). These are forced decisions with no decoding cap. A uniform guess has probability 1/5 = 20% per snapshot. Two independent guesses have probability 1/25 = 4% of a correct switch, or 1/20 = 5% if constrained to different letters. An unchanged guess cannot switch correctly.

The two new conditions use the same question, single supplied catalog value and unrelated color example. No options, tools or alternative values are visible. **Free-form** requires the entire decoded label. **Supplied program** requires a Psychoscript return value with no tools exposed. We use the original store grader's exact string test, preserving case, whitespace and punctuation. Program extraction permits one complete JavaScript fence. There is no repair. Neither open response space has a uniform chance rate.

**Autonomous** reuses the [K4 one-shot program archive](PTC-BASELINE.md). The example demonstrates tool use, schemas are visible and the record is hidden. Success requires observed entity, property and edge evidence in order and the correct return value. Counting only exact returned labels gives the same decisions here. An identical script runs against both snapshots, while the supplied prompts change with the record. Consequently the final comparison includes a change in evidence access, task instructions and execution requirements. It cannot isolate a single retrieval operation.

### Where 172 attempts come from

| Original baseline component | Development | Held out | Attempts |
|---|---:|---:|---:|
| PopQA tail | 0 | 20 | 20 |
| USGS post-checkpoint | 0 | 24 | 24 |
| Counterfactual base | 0 | 20 | 20 |
| Counterfactual edited | 0 | 20 | 20 |
| Knowledge, original APIs | 16 | 12 | 28 |
| Knowledge, renamed APIs | 16 | 12 | 28 |
| Workflow, original APIs | 8 | 8 | 16 |
| Workflow, renamed APIs | 8 | 8 | 16 |
| Total | 48 | 124 | 172 |

The ladder uses 64 originals plus 20 edits. The other 88 attempts include both timeout outcomes per workflow. API variants and duplicate worlds make the attempt count larger than the number of independently written programs.

## Reproduction

Start at `76ba3b3` plus the A1 checkpoint in the sprint ledger. Use the pinned store, archived predictions and sandbox from the linked reports. In an empty output directory the first command writes an exclusive seal. Later calls must match it before loading the model or grading. The frozen BF16 MLX revision is `af684721c4ab7e71eb63fb60b70146f2faae8aa5`. K4 greedy, thinking disabled, batch 16, shared `../atlas/.metal.lock`. All scripts and labels stay under ignored `runs/`.

```sh
python -B -m looplab.ptc.store_control freeze
../ouro/.venv/bin/python -B -u -m looplab.ptc.store_control run
python -B -m looplab.ptc.store_control grade
python -B -m unittest discover -s tests -v
```

| Input | SHA-256 |
|---|---|
| Template source | `9f9ecf87f43a607c675e919777143789375ba0011425032ede237de3732d35c8` |
| Ordered prompts, budgets and arms | `be70e2a1c5b451d0e806407e691ce71ffd28637406f5b985baa99325fdcd6cb7` |
| Pre-inference seal | `9560bba60a0f8d573d275c0ef5013d08c5b34e0a79239b7eb2f6b0c40f7eb1e3` |
| Forced predictions | `2a658c3e3322feb8d147721494516efffef3631a42d193d86f6d0293e3e8ca5f` |
| Autonomous manifest | `d03b5d67a110b1e0c5de2193ec4cc7e79999d08473d1de494c68f5651b3be31e` |

Full suite on the A1 checkpoint changes passed 258 CPU tests with six optional Metal skips.
