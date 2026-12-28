# Sprint 04 · Does the join survive reordering and start at the right root?

**12/40 joins passed the new gate.** Reversing reach results alone would
credit 21. Nine of those programs started the owner query from an incidental
intermediate node in both executions. The original score of 25/40 obscures
a further four losses offset by four gains. The 40 reachability programs
retain their original 40 passes. Combined, the stricter score is **52/80**
on the same frozen programs. [Sprint 03](LOGIC-PTC.md) remains the record of
the original 65/80 and of the 21/80 direct-answer comparison.

| Dependency hops | Joins | Original | Reversed | Both | Lost | Gained | Neither | Both + valid root |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 10 | 6 | 7 | 4 | 2 | 3 | 1 | 3 |
| 4 | 10 | 4 | 5 | 4 | 0 | 1 | 5 | 2 |
| 5 | 10 | 9 | 7 | 7 | 2 | 2 | 1 | 4 |
| 6 | 10 | 6 | 6 | 6 | 0 | 0 | 4 | 3 |
| All | 40 | 25 | 25 | 21 | 4 | 4 | 11 | 12 |

| Original owner query | Programs | Original pass | Reversed pass | Both | Invariant |
|---|---:|---:|---:|---:|---:|
| Correct root | 12 | 12 | 12 | 12 | 12 |
| First or last returned node | 17 | 13 | 13 | 9 | 0 |
| List instead of a single ID | 7 | 0 | 0 | 0 | 0 |
| Absent | 4 | 0 | 0 | 0 | 0 |

In either order the old grader counted eight wrong answers and seven schema
or grounding errors. Of the 25 originally successful programs, four failed
on reversal and nine more lacked root evidence. The first or last element of
a sorted reach set need not be the terminal package. An intermediate node
can still reach the correct owner while the terminal node itself has no
outgoing dependency. All 17 off-root calls used a lexical endpoint on each
execution. This explains why some shortcuts survived both orders.

## What the grader checks

[The probe](../looplab/ptc/logic_probe.py) runs the same extracted script in
two fresh Psychoscript VMs and logic databases with the same seed, public
facts, answer options, resource caps and private grade. Only the ordering of
each successful `query_reach` response changes. The first world uses sorted
results and the second reverses them. A join earns `pass_invariant` only when
both executions pass the existing strict grade and the host records a
successful `run_rules` owner query from the original start returning the
single gold team in each. Mixed off-root and root owner calls fail. A guest
cannot establish evidence by constructing its own response. Reach tasks
keep the single original execution.

This is a test of a particular tool-use contract. It can reject a correct
alternative algorithm that never calls the root rule. A valid call followed
by a lucky guess is still possible. Two orderings cannot prove invariance
under every permutation or that the answer was computed from the response.
Use separate reporting for answers, paired order stability and root evidence.

## Reproduce on CPU

Start at the [Mission 2 checkpoint](MAC-SPRINT-04.md), based on
`b337534b1375b104bfdaac7f695e060f2538cfbf`. With the existing local Sprint 03
journal and pinned Psychoscript 0.21.0 installation, run

```sh
python3 -B -m looplab.ptc.logic_probe replay --out runs/logic-v1
python3 -B -m looplab.ptc.logic_probe invariant --out runs/logic-v1 --audit-out runs/logic-invariant-v1
python -B -m unittest discover -s tests -v
```

The compatibility path recognizes the original probe's self-hash only on a
read of the pinned manifest, batch set and receipts. It still checks the rest
of the source contract, panel, plan, controls and original summary. A fresh
generation must use the current code. A repeated audit requires byte-identical
receipts and identical summary in its separate directory. No model was loaded.

| Scope | SHA-256 |
|---|---|
| Original manifest | `9ee93aad6f60c617d68f03e201277776bd6fa0456deb644ce3de1ca9851c8b8c` |
| Original batch digest map | `cf66d5d049701d2071f6a19f39d5a38dcf6d0b7cd45b333b55aef6f0bd6a70e6` |
| Original receipts | `a93600276dd56cea4029ad32b36afb55d8f0faa0f7e58ca39ebfd74faeffdc3e` |
| New grader contract | `acd41c0e9ace36617af5f70dcfc9ef7670cb30214305d09366dea956872c4a1d` |
| Paired receipts | `b2f85a29666fb9442e3899a58d913b235b27029d71ed8da641c9c417babec74d` |
| Invariant summary | `ea9e6c0937dad70915d6e1f3749d8d457abb2fdd84a5dcb6788747c7b68f8889` |

All 40 root-based reference scripts passed in both orders. Unit controls
also reject endpoint indexing even when it happens to return both letters
correctly, a dummy root call alongside an off-root query, missing evidence,
incorrect answers, altered receipts, and capped programs.
The full CPU suite passed 234 tests with six optional Metal skips.
Both the original replay and a second invariant audit matched exactly.
