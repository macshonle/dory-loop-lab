# Read-only audit of archived trials

The script checked both replay receipts and the journal and trial SHA-256 digests against LIFTED-CAPS-V1 at 9b09ec1d26d7fba23d45faa8a3d8d3ecfc1dd952. These post hoc comparisons use existing grades and traces.

## A1 literal returns and transfer

Literal counts require a single return of a quoted string. We check each A1 batch digest against its verified manifest. Held-out totals combine both API naming conditions.

| Schedule | Literal returns / supplied | Held-out knowledge | Held-out workflows |
|---|---:|---:|---:|
| K1 | 84/84 | 0/24 | 0/16 |
| K2 | 84/84 | 0/24 | 0/16 |
| K3 | 84/84 | 0/24 | 0/16 |
| K4 | 84/84 | 2/24 | 0/16 |
| Qwen | 84/84 | 0/24 | 0/16 |
| K4@2 | — | 0/24 | 0/16 |
| K2-as-K4-tail | — | 0/24 | 0/16 |

K4 retrieval counts require each stage in all snapshots of a subject.

| Stratum | Subjects | Entity | Property | Verified |
|---|---:|---:|---:|---:|
| PopQA | 20 | 20 | 15 | 10 |
| Edits | 20 | 20 | 14 | 2 |
| USGS | 24 | 24 | 0 | 0 |

## A2 evidence and execution

The host compares the returned value with the gold letter in Graph.score (logic_probe.py). We count the answer milestone after a normal return and inspect the grounded flag separately. Both orders agree on these flags. Each scheduled script counts once, including capped attempts.

| Schedule | Attempts | Normal return | Right letter | Right without evidence |
|---|---:|---:|---:|---:|
| K1 | 80 | 78 | 40 | 0 |
| K2 | 80 | 40 | 40 | 0 |
| K3 | 80 | 46 | 44 | 0 |
| K4 | 80 | 54 | 51 | 0 |
| Qwen | 80 | 71 | 65 | 0 |
| K4@2 | 80 | 0 | 0 | 0 |
| K2-as-K4-tail | 80 | 68 | 40 | 0 |
| All | 560 | 357 | 280 | 0 |

Qwen reachability at 3 through 6 hops, each out of 10, scored 9, 9, 3, 10. At 5 hops, all 7 misses had one rejected query_reach call in both orders. Only start is allowed. Extra arguments per script were 4 with depth, 2 with limit, 1 with depth and relation.

On the 11 K4 join gains over K2, both orders agree. K4 made 11 successful owner queries from the original string root after query_reach. K2 passed the entire reach result array as start to run_rules on 10 items, triggering a tool error. Another 1 failed parsing before any call.

## A4 paired comparisons

Wins favor the second policy. Sampled outcomes credit any success among the first k draws in recorded order. Two-sided exact tests use discordant tasks or the signs of net changes by template. Store strata share one template, joins share one, and the four workflow templates stay separate.

| First | Second | Tasks | Passes | Items W/L, p | Templates W/L, p |
|---|---|---:|---|---|---|
| K2 pass@2 | K4 pass@1 | 40 | 1 → 11 | 10/0, 0.001953125 | 2/0, 0.5 |
| K2 pass@4 | K4 pass@2 | 40 | 4 → 13 | 11/2, 0.0224609375 | 2/2, 1 |
| Qwen thinking, non-joins | K4 thinking, non-joins | 30 | 0 → 4 | 4/0, 0.125 | 1/0, 1 |

Joins account for 9/13 K4 thinking successes. Qwen capped on 10/10 joins.
