# Aim 2 · Pilot 1 · B2 · State-to-weight consolidation on Dory 2.0 4B K4

**H2c received partial support.** Distilling O into rank-eight D eliminated all 35 `.equals()` faults seen under hard-label training and brought BOS drift from +0.08379 to **−0.00171 nats**. The student retained **5 of its teacher's 37 successful joins** and gained none. Hard-label D also passed 5/40, with four wins and four losses between the two fits. Both frozen stacks passed the text gate and avoided `.equals()`. Neither stack improved the 5/40 total.

| Test | Result at the selected rates |
| --- | --- |
| Did O's join behavior transfer? | O → D lost 32 joins relative to O. Item p = 4.66e−10. All four hop groups declined, grouped p = 0.125. Reach stayed 40/40. |
| Did the intermediate teacher help? | O → D scored five more joins than direct context → D (5 wins, 0 losses, p = 0.0625) and 12 more PTC passes (24 wins, 12 losses, p = 0.0652). The small differences in gold-token calibration give little evidence of an advantage. |
| Did KL preserve general text? | Both KL fits passed. O → D reduced BOS NLL by 0.08550 versus D CE. Direct context → D had 0.00114 lower BOS NLL than O → D. |
| Did the learned S0 combine cleanly with D? | D + S0 KL passed 52/172 PTC, below D's 65 and S0's 68. It retained only 28 of 53 PTC items solved by both parents. Store fell to 29/84 and Switch to 9/20. |
| Did the snapshot help? | D + snapshot scored 53 PTC and 5 strict joins. It lost 24 of the snapshot's 27 strict passes and gained two. |

## Where execution failed

**The tool sequence transferred more reliably than its arguments or answer.** In both orders all 40 join programs for O, both KL students and both stacks called `query_reach` and then `run_rules`. All 40 D CE join programs called `run_rules` directly. O → D passed an array instead of one root package 20 times, compared with twice for O and 34 times for direct context → D. Of the remaining 20 O → D programs, 14 returned null in normal order and 15 in reversed order. The snapshot stack eliminated the array error but returned null on 34 joins in each order. The six successes in each order intersected on just five items.

**The aggregate PTC gain over direct KL came from Store.** O → D passed 55 Store cases against 39 for direct KL, but only 1/40 Held against 2. The learned stack reached 5 Held. All five were new successes on questions missed by both parents, while the only shared Held success was lost. This is evidence of changed behavior with substantial interference. The original Stage A joint fit J421 reached 39 joins and 85 PTC at +0.26926 BOS drift. The zero-training stacks have a different training history and far lower drift.

[Execution](#execution-and-transfer) · [Text drift](#text-retention) · [Failures](#join-failure-modes) · [Paired tests](#paired-tests) · [Protocol](#what-was-consolidated) · [Calibration](#masked-validation-and-calibration) · [Runtime](#runtime-and-verification) · [Reproduction](#reproduction)

## Execution and transfer

The selected fits are **O → D 1e-4** and **Ctx → D 1e-4**. Both stacks use the former. O KL 3e-6 is the fresh state teacher replay. Frozen and the two standalone S0 rows use B1 records. D421 and J421 use Stage A records. LOGIC-V2 passes require one program to succeed in both result orders. Strict joins also require a successful root owner call in both. Eval combines Held and Store. Switch requires both Store worlds to pass. A1 supplies the record.

| Arm | Normal /80 | Reversed /80 | Both /80 | Reach /40 | Join /40 | Strict joins /40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 48 | 48 | 48 | 40 | 8 | 8 |
| O KL 3e-6 | 77 | 77 | 77 | 40 | 37 | 37 |
| S0 KL 1e-4 | 58 | 58 | 58 | 40 | 18 | 18 |
| S0 snapshot | 67 | 68 | 67 | 40 | 27 | 27 |
| Stage A D421 | 45 | 45 | 45 | 40 | 5 | 5 |
| Stage A J421 | 79 | 79 | 79 | 40 | 39 | 39 |
| D CE | 45 | 45 | 45 | 40 | 5 | 5 |
| O → D 1e-4 | 46 | 45 | 45 | 40 | 5 | 5 |
| Ctx → D 1e-4 | 40 | 40 | 40 | 40 | 0 | 0 |
| D + S0 KL | 45 | 45 | 45 | 40 | 5 | 5 |
| D + snapshot | 46 | 46 | 45 | 40 | 5 | 5 |

| Arm | PTC /172 | Dev /48 | Eval /124 | Held /40 | Store /84 | Switch /20 | A1 /84 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2 | 0 | 2 | 0 | 2 | 1 | 84 |
| O KL 3e-6 | 54 | 9 | 45 | 4 | 41 | 15 | 84 |
| S0 KL 1e-4 | 68 | 10 | 58 | 1 | 57 | 18 | 84 |
| S0 snapshot | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Stage A D421 | 82 | 20 | 62 | 8 | 54 | 18 | 84 |
| Stage A J421 | 85 | 22 | 63 | 6 | 57 | 19 | 84 |
| D CE | 82 | 20 | 62 | 8 | 54 | 18 | 84 |
| O → D 1e-4 | 65 | 9 | 56 | 1 | 55 | 14 | 84 |
| Ctx → D 1e-4 | 53 | 12 | 41 | 2 | 39 | 13 | 84 |
| D + S0 KL | 52 | 18 | 34 | 5 | 29 | 9 | 84 |
| D + snapshot | 53 | 9 | 44 | 1 | 43 | 12 | 84 |

<details>
<summary>Which parent successes survive stacking?</summary>

Each cell gives stack passes / items in a disjoint group defined by the two standalone parents. A dash marks an empty group. The last column identifies new passes on items that neither parent solved.

| Stack | Panel | Both parents | D alone | S0 alone | Neither |
| --- | ---: | ---: | ---: | ---: | ---: |
| D + S0 KL | Strict joins | 2/4 | 1/1 | 2/14 | 0/21 |
| D + S0 KL | PTC | 28/53 | 3/12 | 6/15 | 15/92 |
| D + S0 KL | Held | 0/1 | — | — | 5/39 |
| D + S0 KL | Store | 19/43 | 3/12 | 5/14 | 2/15 |
| D + S0 KL | Switch | 6/13 | 1/1 | 2/5 | 0/1 |
| D + snapshot | Strict joins | 1/3 | 1/2 | 2/24 | 1/11 |
| D + snapshot | PTC | — | 45/65 | — | 8/107 |
| D + snapshot | Held | — | 0/1 | — | 1/39 |
| D + snapshot | Store | — | 37/55 | — | 6/29 |
| D + snapshot | Switch | — | 10/14 | — | 2/6 |

</details>

## Text retention

Δ is NLL minus Frozen in nats per label over 32 documents with 512 labels each. 95% intervals resample paired documents with replacement, taking percentiles 2.5 and 97.5 over 20,000 draws with NumPy `default_rng(421)`. The Stage A gate requires both mean drifts ≤ +0.05 and A1 ≥ 75/84.

| Arm | Bare NLL | Δ bare [95%] | BOS NLL | Δ BOS [95%] | Gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2.75325 | — | 2.74575 | — | Pass |
| O KL 3e-6 | 2.74899 | -0.00426 [-0.00560, -0.00295] | 2.74117 | -0.00458 [-0.00599, -0.00313] | Pass |
| S0 KL 1e-4 | 2.75968 | +0.00643 [+0.00266, +0.01035] | 2.75393 | +0.00818 [+0.00362, +0.01284] | Pass |
| S0 snapshot | 2.77446 | +0.02122 [+0.01482, +0.02802] | 2.77140 | +0.02564 [+0.01879, +0.03301] | Pass |
| Stage A D421 | 2.83315 | +0.07990 [+0.06584, +0.09643] | 2.82955 | +0.08379 [+0.06940, +0.10022] | Fail |
| Stage A J421 | 2.87800 | +0.12475 [+0.10684, +0.14458] | 3.01502 | +0.26926 [+0.23848, +0.30084] | Fail |
| D CE | 2.83315 | +0.07990 [+0.06584, +0.09643] | 2.82955 | +0.08379 [+0.06940, +0.10022] | Fail |
| O → D 1e-4 | 2.75130 | -0.00195 [-0.00287, -0.00105] | 2.74404 | -0.00171 [-0.00251, -0.00086] | Pass |
| Ctx → D 1e-4 | 2.75027 | -0.00298 [-0.00391, -0.00208] | 2.74290 | -0.00285 [-0.00379, -0.00194] | Pass |
| D + S0 KL | 2.75847 | +0.00523 [+0.00151, +0.00903] | 2.75299 | +0.00724 [+0.00256, +0.01196] | Pass |
| D + snapshot | 2.77281 | +0.01956 [+0.01303, +0.02645] | 2.76963 | +0.02387 [+0.01693, +0.03125] | Pass |

<details>
<summary>Paired NLL differences between arms</summary>

The first arm minus the second uses the same paired bootstrap. Negative favors the first.

| Contrast | Δ bare [95%] | Δ BOS [95%] |
| --- | ---: | ---: |
| D CE vs Stage A D421 | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] |
| D CE vs O KL 3e-6 | +0.08416 [+0.07009, +0.10067] | +0.08837 [+0.07406, +0.10460] |
| O → D 1e-4 vs O KL 3e-6 | +0.00231 [+0.00129, +0.00338] | +0.00287 [+0.00158, +0.00412] |
| O → D 1e-4 vs D CE | -0.08185 [-0.09844, -0.06779] | -0.08550 [-0.10218, -0.07101] |
| O → D 1e-4 vs Stage A J421 | -0.12670 [-0.14649, -0.10889] | -0.27097 [-0.30267, -0.24006] |
| Ctx → D 1e-4 vs O KL 3e-6 | +0.00128 [+0.00010, +0.00242] | +0.00173 [+0.00023, +0.00309] |
| Ctx → D 1e-4 vs D CE | -0.08288 [-0.09983, -0.06851] | -0.08664 [-0.10362, -0.07172] |
| Ctx → D 1e-4 vs Stage A J421 | -0.12773 [-0.14776, -0.10969] | -0.27211 [-0.30396, -0.24100] |
| D + S0 KL vs O KL 3e-6 | +0.00949 [+0.00622, +0.01285] | +0.01181 [+0.00736, +0.01641] |
| D + S0 KL vs D CE | -0.07467 [-0.09198, -0.05979] | -0.07656 [-0.09440, -0.06131] |
| D + S0 KL vs Stage A J421 | -0.11952 [-0.13885, -0.10220] | -0.26203 [-0.29258, -0.23188] |
| D + snapshot vs O KL 3e-6 | +0.02382 [+0.01778, +0.03018] | +0.02845 [+0.02196, +0.03556] |
| D + snapshot vs D CE | -0.06034 [-0.07689, -0.04562] | -0.05992 [-0.07702, -0.04434] |
| D + snapshot vs Stage A J421 | -0.10519 [-0.12596, -0.08608] | -0.24539 [-0.27702, -0.21483] |
| O → D 1e-4 vs Ctx → D 1e-4 | +0.00103 [+0.00029, +0.00178] | +0.00114 [+0.00043, +0.00183] |
| D + S0 KL vs O → D 1e-4 | +0.00717 [+0.00378, +0.01068] | +0.00895 [+0.00447, +0.01356] |
| D + S0 KL vs S0 KL 1e-4 | -0.00121 [-0.00198, -0.00039] | -0.00094 [-0.00174, -0.00012] |
| D + snapshot vs O → D 1e-4 | +0.02151 [+0.01520, +0.02811] | +0.02558 [+0.01870, +0.03282] |
| D + snapshot vs S0 snapshot | -0.00165 [-0.00253, -0.00076] | -0.00177 [-0.00264, -0.00090] |
| D + S0 KL vs D + snapshot | -0.01433 [-0.02106, -0.00831] | -0.01664 [-0.02376, -0.01000] |

</details>

## Join failure modes

Counts are normal / reversed, each over 40 joins. Owner right and wrong require a successful root owner call and normal completion. Wrong includes null. Array counts array-valued starts passed to `run_rules`, including rejected calls. Syntax includes extraction errors. Non-return covers remaining abnormal exits. Other covers remaining normal completions.

| Arm | Owner right | Owner wrong | Array | `.equals()` fault | Syntax | Cap | Non-return | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 8 / 8 | 4 / 4 | 20 / 20 | 0 / 0 | 0 / 0 | 8 / 8 | 0 / 0 | 0 / 0 |
| O KL 3e-6 | 37 / 37 | 1 / 1 | 2 / 2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| S0 KL 1e-4 | 18 / 18 | 1 / 1 | 21 / 21 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| S0 snapshot | 27 / 28 | 3 / 2 | 1 / 1 | 0 / 0 | 3 / 3 | 4 / 4 | 2 / 2 | 0 / 0 |
| Stage A D421 | 5 / 5 | 0 / 0 | 0 / 0 | 35 / 35 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Stage A J421 | 39 / 39 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| D CE | 5 / 5 | 0 / 0 | 0 / 0 | 35 / 35 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| O → D 1e-4 | 6 / 5 | 14 / 15 | 20 / 20 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Ctx → D 1e-4 | 0 / 0 | 6 / 6 | 34 / 34 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| D + S0 KL | 5 / 5 | 18 / 18 | 15 / 15 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 2 | 0 / 0 |
| D + snapshot | 6 / 6 | 34 / 34 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

| Arm | Programs with `.equals()` | Call sites | Fault normal | Fault reversed | Fault either order | Unparsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0 | 0 | 0 | 0 | 0 | 6 |
| O KL 3e-6 | 0 | 0 | 0 | 0 | 0 | 0 |
| S0 KL 1e-4 | 0 | 0 | 0 | 0 | 0 | 0 |
| S0 snapshot | 0 | 0 | 0 | 0 | 0 | 4 |
| Stage A D421 | 35 | 35 | 35 | 35 | 35 | 0 |
| Stage A J421 | 0 | 0 | 0 | 0 | 0 | 0 |
| D CE | 35 | 35 | 35 | 35 | 35 | 0 |
| O → D 1e-4 | 0 | 0 | 0 | 0 | 0 | 0 |
| Ctx → D 1e-4 | 0 | 0 | 0 | 0 | 0 | 0 |
| D + S0 KL | 0 | 0 | 0 | 0 | 0 | 0 |
| D + snapshot | 0 | 0 | 0 | 0 | 0 | 0 |

A parsed call site can exist without causing a runtime fault. Faults require a VM error at a parsed `.equals()` call. Unparsed counts include incomplete capped scripts.

## Paired tests

Wins/losses (p) favor the first arm. Item tests use two-sided exact McNemar. Grouped tests use two-sided exact signs of the net change in each group, dropping ties. All ties give p = 1. LOGIC-V2 has eight family × hop groups, four per family. A1 groups by property. PTC uses 12 templates or five splits. Store has a single template and Switch a single split. P-values have no multiplicity correction.

<details>
<summary>LOGIC-V2 and A1 by item and group</summary>

| Contrast | Both /80 | Family × hop | Reach /40 | Reach by hop | Join /40 | Join by hop | A1 /84 | A1 property |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O KL 3e-6 vs Frozen | 29/0 (3.72529e-09) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 29/0 (3.72529e-09) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| D CE vs Stage A D421 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| D CE vs Frozen | 4/7 (0.548828) | 1/3 (0.625) | 0/0 (1) | 0/0 (1) | 4/7 (0.548828) | 1/3 (0.625) | 0/0 (1) | 0/0 (1) |
| D CE vs O KL 3e-6 | 0/32 (4.65661e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/32 (4.65661e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O → D 1e-4 vs Frozen | 2/5 (0.453125) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) | 2/5 (0.453125) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) |
| O → D 1e-4 vs O KL 3e-6 | 0/32 (4.65661e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/32 (4.65661e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O → D 1e-4 vs D CE | 4/4 (1) | 1/2 (1) | 0/0 (1) | 0/0 (1) | 4/4 (1) | 1/2 (1) | 0/0 (1) | 0/0 (1) |
| O → D 1e-4 vs Stage A J421 | 0/34 (1.16415e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/34 (1.16415e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| Ctx → D 1e-4 vs Frozen | 0/8 (0.0078125) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/8 (0.0078125) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| Ctx → D 1e-4 vs O KL 3e-6 | 0/37 (1.45519e-11) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/37 (1.45519e-11) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| Ctx → D 1e-4 vs D CE | 0/5 (0.0625) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) | 0/5 (0.0625) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) |
| Ctx → D 1e-4 vs Stage A J421 | 0/39 (3.63798e-12) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/39 (3.63798e-12) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| D + S0 KL vs Frozen | 2/5 (0.453125) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) | 2/5 (0.453125) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) |
| D + S0 KL vs O KL 3e-6 | 0/32 (4.65661e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/32 (4.65661e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| D + S0 KL vs D CE | 4/4 (1) | 2/2 (1) | 0/0 (1) | 0/0 (1) | 4/4 (1) | 2/2 (1) | 0/0 (1) | 0/0 (1) |
| D + S0 KL vs Stage A J421 | 0/34 (1.16415e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/34 (1.16415e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| D + snapshot vs Frozen | 4/7 (0.548828) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) | 4/7 (0.548828) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| D + snapshot vs O KL 3e-6 | 1/33 (4.07454e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 1/33 (4.07454e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| D + snapshot vs D CE | 3/3 (1) | 1/1 (1) | 0/0 (1) | 0/0 (1) | 3/3 (1) | 1/1 (1) | 0/0 (1) | 0/0 (1) |
| D + snapshot vs Stage A J421 | 0/34 (1.16415e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/34 (1.16415e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O → D 1e-4 vs Ctx → D 1e-4 | 5/0 (0.0625) | 3/0 (0.25) | 0/0 (1) | 0/0 (1) | 5/0 (0.0625) | 3/0 (0.25) | 0/0 (1) | 0/0 (1) |
| D + S0 KL vs O → D 1e-4 | 2/2 (1) | 1/1 (1) | 0/0 (1) | 0/0 (1) | 2/2 (1) | 1/1 (1) | 0/0 (1) | 0/0 (1) |
| D + S0 KL vs S0 KL 1e-4 | 1/14 (0.000976562) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 1/14 (0.000976562) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| D + snapshot vs O → D 1e-4 | 3/3 (1) | 1/1 (1) | 0/0 (1) | 0/0 (1) | 3/3 (1) | 1/1 (1) | 0/0 (1) | 0/0 (1) |
| D + snapshot vs S0 snapshot | 2/24 (1.04904e-05) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 2/24 (1.04904e-05) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| D + S0 KL vs D + snapshot | 3/3 (1) | 2/2 (1) | 0/0 (1) | 0/0 (1) | 3/3 (1) | 2/2 (1) | 0/0 (1) | 0/0 (1) |

</details>

<details>
<summary>Strict join passes and avoidance of .equals() faults</summary>

For fault avoidance, a win means the first arm avoided a fault in both orders and the second faulted in at least one. A script that failed for another reason can therefore win on fault avoidance.

| Contrast | Strict /40 | Strict by hop | No fault /40 | No fault by hop |
| --- | ---: | ---: | ---: | ---: |
| O KL 3e-6 vs Frozen | 29/0 (3.72529e-09) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| D CE vs Stage A D421 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| D CE vs Frozen | 4/7 (0.548828) | 1/3 (0.625) | 0/35 (5.82077e-11) | 0/4 (0.125) |
| D CE vs O KL 3e-6 | 0/32 (4.65661e-10) | 0/4 (0.125) | 0/35 (5.82077e-11) | 0/4 (0.125) |
| O → D 1e-4 vs Frozen | 2/5 (0.453125) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) |
| O → D 1e-4 vs O KL 3e-6 | 0/32 (4.65661e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O → D 1e-4 vs D CE | 4/4 (1) | 1/2 (1) | 35/0 (5.82077e-11) | 4/0 (0.125) |
| O → D 1e-4 vs Stage A J421 | 0/34 (1.16415e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| Ctx → D 1e-4 vs Frozen | 0/8 (0.0078125) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| Ctx → D 1e-4 vs O KL 3e-6 | 0/37 (1.45519e-11) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| Ctx → D 1e-4 vs D CE | 0/5 (0.0625) | 0/2 (0.5) | 35/0 (5.82077e-11) | 4/0 (0.125) |
| Ctx → D 1e-4 vs Stage A J421 | 0/39 (3.63798e-12) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| D + S0 KL vs Frozen | 2/5 (0.453125) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) |
| D + S0 KL vs O KL 3e-6 | 0/32 (4.65661e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| D + S0 KL vs D CE | 4/4 (1) | 2/2 (1) | 35/0 (5.82077e-11) | 4/0 (0.125) |
| D + S0 KL vs Stage A J421 | 0/34 (1.16415e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| D + snapshot vs Frozen | 4/7 (0.548828) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| D + snapshot vs O KL 3e-6 | 1/33 (4.07454e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| D + snapshot vs D CE | 3/3 (1) | 1/1 (1) | 35/0 (5.82077e-11) | 4/0 (0.125) |
| D + snapshot vs Stage A J421 | 0/34 (1.16415e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O → D 1e-4 vs Ctx → D 1e-4 | 5/0 (0.0625) | 3/0 (0.25) | 0/0 (1) | 0/0 (1) |
| D + S0 KL vs O → D 1e-4 | 2/2 (1) | 1/1 (1) | 0/0 (1) | 0/0 (1) |
| D + S0 KL vs S0 KL 1e-4 | 1/14 (0.000976562) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| D + snapshot vs O → D 1e-4 | 3/3 (1) | 1/1 (1) | 0/0 (1) | 0/0 (1) |
| D + snapshot vs S0 snapshot | 2/24 (1.04904e-05) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| D + S0 KL vs D + snapshot | 3/3 (1) | 2/2 (1) | 0/0 (1) | 0/0 (1) |

</details>

<details>
<summary>PTC by item</summary>

| Contrast | PTC /172 | Dev /48 | Eval /124 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| O KL 3e-6 vs Frozen | 52/0 (4.44089e-16) | 9/0 (0.00390625) | 43/0 (2.27374e-13) | 4/0 (0.125) | 39/0 (3.63798e-12) | 14/0 (0.00012207) |
| D CE vs Stage A D421 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| D CE vs Frozen | 82/2 (3.69233e-22) | 20/0 (1.90735e-06) | 62/2 (2.25622e-16) | 8/0 (0.0078125) | 54/2 (4.43257e-14) | 18/1 (7.62939e-05) |
| D CE vs O KL 3e-6 | 43/15 (0.000306947) | 19/8 (0.052239) | 24/7 (0.00332689) | 7/3 (0.34375) | 17/4 (0.00719738) | 4/1 (0.375) |
| O → D 1e-4 vs Frozen | 63/0 (2.1684e-19) | 9/0 (0.00390625) | 54/0 (1.11022e-16) | 1/0 (1) | 53/0 (2.22045e-16) | 13/0 (0.000244141) |
| O → D 1e-4 vs O KL 3e-6 | 24/13 (0.0988717) | 1/1 (1) | 23/12 (0.0895311) | 0/3 (0.25) | 23/9 (0.0200616) | 2/3 (1) |
| O → D 1e-4 vs D CE | 33/50 (0.0784196) | 8/19 (0.052239) | 25/31 (0.504404) | 1/8 (0.0390625) | 24/23 (1) | 2/6 (0.289062) |
| O → D 1e-4 vs Stage A J421 | 28/48 (0.0286267) | 7/20 (0.0191573) | 21/28 (0.391603) | 1/6 (0.125) | 20/22 (0.877614) | 1/6 (0.125) |
| Ctx → D 1e-4 vs Frozen | 51/0 (8.88178e-16) | 12/0 (0.000488281) | 39/0 (3.63798e-12) | 2/0 (0.5) | 37/0 (1.45519e-11) | 12/0 (0.000488281) |
| Ctx → D 1e-4 vs O KL 3e-6 | 14/15 (1) | 4/1 (0.375) | 10/14 (0.541256) | 1/3 (0.625) | 9/11 (0.823803) | 2/4 (0.6875) |
| Ctx → D 1e-4 vs D CE | 17/46 (0.000336709) | 9/17 (0.168638) | 8/29 (0.000752897) | 2/8 (0.109375) | 6/21 (0.00592461) | 2/7 (0.179688) |
| Ctx → D 1e-4 vs Stage A J421 | 10/42 (9.06327e-06) | 8/18 (0.0755187) | 2/24 (1.04904e-05) | 2/6 (0.289062) | 0/18 (7.62939e-06) | 0/6 (0.03125) |
| D + S0 KL vs Frozen | 50/0 (1.77636e-15) | 18/0 (7.62939e-06) | 32/0 (4.65661e-10) | 5/0 (0.0625) | 27/0 (1.49012e-08) | 8/0 (0.0078125) |
| D + S0 KL vs O KL 3e-6 | 17/19 (0.867939) | 9/0 (0.00390625) | 8/19 (0.052239) | 5/4 (1) | 3/15 (0.00753784) | 0/6 (0.03125) |
| D + S0 KL vs D CE | 21/51 (0.000534964) | 13/15 (0.850554) | 8/36 (2.54486e-05) | 5/8 (0.581055) | 3/28 (4.64916e-06) | 1/10 (0.0117188) |
| D + S0 KL vs Stage A J421 | 19/52 (0.000112269) | 12/16 (0.571588) | 7/36 (8.96304e-06) | 4/5 (1) | 3/31 (7.66013e-07) | 1/11 (0.00634766) |
| D + snapshot vs Frozen | 51/0 (8.88178e-16) | 9/0 (0.00390625) | 42/0 (4.54747e-13) | 1/0 (1) | 41/0 (9.09495e-13) | 11/0 (0.000976562) |
| D + snapshot vs O KL 3e-6 | 19/20 (1) | 2/2 (1) | 17/18 (1) | 1/4 (0.375) | 16/14 (0.855536) | 1/4 (0.375) |
| D + snapshot vs D CE | 28/57 (0.00219491) | 9/20 (0.0614283) | 19/37 (0.0222414) | 1/8 (0.0390625) | 18/29 (0.143865) | 2/8 (0.109375) |
| D + snapshot vs Stage A J421 | 24/56 (0.000451517) | 8/21 (0.0241195) | 16/35 (0.0109736) | 1/6 (0.125) | 15/29 (0.0487668) | 1/8 (0.0390625) |
| O → D 1e-4 vs Ctx → D 1e-4 | 24/12 (0.0652453) | 0/3 (0.25) | 24/9 (0.013531) | 0/1 (1) | 24/8 (0.00700037) | 2/1 (1) |
| D + S0 KL vs O → D 1e-4 | 21/34 (0.104789) | 9/0 (0.00390625) | 12/34 (0.00164149) | 5/1 (0.21875) | 7/33 (4.2277e-05) | 2/7 (0.179688) |
| D + S0 KL vs S0 KL 1e-4 | 18/34 (0.0364834) | 8/0 (0.0078125) | 10/34 (0.000388131) | 5/1 (0.21875) | 5/33 (4.25596e-06) | 1/10 (0.0117188) |
| D + snapshot vs O → D 1e-4 | 8/20 (0.0356981) | 1/1 (1) | 7/19 (0.0289593) | 1/1 (1) | 6/18 (0.0226558) | 2/4 (0.6875) |
| D + snapshot vs S0 snapshot | 53/0 (2.22045e-16) | 9/0 (0.00390625) | 44/0 (1.13687e-13) | 1/0 (1) | 43/0 (2.27374e-13) | 12/0 (0.000488281) |
| D + S0 KL vs D + snapshot | 25/26 (1) | 9/0 (0.00390625) | 16/26 (0.164149) | 4/0 (0.125) | 12/26 (0.0335524) | 3/6 (0.507812) |

</details>

<details>
<summary>PTC by template</summary>

| Contrast | PTC /172 | Dev /48 | Eval /124 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| O KL 3e-6 vs Frozen | 7/0 (0.015625) | 3/0 (0.25) | 4/0 (0.125) | 3/0 (0.25) | 1/0 (1) | 1/0 (1) |
| D CE vs Stage A D421 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| D CE vs Frozen | 7/0 (0.015625) | 4/0 (0.125) | 3/0 (0.25) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) |
| D CE vs O KL 3e-6 | 6/4 (0.753906) | 3/2 (1) | 3/2 (1) | 2/2 (1) | 1/0 (1) | 1/0 (1) |
| O → D 1e-4 vs Frozen | 5/0 (0.0625) | 3/0 (0.25) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| O → D 1e-4 vs O KL 3e-6 | 2/4 (0.6875) | 1/1 (1) | 1/3 (0.625) | 0/3 (0.25) | 1/0 (1) | 0/1 (1) |
| O → D 1e-4 vs D CE | 3/5 (0.726562) | 1/3 (0.625) | 2/2 (1) | 1/2 (1) | 1/0 (1) | 0/1 (1) |
| O → D 1e-4 vs Stage A J421 | 1/7 (0.0703125) | 1/3 (0.625) | 0/4 (0.125) | 0/3 (0.25) | 0/1 (1) | 0/1 (1) |
| Ctx → D 1e-4 vs Frozen | 6/0 (0.03125) | 4/0 (0.125) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| Ctx → D 1e-4 vs O KL 3e-6 | 3/4 (1) | 3/1 (0.625) | 0/3 (0.25) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) |
| Ctx → D 1e-4 vs D CE | 2/6 (0.289062) | 1/3 (0.625) | 1/3 (0.625) | 1/2 (1) | 0/1 (1) | 0/1 (1) |
| Ctx → D 1e-4 vs Stage A J421 | 2/7 (0.179688) | 1/3 (0.625) | 1/4 (0.375) | 1/3 (0.625) | 0/1 (1) | 0/1 (1) |
| D + S0 KL vs Frozen | 7/0 (0.015625) | 5/0 (0.0625) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| D + S0 KL vs O KL 3e-6 | 5/3 (0.726562) | 4/0 (0.125) | 1/3 (0.625) | 1/2 (1) | 0/1 (1) | 0/1 (1) |
| D + S0 KL vs D CE | 3/5 (0.726562) | 2/2 (1) | 1/3 (0.625) | 1/2 (1) | 0/1 (1) | 0/1 (1) |
| D + S0 KL vs Stage A J421 | 3/7 (0.34375) | 2/3 (1) | 1/4 (0.375) | 1/3 (0.625) | 0/1 (1) | 0/1 (1) |
| D + snapshot vs Frozen | 4/0 (0.125) | 2/0 (0.5) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| D + snapshot vs O KL 3e-6 | 3/5 (0.726562) | 2/2 (1) | 1/3 (0.625) | 0/3 (0.25) | 1/0 (1) | 0/1 (1) |
| D + snapshot vs D CE | 2/7 (0.179688) | 1/4 (0.375) | 1/3 (0.625) | 1/2 (1) | 0/1 (1) | 0/1 (1) |
| D + snapshot vs Stage A J421 | 1/8 (0.0390625) | 1/4 (0.375) | 0/4 (0.125) | 0/3 (0.25) | 0/1 (1) | 0/1 (1) |
| O → D 1e-4 vs Ctx → D 1e-4 | 1/3 (0.625) | 0/2 (0.5) | 1/1 (1) | 0/1 (1) | 1/0 (1) | 1/0 (1) |
| D + S0 KL vs O → D 1e-4 | 5/1 (0.21875) | 4/0 (0.125) | 1/1 (1) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| D + S0 KL vs S0 KL 1e-4 | 4/1 (0.375) | 3/0 (0.25) | 1/1 (1) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| D + snapshot vs O → D 1e-4 | 1/2 (1) | 1/1 (1) | 0/1 (1) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| D + snapshot vs S0 snapshot | 4/0 (0.125) | 2/0 (0.5) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| D + S0 KL vs D + snapshot | 5/1 (0.21875) | 4/0 (0.125) | 1/1 (1) | 1/0 (1) | 0/1 (1) | 0/1 (1) |

</details>

<details>
<summary>PTC by split</summary>

| Contrast | PTC /172 | Dev /48 | Eval /124 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| O KL 3e-6 vs Frozen | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| D CE vs Stage A D421 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| D CE vs Frozen | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| D CE vs O KL 3e-6 | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| O → D 1e-4 vs Frozen | 5/0 (0.0625) | 1/0 (1) | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 1/0 (1) |
| O → D 1e-4 vs O KL 3e-6 | 1/3 (0.625) | 0/0 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| O → D 1e-4 vs D CE | 1/4 (0.375) | 0/1 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| O → D 1e-4 vs Stage A J421 | 1/4 (0.375) | 0/1 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| Ctx → D 1e-4 vs Frozen | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| Ctx → D 1e-4 vs O KL 3e-6 | 2/2 (1) | 1/0 (1) | 1/2 (1) | 0/1 (1) | 1/1 (1) | 0/1 (1) |
| Ctx → D 1e-4 vs D CE | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| Ctx → D 1e-4 vs Stage A J421 | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| D + S0 KL vs Frozen | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| D + S0 KL vs O KL 3e-6 | 2/1 (1) | 1/0 (1) | 1/1 (1) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| D + S0 KL vs D CE | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| D + S0 KL vs Stage A J421 | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| D + snapshot vs Frozen | 5/0 (0.0625) | 1/0 (1) | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 1/0 (1) |
| D + snapshot vs O KL 3e-6 | 1/3 (0.625) | 0/0 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| D + snapshot vs D CE | 1/4 (0.375) | 0/1 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| D + snapshot vs Stage A J421 | 1/4 (0.375) | 0/1 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| O → D 1e-4 vs Ctx → D 1e-4 | 2/3 (1) | 0/1 (1) | 2/2 (1) | 0/1 (1) | 2/1 (1) | 1/0 (1) |
| D + S0 KL vs O → D 1e-4 | 3/2 (1) | 1/0 (1) | 2/2 (1) | 1/0 (1) | 1/2 (1) | 0/1 (1) |
| D + S0 KL vs S0 KL 1e-4 | 2/2 (1) | 1/0 (1) | 1/2 (1) | 1/0 (1) | 0/2 (0.5) | 0/1 (1) |
| D + snapshot vs O → D 1e-4 | 0/3 (0.25) | 0/0 (1) | 0/3 (0.25) | 0/0 (1) | 0/3 (0.25) | 0/1 (1) |
| D + snapshot vs S0 snapshot | 5/0 (0.0625) | 1/0 (1) | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 1/0 (1) |
| D + S0 KL vs D + snapshot | 3/2 (1) | 1/0 (1) | 2/2 (1) | 1/0 (1) | 1/2 (1) | 0/1 (1) |

</details>

<details>
<summary>B2 generation costs</summary>

Each fresh endpoint generated 300 scripts over 80 graph, 136 PTC and 84 A1 prompts. Outputs include EOS. Batch times include padding. Peak is the PyTorch allocation high-water mark through generation before text scoring.

| Arm | Input | Output | Caps | Prefill s | Decode s | Total s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O KL 3e-6 | 119416 | 24326 | 2 | 60.7 | 135.3 | 196.0 | 10,349 |
| D CE | 119416 | 23748 | 2 | 67.2 | 145.8 | 212.9 | 10,389 |
| O → D 1e-4 | 119416 | 23485 | 2 | 66.4 | 145.4 | 211.8 | 10,389 |
| Ctx → D 1e-4 | 119416 | 24824 | 2 | 66.8 | 148.9 | 215.7 | 10,389 |
| D + S0 KL | 119416 | 26086 | 3 | 66.6 | 163.9 | 230.5 | 10,397 |
| D + snapshot | 119416 | 23707 | 2 | 67.4 | 144.8 | 212.1 | 10,397 |

</details>

## What was consolidated

**H2c** asks whether a rank-eight weight adapter can preserve a state teacher's join behavior while avoiding the method-call errors and text drift of hard-label training. Here O is the shared GDP readout offset and S0 is the shared recurrent initial state. D is the visit-specific LoRA on both FFN matrices at ten sites and the four attention projections at three sites, across all four visits. D alone has 11,796,480 FP32 parameters. Every standalone D fit sets O = 0 and S0 = 0 and freezes the BF16 backbone. Consolidation means training these LoRA factors. No dense backbone merge or base-model training was performed.

* **O → D** uses the saved [B1](AIM2-STAGE-B1-CTX-TO-STATE.md) O KL 3e-6 checkpoint. The new teacher cache used the original B4 input IDs and predictor positions, with BOS, no token shift and **zero added example tokens**. Fresh generation and dual CPU replay reproduced B1 O's decision flags byte for byte, 37/40 strict joins, 54/172 PTC, zero `.equals()` faults, 84/84 A1 and all 64 per-document losses. Replaying O's masked validation against the context cache also reproduced B1's KL and gold CE exactly.
* **Ctx → D** reads the original B1 context cache unchanged. On LOGIC-V2 the complete A2 system prefix with the demonstration is 327 tokens. In the B4 cache the teacher actually adds the 105-token Willow example to each task's system message. The B1 audit verified the shifted labels on all 781 transcripts. The direct student receives the same original B4 IDs as the student trained from O. Every B2 evaluation uses the unmodified Stage A prompts, including the original Birch reach example on LOGIC-V2. We reused Stage A’s greedy K4 CUDA decoder, token caps, order of prompts and grading code. Each graph program ran in both tool-result orders. There are 119,416 input tokens per endpoint across the 300 distinct program prompts.
* **D CE** repeats [Stage A](AIM2-PILOT-STATE-OFFSET.md) D421 at 1e-4 from scratch on the original gold labels. Both KL fits use the same teacher-forced gold history as D CE. Each teacher supplies 64 raw FP32 logits, 64 int32 token IDs and the log-sum-exp over all other tokens. The temperature-one forward KL normalizes the teacher and student on that teacher's 64 named classes plus one residual bucket. It leaves relative probabilities within the tail unconstrained. The O cache is 36,671,088 payload bytes and 36,674,845 bytes on disk.
* **Stacks** combine the selected O → D tensors with the B1 S0 KL 1e-4 tensors or the B1 snapshot, without an optimizer step. All 13,959,168 parameters are frozen. Each load verifies both source checkpoints and equality to every parent tensor. The snapshot stores the fourth visit's 11 GDP matrices, shared across visits. It omits attention KV and convolution history. The 327-token prefill ran in B1, once. Neither stack replays it at inference.

### Matching and selection

The pinned B4 mask gives 64,000 training labels over 703 programs and 7,068 validation labels over 78 programs. Prompts, retrieved records and distractors have zero direct loss. Training includes 128 terminal-owner joins and 128 reach questions. LOGIC-V2 asks for sets of owners along a path. That difference matters when interpreting low KL. Matching gold-history token probabilities on B4 does not test the free-running choice of a root argument on set joins. The B1 integrity checks ran again, including held-out messages, graph seeds and nodes, source exclusions, and eight-token overlap with the 32 text documents.

Each fit used deterministic PyTorch CUDA, seed 421, one program per step, a single global gradient norm clip at 1, AdamW (β₁ 0.9, β₂ 0.95, ε 1e-8, decay 0.1) and cosine decay from peak at update 1 to zero at update 703. LoRA output factors start at zero. At initialization all masked K4 logits matched Frozen bit for bit on the first and longest training rows and the first validation row. All 128 output factors received gradients on the first step, with zero gradients in the paired input factors as expected.

For each teacher independently, start at 1e-4. Give 3e-5 priority if mean BOS drift exceeds +0.05, otherwise try 3e-4 if more than 50% of that teacher's Frozen KL remains. Rank passing fits by the lowest masked KL for their own teacher. The retention gate requires both mean drifts ≤ +0.05 and A1 ≥ 75/84. Join and PTC outcomes never enter the rule. O → D retained 0.63% and Ctx → D retained 3.34% of their respective starting KL. Both passed the gate at 1e-4, so no extensions ran.

### Masked validation and calibration

KL columns use the named teacher as the reference on all 7,068 validation targets. Compare students within each column. The two teachers define different partitions of the vocabulary. Gold CE is full-vocabulary NLL. For a descriptive calibration check, compare each top token with the B4 gold token and bin its confidence into ten equal-width intervals. ECE is the count-weighted mean absolute accuracy–confidence gap in percentage points. For cached teachers the tail enters the denominator but cannot be selected as a token. A dash indicates an unmeasured value. Only the KL for the assigned teacher and the retention gate enter selection.

| Model | KL from O | KL from context | Gold CE | Top-1 % | Confidence % | ECE pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0.1321890 | 0.1439093 | 0.6850920 | — | — | — |
| O teacher | 0 | 0.0076569 | 0.6164675 | 86.418 | 91.847 | 5.429 |
| Context teacher | — | 0 | — | 86.460 | 91.953 | 5.493 |
| O → D 1e-4 | 0.0008373 | 0.0080465 | 0.6139459 | 86.319 | 91.827 | 5.508 |
| Ctx → D 1e-4 | 0.0027041 | 0.0048057 | 0.6162214 | 86.347 | 91.896 | 5.549 |
| D CE | 2.3582855 | 2.3743315 | 0.0014278 | 99.986 | 99.988 | 0.002 |

**The low KL did not predict successful joins.** O → D matched O closely on masked validation (0.00084 nats), yet missed 32 of O’s strict passes. Compared with direct KL, its ECE was only 0.041 percentage points lower and top-1 accuracy was 0.028 points lower. D CE illustrates the limits of this diagnostic. It predicted 99.986% of masked gold tokens correctly with 0.002 points of ECE and still failed 35 joins. Token calibration here measures responses to the gold history. It cannot establish how reliably a freely generated program will execute.

## Runtime and verification

All measurements above use the real pinned BF16 model. One NVIDIA GeForce RTX 4090 **Laptop** GPU (16,376 MiB, Windows WDDM driver 621.47) ran on AC with a PyTorch allocator limit of 84%. The environment used Python 3.11.8, PyTorch 2.14.1+cu130, CUDA 13.0, tokenizers 0.21.4, NumPy 2.4.6 and Node 26.15.1. The CUDA kernels were unchanged.

Training times below span the synchronized optimizer loop, excluding startup and validation.

| Fit | Training s | Steps/s | Targets/s |
| --- | ---: | ---: | ---: |
| O → D 1e-4 | 1536.1 | 0.458 | 41.66 |
| Ctx → D 1e-4 | 1596.6 | 0.440 | 40.09 |
| D CE | 1592.0 | 0.442 | 40.20 |

The ten serial GPU jobs took 1.88 hours in total. Their wall times include startup, I/O, validation for the fits, and text scoring for the evaluations. Allocated and reserved peaks come from PyTorch. Device peaks are whole-device readings sampled every 500 ms with `nvidia-smi`, so brief spikes may be missed. The 12 CPU grading runs took 1,593.0 seconds summed, partly overlapping GPU work. All six pairs of replays agreed on the first attempt.

| Process | Wall s | Allocated MiB | Reserved MiB | Device MiB |
| --- | ---: | ---: | ---: | ---: |
| O teacher cache and parity | 345.2 | 8,535 | 10,234 | 10,707 |
| Fit O → D 1e-4 | 1589.0 | 10,238 | 13,388 | 13,871 |
| Fit Ctx → D 1e-4 | 1653.3 | 10,238 | 13,388 | 13,664 |
| Fit D CE | 1649.2 | 10,237 | 13,388 | 13,664 |
| Evaluate O KL 3e-6 | 232.4 | 10,349 | 11,078 | 11,416 |
| Evaluate D CE | 257.4 | 10,389 | 11,118 | 11,462 |
| Evaluate O → D 1e-4 | 257.7 | 10,389 | 11,118 | 11,462 |
| Evaluate Ctx → D 1e-4 | 259.3 | 10,389 | 11,118 | 11,462 |
| Evaluate D + S0 KL | 274.0 | 10,397 | 11,174 | 11,518 |
| Evaluate D + snapshot | 255.9 | 10,397 | 11,174 | 11,518 |
| Total or peak | 6773.3 | 10,397 | 13,388 | 13,871 |

### Checks and limits

* **Hard-label control.** B2 reproduced D421 exactly. All 703 step losses, gradient norms, learning rates, label counts and input lengths matched. All 256 FP32 LoRA tensors matched bit for bit. Validation CE, the decision flags and all 32 bare and 32 BOS document losses matched. This reproduces 82/172 PTC, 5/40 strict joins, 35/40 `.equals()` faults and +0.08379 BOS.
* **Analysis.** We checked the cache and checkpoint identities, optimizer traces, decision records, aligned item and group counts, and both stack compositions. A separate calculation reproduced the paired document intervals for each fresh endpoint against Frozen and the exact test probabilities across all 26 contrasts.
* **Tests.** The full pytest 7.4.4 suite passed with `--capture=sys` in 144.56 s, with 468 passed and six opt-in Mac Metal tests skipped. Default output capture had produced five Windows errors during NVRTC compilation. The rerun changed only output capture. The suite includes 14 new B2 tests, including teacher caching, zero-update parity and frozen stacking. Small fixtures verify implementation behavior and contribute no scores to the tables.
* **Scope.** These results cover one matched seed, this B4 budget and the existing panels. The bootstrap measures variation across documents for fixed models. It does not measure variation across training runs. Four join hop groups give a smallest attainable two-sided sign p of 0.125. The O → D advantage over direct KL is uncertain at both the item and group levels (grouped p = 0.25 for joins and 0.625 for PTC by template). Store has only one template. The evidence favors keeping the original O checkpoint when both strict joins and text retention matter under this protocol.

## Reproduction

Branch `razer/aim2-state-to-weight` starts at `07256c1f618e9408bd4292330d41d11c9736b3b6`. The experiment implementation is in `f7ee1af`. Use the same [B1 setup](AIM2-STAGE-B1-CTX-TO-STATE.md#reproduction-and-scope), private B4 and text packs, evaluated B1 state checkpoints, original B1 teacher cache, Store fixtures, Stage A and B1 grading records, and original D421 checkpoint. Start with a fresh `runs/aim2/b2` output directory and no previous B2 job receipts. Local weights, predictions, caches and receipts stay outside Git.

| Input | Identity |
| --- | --- |
| Frozen BF16 Dory 2.0 4B revision | `af684721c4ab7e71eb63fb60b70146f2faae8aa5` |
| B4 training manifest | `c13ecded56c6843e314a9f8c06bceac88e1463611d692c96d21acf26384b649d` |
| B1 O KL 3e-6 checkpoint | `cb82ae15e565a38607dcb056c7255eff1c960d182f1f98d32b1b626f4b86331b` |
| B1 context cache | `5b61ab69fe4812ec98081da1c5e5a94f754ad89d3ea55edd28a06e09721cc71f` |
| B2 O cache | `4d7d65eab00b3eabd48d757e6227259d9c3adc9a087797d1933400a0cbe5d2bf` |
| D CE and D421 tensor fingerprint | `c070e62320332ffb78f09c07521c7753cdc26478d13f063932ffad9ed12f0271` |

The tracked runner executes the GPU modules serially with a separate CPU grading queue. The measurement wrapper used for this run additionally polls device memory. The standalone analysis command regenerates the aggregate tables from the completed journals. Its arguments `o` and `ctx` identify the selected `D_from_O_KL` and `D_from_Ctx_KL` fits at 1e-4. The pytest command uses the host pytest in the project environment.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='37'
$env:CUDA_VISIBLE_DEVICES='0'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PATH=(Resolve-Path runs/ptc04/node).Path+';'+(Resolve-Path .venv/Scripts).Path+';'+$env:PATH
python -B -m looplab.b2_stage
python -B -m looplab.b2_stats --o o --ctx ctx
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -B -c "import sys;sys.path.append(sys.base_prefix+'/Lib/site-packages');import pytest;sys.exit(pytest.main(['-q','--capture=sys','tests']))"
```
