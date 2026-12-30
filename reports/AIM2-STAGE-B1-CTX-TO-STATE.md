# Aim 2 · Pilot 1 · B1 · Context to state on Dory K4

**The readout offset O at 3e-6 recovered 29 of the teacher's 32 additional joins, with no losses against Frozen.** It passed **37/40** joins in both tool result orders with no owner example at inference. Frozen passed 8, the in-context teacher 40 and the zero-training snapshot 27. O's text drift was −0.00426 bare and −0.00458 BOS. This was the strongest join result observed among the students. It is an exploratory result on this panel.

**The primary S0 fit traded join accuracy for retention.** Against matched gold CE, top-64 KL reduced drift by 0.12836 nats bare and 0.33570 BOS. It solved 18 joins against CE's 31, with five gains and 18 losses (exact p = 0.0106). It gained 20 PTC passes. All four KL fits passed the Stage A retention screen. CE failed it.

**SO had the lowest validation KL and passed only 9 joins.** All 31 failures supplied an array where the tool expected one root package. S0 KL made that error 21 times and O at 3e-6 twice. All eight new endpoints retained 40/40 reach and 84/84 A1. No student reached the teacher's 40/40 joins. The results support partial transfer to a state-only adapter. O adds a readout on each visit, so its success alone does not show that the recurrent initial state stores the demonstration.

## How far did it transfer?

* **S0 KL** rose from Frozen's 2/172 PTC to 68, versus 48 for Stage A S0. It reached 57/84 Store and 18/20 Switch. **SO KL** reached 47 PTC, 34 Store and 12 Switch. Both passed **1/40 Held**, versus 0 Frozen and 2 Stage A S0. The PTC improvement was concentrated in Store. The data give little evidence for broad transfer to held-out procedures.
* **O at 3e-6** achieved 54 PTC and 4 Held. The same-rate Stage A offset achieved 49 and 1, with 24 joins. Against Stage A S0, O KL gained eight joins and lost two (p = 0.109). Against J421 it lost two joins and gained none (p = 0.5), and it trailed on PTC by 31 (14 wins, 45 losses). Its comparison with Frozen on joins gives item p = 3.73e-9 and grouped p = 0.125. Only four hop groups contribute to the grouped test. The comparisons do not establish equivalence with J421 or the teacher.
* **Snapshot** gained 21 joins and lost two versus Frozen, but passed 0 PTC. Its 27 joins exceeded S0 KL's 18 (16 gains, seven losses, p = 0.0931). The matched teacher reproduced 40/40 joins on CUDA. Frozen's 8/40 is the joint two-result-order baseline here. The Aim 1 audit's 9 and 11 used separate displayed orders on the Mac.

[Execution](#execution-and-transfer) · [Drift](#text-retention) · [Failures](#failure-analysis) · [Paired tests](#paired-program-tests) · [Snapshot](#what-the-snapshot-preserves) · [Training](#training-and-evaluation) · [Costs](#runtime-and-verification) · [Reproduction](#reproduction-and-scope)

## Execution and transfer

LOGIC-V2 requires one generated program to pass in both result orders. Strict joins also require a successful owner call at the root in both orders. Eval combines Held and Store. Switch requires both Store snapshots of a counterfactual to pass. A1 supplies the record. Stage A rows use the archived K4 seed 421 grades.

| Arm | Normal /80 | Reversed /80 | Both /80 | Reach /40 | Join /40 | Strict joins /40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 48 | 48 | 48 | 40 | 8 | 8 |
| Teacher | 80 | 80 | 80 | 40 | 40 | 40 |
| Snapshot | 67 | 68 | 67 | 40 | 27 | 27 |
| S0 KL 1e-4 | 58 | 58 | 58 | 40 | 18 | 18 |
| S0 CE | 71 | 71 | 71 | 40 | 31 | 31 |
| O KL 3e-6 | 77 | 77 | 77 | 40 | 37 | 37 |
| O KL 1e-5 | 73 | 74 | 73 | 40 | 33 | 33 |
| SO KL | 49 | 49 | 49 | 40 | 9 | 9 |
| Stage A S0 | 71 | 71 | 71 | 40 | 31 | 31 |
| Stage A J421 | 79 | 79 | 79 | 40 | 39 | 39 |
| Stage A O 3e-6 | 64 | 64 | 64 | 40 | 24 | 24 |
| Stage A SO421 | 79 | 80 | 79 | 40 | 39 | 39 |

| Arm | PTC /172 | Dev /48 | Eval /124 | Held /40 | Store /84 | Switch /20 | A1 /84 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2 | 0 | 2 | 0 | 2 | 1 | 84 |
| Teacher | 55 | 11 | 44 | 0 | 44 | 12 | 84 |
| Snapshot | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| S0 KL 1e-4 | 68 | 10 | 58 | 1 | 57 | 18 | 84 |
| S0 CE | 48 | 12 | 36 | 2 | 34 | 12 | 84 |
| O KL 3e-6 | 54 | 9 | 45 | 4 | 41 | 15 | 84 |
| O KL 1e-5 | 50 | 13 | 37 | 3 | 34 | 11 | 84 |
| SO KL | 47 | 12 | 35 | 1 | 34 | 12 | 84 |
| Stage A S0 | 48 | 12 | 36 | 2 | 34 | 12 | 84 |
| Stage A J421 | 85 | 22 | 63 | 6 | 57 | 19 | 84 |
| Stage A O 3e-6 | 49 | 16 | 33 | 1 | 32 | 12 | 84 |
| Stage A SO421 | 39 | 12 | 27 | 3 | 24 | 7 | 84 |

## Text retention

Δ is NLL in nats per label minus Frozen over the same 32 documents, 512 labels each. Intervals use 20,000 paired document bootstrap draws with NumPy `default_rng(421)` and the 2.5th and 97.5th percentiles. The Stage A gate requires both mean changes ≤ +0.05 and A1 ≥ 75/84.

| Arm | Bare NLL | Δ bare [95%] | BOS NLL | Δ BOS [95%] | Gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2.75325 | — | 2.74575 | — | Pass |
| Teacher | 2.92435 | +0.17110 [+0.15034, +0.19279] | 2.90922 | +0.16347 [+0.14427, +0.18335] | Fail |
| Snapshot | 2.77446 | +0.02122 [+0.01482, +0.02802] | 2.77140 | +0.02564 [+0.01879, +0.03301] | Pass |
| S0 KL 1e-4 | 2.75968 | +0.00643 [+0.00266, +0.01035] | 2.75393 | +0.00818 [+0.00362, +0.01284] | Pass |
| S0 CE | 2.88804 | +0.13479 [+0.11049, +0.16111] | 3.08963 | +0.34388 [+0.30829, +0.38014] | Fail |
| O KL 3e-6 | 2.74899 | -0.00426 [-0.00560, -0.00295] | 2.74117 | -0.00458 [-0.00599, -0.00313] | Pass |
| O KL 1e-5 | 2.74916 | -0.00409 [-0.00600, -0.00214] | 2.74099 | -0.00476 [-0.00664, -0.00290] | Pass |
| SO KL | 2.75386 | +0.00061 [-0.00272, +0.00404] | 2.74674 | +0.00099 [-0.00276, +0.00467] | Pass |
| Stage A S0 | 2.88804 | +0.13479 [+0.11049, +0.16111] | 3.08963 | +0.34388 [+0.30829, +0.38014] | Fail |
| Stage A J421 | 2.87800 | +0.12475 [+0.10684, +0.14458] | 3.01502 | +0.26926 [+0.23848, +0.30084] | Fail |
| Stage A O 3e-6 | 2.83216 | +0.07891 [+0.06892, +0.08962] | 2.82756 | +0.08181 [+0.07089, +0.09341] | Fail |
| Stage A SO421 | 3.00583 | +0.25259 [+0.21440, +0.29272] | 3.31952 | +0.57377 [+0.52305, +0.62483] | Fail |

<details>
<summary>Paired differences in NLL between students and controls</summary>

The first arm minus the second uses the same paired bootstrap. Negative favors the first.

| Contrast | Δ bare [95%] | Δ BOS [95%] |
| --- | ---: | ---: |
| Snapshot vs S0 KL 1e-4 | +0.01478 [+0.00876, +0.02168] | +0.01747 [+0.01081, +0.02459] |
| S0 KL 1e-4 vs S0 CE | -0.12836 [-0.15403, -0.10505] | -0.33570 [-0.36979, -0.30230] |
| SO KL vs Stage A S0 | -0.13418 [-0.16011, -0.11048] | -0.34289 [-0.37772, -0.30872] |
| SO KL vs Stage A J421 | -0.12414 [-0.14402, -0.10619] | -0.26828 [-0.29944, -0.23742] |
| Snapshot vs Stage A S0 | -0.11358 [-0.14172, -0.08763] | -0.31823 [-0.35347, -0.28370] |
| Snapshot vs Stage A J421 | -0.10353 [-0.12419, -0.08451] | -0.24362 [-0.27521, -0.21289] |
| S0 KL 1e-4 vs Stage A S0 | -0.12836 [-0.15403, -0.10505] | -0.33570 [-0.36979, -0.30230] |
| S0 KL 1e-4 vs Stage A J421 | -0.11831 [-0.13753, -0.10102] | -0.26109 [-0.29156, -0.23096] |
| S0 CE vs Stage A S0 | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] |
| S0 CE vs Stage A J421 | +0.01005 [-0.01517, +0.03484] | +0.07461 [+0.03902, +0.11129] |
| O KL 3e-6 vs Stage A S0 | -0.13905 [-0.16571, -0.11449] | -0.34845 [-0.38473, -0.31284] |
| O KL 3e-6 vs Stage A J421 | -0.12901 [-0.14891, -0.11111] | -0.27384 [-0.30527, -0.24311] |
| O KL 1e-5 vs Stage A S0 | -0.13888 [-0.16569, -0.11411] | -0.34864 [-0.38490, -0.31309] |
| O KL 1e-5 vs Stage A J421 | -0.12884 [-0.14890, -0.11074] | -0.27403 [-0.30546, -0.24338] |
| O KL 3e-6 vs S0 KL 1e-4 | -0.01069 [-0.01414, -0.00735] | -0.01275 [-0.01741, -0.00835] |
| O KL 1e-5 vs S0 KL 1e-4 | -0.01052 [-0.01427, -0.00698] | -0.01294 [-0.01763, -0.00850] |
| SO KL vs S0 KL 1e-4 | -0.00582 [-0.00792, -0.00383] | -0.00719 [-0.00985, -0.00458] |
| O KL 3e-6 vs Stage A O 3e-6 | -0.08317 [-0.09390, -0.07321] | -0.08639 [-0.09789, -0.07547] |
| SO KL vs Stage A SO421 | -0.25198 [-0.29178, -0.21440] | -0.57278 [-0.62213, -0.52335] |

</details>

## Failure analysis

Each join column gives normal / reversed counts for 40 executions per order. Owner right and wrong require a successful root owner call and normal completion. Wrong includes null. Array counts array-valued starts to `run_rules`, including rejected calls. The `.equals()` column counts VM faults at parsed call sites. Syntax includes extraction failures. Non-return excludes caps and the preceding failures. Other covers remaining normal completions.

| Arm | Owner right | Owner wrong | Array | `.equals()` | Syntax | Cap | Non-return | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 8 / 8 | 4 / 4 | 20 / 20 | 0 / 0 | 0 / 0 | 8 / 8 | 0 / 0 | 0 / 0 |
| Teacher | 40 / 40 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Snapshot | 27 / 28 | 3 / 2 | 1 / 1 | 0 / 0 | 3 / 3 | 4 / 4 | 2 / 2 | 0 / 0 |
| S0 KL 1e-4 | 18 / 18 | 1 / 1 | 21 / 21 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| S0 CE | 31 / 31 | 2 / 2 | 0 / 0 | 4 / 4 | 0 / 0 | 0 / 0 | 3 / 3 | 0 / 0 |
| O KL 3e-6 | 37 / 37 | 1 / 1 | 2 / 2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| O KL 1e-5 | 33 / 34 | 5 / 4 | 2 / 2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| SO KL | 9 / 9 | 0 / 0 | 31 / 31 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Stage A S0 | 31 / 31 | 2 / 2 | 0 / 0 | 4 / 4 | 0 / 0 | 0 / 0 | 3 / 3 | 0 / 0 |
| Stage A J421 | 39 / 39 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Stage A O 3e-6 | 24 / 24 | 16 / 16 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Stage A SO421 | 39 / 40 | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

<details>
<summary>Stage A failure buckets by panel and order</summary>

Caps also count toward runtime or budget. Schema includes grounding failures. State includes minefield violations.

| Arm | Panel | Caps | Syntax | Runtime | Schema | State | Wrong | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | PTC | 4 | 79 | 12 | 49 | 22 | 8 | 2 |
| Frozen | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Frozen | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Frozen | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Frozen | Join normal | 8 | 0 | 8 | 20 | 0 | 4 | 8 |
| Frozen | Join reversed | 8 | 0 | 8 | 20 | 0 | 4 | 8 |
| Teacher | PTC | 3 | 21 | 14 | 56 | 8 | 18 | 55 |
| Teacher | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Teacher | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Teacher | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Teacher | Join normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Teacher | Join reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Snapshot | PTC | 6 | 113 | 14 | 25 | 18 | 2 | 0 |
| Snapshot | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Snapshot | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Snapshot | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Snapshot | Join normal | 4 | 3 | 4 | 3 | 0 | 3 | 27 |
| Snapshot | Join reversed | 4 | 3 | 4 | 3 | 0 | 2 | 28 |
| S0 KL 1e-4 | PTC | 4 | 6 | 27 | 30 | 12 | 29 | 68 |
| S0 KL 1e-4 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| S0 KL 1e-4 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0 KL 1e-4 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0 KL 1e-4 | Join normal | 0 | 0 | 0 | 21 | 0 | 1 | 18 |
| S0 KL 1e-4 | Join reversed | 0 | 0 | 0 | 21 | 0 | 1 | 18 |
| S0 CE | PTC | 0 | 8 | 49 | 48 | 16 | 3 | 48 |
| S0 CE | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| S0 CE | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0 CE | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| S0 CE | Join normal | 0 | 0 | 7 | 0 | 0 | 2 | 31 |
| S0 CE | Join reversed | 0 | 0 | 7 | 0 | 0 | 2 | 31 |
| O KL 3e-6 | PTC | 4 | 4 | 29 | 57 | 10 | 18 | 54 |
| O KL 3e-6 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| O KL 3e-6 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O KL 3e-6 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O KL 3e-6 | Join normal | 0 | 0 | 0 | 2 | 0 | 1 | 37 |
| O KL 3e-6 | Join reversed | 0 | 0 | 0 | 2 | 0 | 1 | 37 |
| O KL 1e-5 | PTC | 2 | 11 | 23 | 56 | 10 | 22 | 50 |
| O KL 1e-5 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| O KL 1e-5 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O KL 1e-5 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| O KL 1e-5 | Join normal | 0 | 0 | 0 | 2 | 0 | 5 | 33 |
| O KL 1e-5 | Join reversed | 0 | 0 | 0 | 2 | 0 | 4 | 34 |
| SO KL | PTC | 3 | 8 | 21 | 46 | 12 | 38 | 47 |
| SO KL | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| SO KL | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| SO KL | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| SO KL | Join normal | 0 | 0 | 0 | 31 | 0 | 0 | 9 |
| SO KL | Join reversed | 0 | 0 | 0 | 31 | 0 | 0 | 9 |
| Stage A S0 | PTC | 0 | 8 | 49 | 48 | 16 | 3 | 48 |
| Stage A S0 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Stage A S0 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Stage A S0 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Stage A S0 | Join normal | 0 | 0 | 7 | 0 | 0 | 2 | 31 |
| Stage A S0 | Join reversed | 0 | 0 | 7 | 0 | 0 | 2 | 31 |
| Stage A J421 | PTC | 3 | 5 | 44 | 28 | 8 | 2 | 85 |
| Stage A J421 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Stage A J421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Stage A J421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Stage A J421 | Join normal | 0 | 0 | 0 | 0 | 0 | 1 | 39 |
| Stage A J421 | Join reversed | 0 | 0 | 0 | 0 | 0 | 1 | 39 |
| Stage A O 3e-6 | PTC | 1 | 14 | 56 | 31 | 12 | 10 | 49 |
| Stage A O 3e-6 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Stage A O 3e-6 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Stage A O 3e-6 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Stage A O 3e-6 | Join normal | 0 | 0 | 0 | 0 | 0 | 16 | 24 |
| Stage A O 3e-6 | Join reversed | 0 | 0 | 0 | 0 | 0 | 16 | 24 |
| Stage A SO421 | PTC | 5 | 4 | 57 | 57 | 10 | 5 | 39 |
| Stage A SO421 | A1 | 0 | 0 | 0 | 0 | 0 | 0 | 84 |
| Stage A SO421 | Reach normal | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Stage A SO421 | Reach reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| Stage A SO421 | Join normal | 0 | 0 | 0 | 0 | 0 | 1 | 39 |
| Stage A SO421 | Join reversed | 0 | 0 | 0 | 0 | 0 | 0 | 40 |

</details>

## Paired program tests

Wins/losses (p) favor the first arm. Item tests use two-sided exact McNemar. Grouped tests use two-sided exact signs of net wins per group, dropping ties. All ties give p = 1. LOGIC-V2 uses eight family × hop groups, four per family. A1 groups by catalog property. PTC uses 12 procedure templates or five splits. Store shares one template and Switch uses one split. These exploratory tests have no multiplicity correction.

<details>
<summary>LOGIC-V2 and A1 by item and group</summary>

| Contrast | Both /80 | Family × hop | Reach /40 | Reach by hop | Join /40 | Join by hop | A1 /84 | A1 property |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher vs Frozen | 32/0 (4.65661e-10) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 32/0 (4.65661e-10) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| Snapshot vs Frozen | 21/2 (6.60419e-05) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 21/2 (6.60419e-05) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| Snapshot vs Teacher | 0/13 (0.000244141) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/13 (0.000244141) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| S0 KL 1e-4 vs Frozen | 13/3 (0.0212708) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 13/3 (0.0212708) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| S0 KL 1e-4 vs Teacher | 0/22 (4.76837e-07) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/22 (4.76837e-07) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| S0 CE vs Frozen | 26/3 (1.52364e-05) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 26/3 (1.52364e-05) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| S0 CE vs Teacher | 0/9 (0.00390625) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/9 (0.00390625) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O KL 3e-6 vs Frozen | 29/0 (3.72529e-09) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 29/0 (3.72529e-09) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| O KL 3e-6 vs Teacher | 0/3 (0.25) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) | 0/3 (0.25) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) |
| O KL 1e-5 vs Frozen | 26/1 (4.17233e-07) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 26/1 (4.17233e-07) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| O KL 1e-5 vs Teacher | 0/7 (0.015625) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) | 0/7 (0.015625) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| SO KL vs Frozen | 6/5 (1) | 2/2 (1) | 0/0 (1) | 0/0 (1) | 6/5 (1) | 2/2 (1) | 0/0 (1) | 0/0 (1) |
| SO KL vs Teacher | 0/31 (9.31323e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/31 (9.31323e-10) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| Snapshot vs S0 KL 1e-4 | 16/7 (0.0931396) | 3/1 (0.625) | 0/0 (1) | 0/0 (1) | 16/7 (0.0931396) | 3/1 (0.625) | 0/0 (1) | 0/0 (1) |
| S0 KL 1e-4 vs S0 CE | 5/18 (0.010622) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 5/18 (0.010622) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| SO KL vs Stage A S0 | 2/24 (1.04904e-05) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 2/24 (1.04904e-05) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| SO KL vs Stage A J421 | 0/30 (1.86265e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/30 (1.86265e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| Snapshot vs Stage A S0 | 7/11 (0.480682) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) | 7/11 (0.480682) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) |
| Snapshot vs Stage A J421 | 1/13 (0.00183105) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 1/13 (0.00183105) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| S0 KL 1e-4 vs Stage A S0 | 5/18 (0.010622) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 5/18 (0.010622) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| S0 KL 1e-4 vs Stage A J421 | 0/21 (9.53674e-07) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/21 (9.53674e-07) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| S0 CE vs Stage A S0 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| S0 CE vs Stage A J421 | 0/8 (0.0078125) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/8 (0.0078125) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O KL 3e-6 vs Stage A S0 | 8/2 (0.109375) | 3/0 (0.25) | 0/0 (1) | 0/0 (1) | 8/2 (0.109375) | 3/0 (0.25) | 0/0 (1) | 0/0 (1) |
| O KL 3e-6 vs Stage A J421 | 0/2 (0.5) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) | 0/2 (0.5) | 0/2 (0.5) | 0/0 (1) | 0/0 (1) |
| O KL 1e-5 vs Stage A S0 | 7/5 (0.774414) | 2/2 (1) | 0/0 (1) | 0/0 (1) | 7/5 (0.774414) | 2/2 (1) | 0/0 (1) | 0/0 (1) |
| O KL 1e-5 vs Stage A J421 | 0/6 (0.03125) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) | 0/6 (0.03125) | 0/3 (0.25) | 0/0 (1) | 0/0 (1) |
| O KL 3e-6 vs S0 KL 1e-4 | 19/0 (3.8147e-06) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 19/0 (3.8147e-06) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| O KL 1e-5 vs S0 KL 1e-4 | 17/2 (0.000728607) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 17/2 (0.000728607) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| SO KL vs S0 KL 1e-4 | 0/9 (0.00390625) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/9 (0.00390625) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |
| O KL 3e-6 vs Stage A O 3e-6 | 14/1 (0.000976562) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) | 14/1 (0.000976562) | 4/0 (0.125) | 0/0 (1) | 0/0 (1) |
| SO KL vs Stage A SO421 | 0/30 (1.86265e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) | 0/30 (1.86265e-09) | 0/4 (0.125) | 0/0 (1) | 0/0 (1) |

</details>

<details>
<summary>PTC by item</summary>

| Contrast | PTC /172 | Dev /48 | Eval /124 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher vs Frozen | 53/0 (2.22045e-16) | 11/0 (0.000976562) | 42/0 (4.54747e-13) | 0/0 (1) | 42/0 (4.54747e-13) | 11/0 (0.000976562) |
| Snapshot vs Frozen | 0/2 (0.5) | 0/0 (1) | 0/2 (0.5) | 0/0 (1) | 0/2 (0.5) | 0/1 (1) |
| Snapshot vs Teacher | 0/55 (5.55112e-17) | 0/11 (0.000976562) | 0/44 (1.13687e-13) | 0/0 (1) | 0/44 (1.13687e-13) | 0/12 (0.000488281) |
| S0 KL 1e-4 vs Frozen | 66/0 (2.71051e-20) | 10/0 (0.00195312) | 56/0 (2.77556e-17) | 1/0 (1) | 55/0 (5.55112e-17) | 17/0 (1.52588e-05) |
| S0 KL 1e-4 vs Teacher | 24/11 (0.0409596) | 0/1 (1) | 24/10 (0.0243065) | 1/0 (1) | 23/10 (0.035082) | 7/1 (0.0703125) |
| S0 CE vs Frozen | 48/2 (2.26663e-12) | 12/0 (0.000488281) | 36/2 (5.39876e-09) | 2/0 (0.5) | 34/2 (1.94123e-08) | 12/1 (0.00341797) |
| S0 CE vs Teacher | 16/23 (0.336784) | 2/1 (1) | 14/22 (0.242985) | 2/0 (0.5) | 12/22 (0.121449) | 5/5 (1) |
| O KL 3e-6 vs Frozen | 52/0 (4.44089e-16) | 9/0 (0.00390625) | 43/0 (2.27374e-13) | 4/0 (0.125) | 39/0 (3.63798e-12) | 14/0 (0.00012207) |
| O KL 3e-6 vs Teacher | 16/17 (1) | 1/3 (0.625) | 15/14 (1) | 4/0 (0.125) | 11/14 (0.690038) | 5/2 (0.453125) |
| O KL 1e-5 vs Frozen | 48/0 (7.10543e-15) | 13/0 (0.000244141) | 35/0 (5.82077e-11) | 3/0 (0.25) | 32/0 (4.65661e-10) | 10/0 (0.00195312) |
| O KL 1e-5 vs Teacher | 16/21 (0.511376) | 4/2 (0.6875) | 12/19 (0.281042) | 3/0 (0.25) | 9/19 (0.0871586) | 3/4 (1) |
| SO KL vs Frozen | 45/0 (5.68434e-14) | 12/0 (0.000488281) | 33/0 (2.32831e-10) | 1/0 (1) | 32/0 (4.65661e-10) | 11/0 (0.000976562) |
| SO KL vs Teacher | 11/19 (0.200488) | 2/1 (1) | 9/18 (0.122078) | 1/0 (1) | 8/18 (0.0755187) | 3/3 (1) |
| Snapshot vs S0 KL 1e-4 | 0/68 (6.77626e-21) | 0/10 (0.00195312) | 0/58 (6.93889e-18) | 0/1 (1) | 0/57 (1.38778e-17) | 0/18 (7.62939e-06) |
| S0 KL 1e-4 vs S0 CE | 32/12 (0.00365777) | 1/3 (0.625) | 31/9 (0.000679548) | 1/2 (1) | 30/7 (0.000191076) | 7/1 (0.0703125) |
| SO KL vs Stage A S0 | 21/22 (1) | 3/3 (1) | 18/19 (1) | 0/1 (1) | 18/18 (1) | 6/6 (1) |
| SO KL vs Stage A J421 | 12/50 (1.21438e-06) | 8/18 (0.0755187) | 4/32 (1.94157e-06) | 1/6 (0.125) | 3/26 (1.52364e-05) | 1/8 (0.0390625) |
| Snapshot vs Stage A S0 | 0/48 (7.10543e-15) | 0/12 (0.000488281) | 0/36 (2.91038e-11) | 0/2 (0.5) | 0/34 (1.16415e-10) | 0/12 (0.000488281) |
| Snapshot vs Stage A J421 | 0/85 (5.16988e-26) | 0/22 (4.76837e-07) | 0/63 (2.1684e-19) | 0/6 (0.03125) | 0/57 (1.38778e-17) | 0/19 (3.8147e-06) |
| S0 KL 1e-4 vs Stage A S0 | 32/12 (0.00365777) | 1/3 (0.625) | 31/9 (0.000679548) | 1/2 (1) | 30/7 (0.000191076) | 7/1 (0.0703125) |
| S0 KL 1e-4 vs Stage A J421 | 19/36 (0.0300289) | 8/20 (0.0356981) | 11/16 (0.442068) | 1/6 (0.125) | 10/10 (1) | 0/1 (1) |
| S0 CE vs Stage A S0 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| S0 CE vs Stage A J421 | 12/49 (1.96988e-06) | 7/17 (0.0639147) | 5/32 (7.42753e-06) | 2/6 (0.289062) | 3/26 (1.52364e-05) | 1/8 (0.0390625) |
| O KL 3e-6 vs Stage A S0 | 21/15 (0.405032) | 2/5 (0.453125) | 19/10 (0.136046) | 3/1 (0.625) | 16/9 (0.229523) | 6/3 (0.507812) |
| O KL 3e-6 vs Stage A J421 | 14/45 (6.53063e-05) | 8/21 (0.0241195) | 6/24 (0.00143091) | 4/6 (0.753906) | 2/18 (0.000402451) | 1/5 (0.21875) |
| O KL 1e-5 vs Stage A S0 | 25/23 (0.885433) | 5/4 (1) | 20/19 (1) | 3/2 (1) | 17/17 (1) | 5/6 (1) |
| O KL 1e-5 vs Stage A J421 | 16/51 (2.16892e-05) | 10/19 (0.136046) | 6/32 (2.43426e-05) | 2/5 (0.453125) | 4/27 (3.39532e-05) | 1/9 (0.0214844) |
| O KL 3e-6 vs S0 KL 1e-4 | 9/23 (0.0200616) | 1/2 (1) | 8/21 (0.0241195) | 3/0 (0.25) | 5/21 (0.00249392) | 1/4 (0.375) |
| O KL 1e-5 vs S0 KL 1e-4 | 12/30 (0.0079159) | 4/1 (0.375) | 8/29 (0.000752897) | 3/1 (0.625) | 5/28 (6.61877e-05) | 1/8 (0.0390625) |
| SO KL vs S0 KL 1e-4 | 8/29 (0.000752897) | 2/0 (0.5) | 6/29 (0.000116842) | 1/1 (1) | 5/28 (6.61877e-05) | 1/7 (0.0703125) |
| O KL 3e-6 vs Stage A O 3e-6 | 22/17 (0.522397) | 2/9 (0.0654297) | 20/8 (0.0356981) | 3/0 (0.25) | 17/8 (0.107752) | 5/2 (0.453125) |
| SO KL vs Stage A SO421 | 28/20 (0.312327) | 4/4 (1) | 24/16 (0.268187) | 1/3 (0.625) | 23/13 (0.132498) | 8/3 (0.226562) |

</details>

<details>
<summary>PTC by template</summary>

| Contrast | PTC /172 | Dev /48 | Eval /124 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher vs Frozen | 4/0 (0.125) | 3/0 (0.25) | 1/0 (1) | 0/0 (1) | 1/0 (1) | 1/0 (1) |
| Snapshot vs Frozen | 0/1 (1) | 0/0 (1) | 0/1 (1) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| Snapshot vs Teacher | 0/4 (0.125) | 0/3 (0.25) | 0/1 (1) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| S0 KL 1e-4 vs Frozen | 5/0 (0.0625) | 3/0 (0.25) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| S0 KL 1e-4 vs Teacher | 2/1 (1) | 0/1 (1) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| S0 CE vs Frozen | 5/0 (0.0625) | 3/0 (0.25) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| S0 CE vs Teacher | 2/2 (1) | 1/1 (1) | 1/1 (1) | 1/0 (1) | 0/1 (1) | 0/0 (1) |
| O KL 3e-6 vs Frozen | 7/0 (0.015625) | 3/0 (0.25) | 4/0 (0.125) | 3/0 (0.25) | 1/0 (1) | 1/0 (1) |
| O KL 3e-6 vs Teacher | 4/3 (1) | 1/2 (1) | 3/1 (0.625) | 3/0 (0.25) | 0/1 (1) | 1/0 (1) |
| O KL 1e-5 vs Frozen | 6/0 (0.03125) | 4/0 (0.125) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| O KL 1e-5 vs Teacher | 3/2 (1) | 2/1 (1) | 1/1 (1) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| SO KL vs Frozen | 6/0 (0.03125) | 4/0 (0.125) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) | 1/0 (1) |
| SO KL vs Teacher | 2/2 (1) | 1/1 (1) | 1/1 (1) | 1/0 (1) | 0/1 (1) | 0/0 (1) |
| Snapshot vs S0 KL 1e-4 | 0/5 (0.0625) | 0/3 (0.25) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| S0 KL 1e-4 vs S0 CE | 3/2 (1) | 1/1 (1) | 2/1 (1) | 1/1 (1) | 1/0 (1) | 1/0 (1) |
| SO KL vs Stage A S0 | 2/2 (1) | 2/1 (1) | 0/1 (1) | 0/1 (1) | 0/0 (1) | 0/0 (1) |
| SO KL vs Stage A J421 | 1/7 (0.0703125) | 1/3 (0.625) | 0/4 (0.125) | 0/3 (0.25) | 0/1 (1) | 0/1 (1) |
| Snapshot vs Stage A S0 | 0/5 (0.0625) | 0/3 (0.25) | 0/2 (0.5) | 0/1 (1) | 0/1 (1) | 0/1 (1) |
| Snapshot vs Stage A J421 | 0/9 (0.00390625) | 0/4 (0.125) | 0/5 (0.0625) | 0/4 (0.125) | 0/1 (1) | 0/1 (1) |
| S0 KL 1e-4 vs Stage A S0 | 3/2 (1) | 1/1 (1) | 2/1 (1) | 1/1 (1) | 1/0 (1) | 1/0 (1) |
| S0 KL 1e-4 vs Stage A J421 | 1/6 (0.125) | 1/3 (0.625) | 0/3 (0.25) | 0/3 (0.25) | 0/0 (1) | 0/1 (1) |
| S0 CE vs Stage A S0 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| S0 CE vs Stage A J421 | 2/7 (0.179688) | 1/3 (0.625) | 1/4 (0.375) | 1/3 (0.625) | 0/1 (1) | 0/1 (1) |
| O KL 3e-6 vs Stage A S0 | 4/2 (0.6875) | 1/1 (1) | 3/1 (0.625) | 2/1 (1) | 1/0 (1) | 1/0 (1) |
| O KL 3e-6 vs Stage A J421 | 4/6 (0.753906) | 2/3 (1) | 2/3 (1) | 2/2 (1) | 0/1 (1) | 0/1 (1) |
| O KL 1e-5 vs Stage A S0 | 4/2 (0.6875) | 3/1 (0.625) | 1/1 (1) | 1/1 (1) | 0/0 (1) | 0/1 (1) |
| O KL 1e-5 vs Stage A J421 | 3/7 (0.34375) | 2/3 (1) | 1/4 (0.375) | 1/3 (0.625) | 0/1 (1) | 0/1 (1) |
| O KL 3e-6 vs S0 KL 1e-4 | 4/3 (1) | 1/2 (1) | 3/1 (0.625) | 3/0 (0.25) | 0/1 (1) | 0/1 (1) |
| O KL 1e-5 vs S0 KL 1e-4 | 3/2 (1) | 2/1 (1) | 1/1 (1) | 1/0 (1) | 0/1 (1) | 0/1 (1) |
| SO KL vs S0 KL 1e-4 | 2/2 (1) | 1/0 (1) | 1/2 (1) | 1/1 (1) | 0/1 (1) | 0/1 (1) |
| O KL 3e-6 vs Stage A O 3e-6 | 5/3 (0.726562) | 2/3 (1) | 3/0 (0.25) | 2/0 (0.5) | 1/0 (1) | 1/0 (1) |
| SO KL vs Stage A SO421 | 2/4 (0.6875) | 1/2 (1) | 1/2 (1) | 0/2 (0.5) | 1/0 (1) | 1/0 (1) |

</details>

<details>
<summary>PTC by split</summary>

| Contrast | PTC /172 | Dev /48 | Eval /124 | Held /40 | Store /84 | Switch /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher vs Frozen | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 0/0 (1) | 3/0 (0.25) | 1/0 (1) |
| Snapshot vs Frozen | 0/1 (1) | 0/0 (1) | 0/1 (1) | 0/0 (1) | 0/1 (1) | 0/1 (1) |
| Snapshot vs Teacher | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/0 (1) | 0/3 (0.25) | 0/1 (1) |
| S0 KL 1e-4 vs Frozen | 5/0 (0.0625) | 1/0 (1) | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 1/0 (1) |
| S0 KL 1e-4 vs Teacher | 3/2 (1) | 0/1 (1) | 3/1 (0.625) | 1/0 (1) | 2/1 (1) | 1/0 (1) |
| S0 CE vs Frozen | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| S0 CE vs Teacher | 2/2 (1) | 1/0 (1) | 1/2 (1) | 1/0 (1) | 0/2 (0.5) | 0/0 (1) |
| O KL 3e-6 vs Frozen | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| O KL 3e-6 vs Teacher | 2/3 (1) | 0/1 (1) | 2/2 (1) | 1/0 (1) | 1/2 (1) | 1/0 (1) |
| O KL 1e-5 vs Frozen | 5/0 (0.0625) | 1/0 (1) | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 1/0 (1) |
| O KL 1e-5 vs Teacher | 2/3 (1) | 1/0 (1) | 1/3 (0.625) | 1/0 (1) | 0/3 (0.25) | 0/1 (1) |
| SO KL vs Frozen | 5/0 (0.0625) | 1/0 (1) | 4/0 (0.125) | 1/0 (1) | 3/0 (0.25) | 1/0 (1) |
| SO KL vs Teacher | 2/2 (1) | 1/0 (1) | 1/2 (1) | 1/0 (1) | 0/2 (0.5) | 0/0 (1) |
| Snapshot vs S0 KL 1e-4 | 0/5 (0.0625) | 0/1 (1) | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) |
| S0 KL 1e-4 vs S0 CE | 3/2 (1) | 0/1 (1) | 3/1 (0.625) | 0/1 (1) | 3/0 (0.25) | 1/0 (1) |
| SO KL vs Stage A S0 | 1/2 (1) | 0/0 (1) | 1/2 (1) | 0/1 (1) | 1/1 (1) | 0/0 (1) |
| SO KL vs Stage A J421 | 1/4 (0.375) | 0/1 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| Snapshot vs Stage A S0 | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| Snapshot vs Stage A J421 | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| S0 KL 1e-4 vs Stage A S0 | 3/2 (1) | 0/1 (1) | 3/1 (0.625) | 0/1 (1) | 3/0 (0.25) | 1/0 (1) |
| S0 KL 1e-4 vs Stage A J421 | 1/4 (0.375) | 0/1 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| S0 CE vs Stage A S0 | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) | 0/0 (1) |
| S0 CE vs Stage A J421 | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| O KL 3e-6 vs Stage A S0 | 3/1 (0.625) | 0/1 (1) | 3/0 (0.25) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| O KL 3e-6 vs Stage A J421 | 0/4 (0.125) | 0/1 (1) | 0/3 (0.25) | 0/1 (1) | 0/2 (0.5) | 0/1 (1) |
| O KL 1e-5 vs Stage A S0 | 3/1 (0.625) | 1/0 (1) | 2/1 (1) | 1/0 (1) | 1/1 (1) | 0/1 (1) |
| O KL 1e-5 vs Stage A J421 | 1/4 (0.375) | 0/1 (1) | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 0/1 (1) |
| O KL 3e-6 vs S0 KL 1e-4 | 1/3 (0.625) | 0/1 (1) | 1/2 (1) | 1/0 (1) | 0/2 (0.5) | 0/1 (1) |
| O KL 1e-5 vs S0 KL 1e-4 | 2/3 (1) | 1/0 (1) | 1/3 (0.625) | 1/0 (1) | 0/3 (0.25) | 0/1 (1) |
| SO KL vs S0 KL 1e-4 | 1/3 (0.625) | 1/0 (1) | 0/3 (0.25) | 0/0 (1) | 0/3 (0.25) | 0/1 (1) |
| O KL 3e-6 vs Stage A O 3e-6 | 3/1 (0.625) | 0/1 (1) | 3/0 (0.25) | 1/0 (1) | 2/0 (0.5) | 1/0 (1) |
| SO KL vs Stage A SO421 | 2/2 (1) | 0/0 (1) | 2/2 (1) | 0/1 (1) | 2/1 (1) | 1/0 (1) |

</details>

<details>
<summary>B1 generation costs on the three program panels</summary>

Each arm generated 300 scripts across 80 graph prompts, 136 PTC prompts and 84 A1 prompts. Output counts include emitted EOS. Driver times include padding and batched decoding after individual sequences stopped. Counts omit that work. Peak is the PyTorch allocation high-water mark through generation, before text scoring.

| Arm | Input | Output | Caps | Prefill s | Decode s | Total s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 119416 | 19785 | 10 | 61.8 | 136.1 | 197.9 | 10,341 |
| Teacher | 150916 | 23542 | 2 | 75.8 | 135.1 | 210.9 | 10,574 |
| Snapshot | 119416 | 19742 | 7 | 62.1 | 132.3 | 194.4 | 10,349 |
| S0 KL 1e-4 | 119416 | 24846 | 2 | 59.8 | 134.8 | 194.5 | 10,349 |
| S0 CE | 119416 | 24547 | 0 | 59.3 | 133.8 | 193.0 | 10,349 |
| O KL 3e-6 | 119416 | 24326 | 2 | 60.8 | 136.7 | 197.5 | 10,349 |
| O KL 1e-5 | 119416 | 24369 | 1 | 63.3 | 134.9 | 198.3 | 10,349 |
| SO KL | 119416 | 24657 | 2 | 64.4 | 138.8 | 203.2 | 10,358 |

</details>

## What the snapshot preserves

The prefix is the 327-token A2 system message through the newline after the system terminator. It includes the original Birch reach example and the verbatim Willow owner demonstration from `ccfd0e0:looplab/ptc/aim_graph.py`, [pinned here](../looplab/ctx_prompt.py). The owner example adds 105 tokens. The A2 example condition inserts it before the first system terminator, with no separate user or assistant exchange. Teacher inference on the other panels uses the same insertion in the respective system messages. The example-free arms keep all original instructions and the Birch example on LOGIC-V2. Zero example tokens means **zero added owner-example tokens**. The stored snapshot is independent of the question.

K4 uses four distinct cache slots per recurrent site. Stage A S0 has one FP32 matrix bank per site shared across visits. The snapshot uses the fourth visit at each site, chosen before scoring. At P15, P17, P19, P22, P24, P26, P29, P31, P33, P36 and P38 the live state has shape `[1, 96, 32, 64]`. After removing the singleton batch axis, each saved `[head, value, key]` tensor occupies 786,432 bytes. The 11 tensors contain 2,162,688 values or **8,650,752 bytes (8.25 MiB)**. On every visit they initialize GDP at token zero of the original prompt. O adds a learned matrix read and SO learns both sets, as in [Stage A](AIM2-PILOT-STATE-OFFSET.md).

**Full-cache and S0-only parity are distinct tests.** With the other cache entries intact, replacing the final-visit matrices with the saved and reloaded tensors reproduced every BF16 logit over four continuation tokens exactly. Projecting a fresh live prefill into an empty cache, copying its final-visit GDP state to all four visits, reproduced the last continuation logits of S0 injection bitwise. The fused training path also matched. Zero S0, O and SO each matched Frozen bitwise. The K4 checkpoint probe's maximum reference difference was 0.1875.

S0 drops **all 15 full-attention key/value pairs** (20,090,880 prefix bytes), all causal convolution tails, GDP outside the recurrent block and the first three visit-specific states. Literal equivalence to the unrestricted live continuation failed. On the same four-token suffix the final top token changed and the maximum logit difference was 8.484375. That comparison also changes the prefill versus incremental computation. It cannot attribute the loss to KV alone. The snapshot result tests this lossy projection.

## Training and evaluation

* The pinned B4 pack supplied the same ordered 703 training programs as Stage A, cut at exactly 64,000 assistant labels, and 78 validation programs with 7,068 labels. There were 128 reach and 128 join training rows. B4 joins ask for a terminal owner. LOGIC-V2 asks for the unordered set of owners along a path. This tests transfer across those formats. No fresh set-valued graph training was added.
* The loader rechecked hashes, retrieved and target masks, source exclusions, held-out user messages, and disjoint graph seeds and node names against the 40 + 40 graphs. It screened the complete transcripts against all 32 drift documents for shared eight-token spans. No exclusion failed. No A1, PTC, LOGIC-V2 or drift evaluations furnished a target. Training has a BOS on both sides. Every teacher input and label matched independent complete re-tokenization with the demonstration inserted into that record's system prompt.
* Teacher forcing uses the same gold history as the student. The teacher used the existing CUDA prefill for all 781 rows. Nine train and four validation inputs exceeded the 1,024-token training wrapper limit, reaching 1,038 and 1,034 tokens. On the first row of each split the prefill hidden states matched fused training inference exactly. No row was truncated to fit the teacher. The cache stored 64 int32 IDs, 64 unnormalized FP32 logits and the FP32 log-sum-exp of all remaining logits per position. The payload was 36,671,088 bytes, 36,674,845 bytes serialized.
* Forward KL at temperature 1 uses the same 64 named classes on both sides and one residual class. The student sums the remaining vocabulary directly in log space. This is exact for those 65 classes and discards distinctions within the tail. CPU and CUDA FP64 fixtures compared with direct probability aggregation. Maximum absolute loss error was 4.45e-16 or less and gradient error was below 1.05e-17. Identical distributions gave zero loss. Prompt and distractor positions were excluded before the vocabulary projection and had zero direct gradient.
* Each fit used one program per step, checkpointed BF16 K4, FP32 parameters, deterministic CUDA, AdamW (0.9, 0.95, epsilon 1e-8, decay 0.1), a single global norm clip of 1 and 703 cosine steps from peak to zero. Seed 421 and fixed data order follow the deterministic Stage A program screen. All learned matrices start at zero. No randomized LoRA or seed repetitions were used. CE uses the B4 gold tokens. It changes the target distribution and can change the modal label relative to the teacher. A teacher-argmax control would isolate softness more narrowly.
* Students and controls used identical Stage A greedy CUDA decoding, caps, prompt order and grading, with the single teacher insertion as described above. Evaluation is batched as in Stage A, with prefill microbatches of four. Each raw journal was graded twice on CPU, including both tool result orders from the same graph script. No retry or spacing repair enters the scores. The teacher text control prepends the full 327-token system prefix before the original bare or BOS sequence. Its drift measures conditioning cost. All other text rows have their original input lengths. Every row scores exactly the same 512 adjacent labels.

### Rate decisions and validation

The pre-sweep rule favored the lower S0 rate of 3e-5 if BOS drift exceeded +0.05. Otherwise it allowed 3e-4 if more than half of the Frozen validation KL remained. S0 at 1e-4 retained 4.27% of the initial KL and both drifts were below the threshold. Neither extension applied. The conditional anchor also did not trigger. There were **zero extra text targets**. For O the extension threshold was 10% above the best S0 KL. O at 3e-6 was 24.7% higher, so 1e-5 ran. SO used S0 at 1e-4 and O at 3e-6 as planned. Validation KL picked the best KL fit. Reported execution scores did not select a learning rate.

Frozen without the demonstration had masked validation KL 0.1439093 and gold CE 0.6850920 nats per target. All validation losses below use the same 7,068 labels. Training rates count supervised labels only and exclude validation. SO lists S0 first.

| Arm | Peak LR | Val KL | Val gold CE | Train s | Steps/s | Targets/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 KL 1e-4 | 1e-04 | 0.0061407 | 0.6164162 | 1512.4 | 0.465 | 42.32 |
| S0 CE | 1e-04 | 2.0340325 | 0.0009439 | 1479.4 | 0.475 | 43.26 |
| O KL 3e-6 | 3e-06 | 0.0076569 | 0.6164675 | 1535.0 | 0.458 | 41.69 |
| O KL 1e-5 | 1e-05 | 0.0057343 | 0.6105586 | 1526.0 | 0.461 | 41.94 |
| SO KL | 1e-04/3e-06 | 0.0053697 | 0.6153710 | 1553.8 | 0.452 | 41.19 |

## Runtime and verification

The 15 serial GPU processes took **2.82 hours** in total, including startup, verification, evaluation and checkpoint I/O. Sixteen independent CPU grading passes took 2,125.6 cumulative seconds, partly overlapping GPU work. All eight replay pairs agreed without retries. Each evaluation includes all three program panels and both text boundaries. Allocated and reserved are PyTorch high-water marks. Device is the peak sampled by `nvidia-smi` every 500 ms. The final row sums seconds and takes memory maxima.

| Process | Wall s | Allocated MiB | Reserved MiB | Device MiB |
| --- | ---: | ---: | ---: | ---: |
| Parity | 17.1 | 8,173 | 8,356 | 8,622 |
| Teacher cache and Frozen validation | 363.9 | 8,600 | 10,246 | 10,512 |
| Fit S0 KL 1e-4 | 1560.3 | 10,098 | 13,246 | 13,522 |
| Fit S0 CE | 1526.6 | 10,098 | 13,246 | 13,522 |
| Fit O KL 3e-6 | 1587.4 | 10,097 | 13,268 | 13,544 |
| Fit O KL 1e-5 | 1577.2 | 10,097 | 13,268 | 13,544 |
| Fit SO KL | 1604.2 | 10,122 | 13,292 | 13,568 |
| Evaluate Frozen | 236.3 | 10,341 | 11,068 | 11,406 |
| Evaluate Teacher | 256.8 | 10,574 | 11,204 | 11,542 |
| Evaluate Snapshot | 232.8 | 10,349 | 11,078 | 11,416 |
| Evaluate S0 KL 1e-4 | 232.3 | 10,349 | 11,078 | 11,416 |
| Evaluate S0 CE | 229.1 | 10,349 | 11,078 | 11,416 |
| Evaluate O KL 3e-6 | 236.9 | 10,349 | 11,078 | 11,416 |
| Evaluate O KL 1e-5 | 239.3 | 10,349 | 11,078 | 11,416 |
| Evaluate SO KL | 241.9 | 10,358 | 11,090 | 11,428 |
| Total or peak | 10142.4 | 10,574 | 13,292 | 13,568 |

The requested unittest discovery ran 460 tests in 150.2 seconds. **454 passed, six opt-in Mac Metal tests skipped, zero failures.** The fresh Frozen and CE runs matched their respective Stage A Frozen and S0 flags byte for byte and reproduced every document loss at both boundaries. Independent checks reproduced the paired document intervals and two-sided exact probabilities, verified all five optimizer schedules and budgets, and found no overlap between GPU measurement intervals.

This pilot uses one deterministic order and one development pack. Intervals quantify variation across the 32 documents conditional on the fits. The teacher's original success on these joins motivated the study, so this is a transfer test on a known panel. A causal estimate specific to the demonstration would also need a KL teacher without that demonstration. No weight consolidation ran.

## Reproduction and scope

Branch `razer/aim2-ctx-to-state` starts at `00d1455d107453387ae407559b6731272d48bf58`. Commit `1166622` contains the training, generation and grading implementation. The final analysis also compares each student against the archived S0 and J421 so that each choice of best arm is visible. The Dory 2.0 4B BF16 revision was `af684721c4ab7e71eb63fb60b70146f2faae8aa5`. The SHA-256 of the UTF-8 owner demonstration without a terminal newline was `b7eb08dcf33b2642d866af151364010721d63f4789ca0f061c35049f4e554cd4`. The B4 manifest was `c13ecded56c6843e314a9f8c06bceac88e1463611d692c96d21acf26384b649d` and the serialized local teacher cache was `5b61ab69fe4812ec98081da1c5e5a94f754ad89d3ea55edd28a06e09721cc71f`.

Use the [Stage A setup and private archives](AIM2-PILOT-STATE-OFFSET.md#reproduction), including the checkpoint, `data/ptc-train-v1`, `data/paper-b-v1`, Store databases, grading runtime and Stage A reports under `runs/aim2`. Start with fresh B1 output and timing locations. The tracked runner launches the same modules as the local measurement wrapper. The wrapper additionally records allocator peaks and polls the GPU. The independent CPU grading queue can overlap the next GPU job.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='37'
$env:CUDA_VISIBLE_DEVICES='0'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PATH=(Resolve-Path runs/ptc04/node).Path+';'+(Resolve-Path .venv/Scripts).Path+';'+$env:PATH
python -B -m looplab.ctx_stage
python -B -m unittest discover -s tests
```

The run used Windows WDDM, an RTX 4090 **Laptop** GPU with 16,376 MiB, driver 621.47, Python 3.11.8, PyTorch 2.14.1+cu130, CUDA 13.0, NumPy 2.4.6, tokenizers 0.21.4 and Node 26.15.1. No CUDA kernels changed. The GPU ran one job at a time, with an 84% allocator limit. The machine was on AC power. The driver did not report a fixed wattage limit in its query interface.
