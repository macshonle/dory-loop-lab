# Sprint 07 · What survives longer answers and controlled Dory exits?

**The one-shot tool gains survived. Longer answers put Qwen’s written reasoning ahead of its graph programs.** Dory K4 solved 36 of 172 one-shot tasks against 12 at K2. The two-pass control using K4’s terminal condition solved nine and missed all 24 tasks that K4 gained over K2. With 1,024 tokens Qwen solved 77 of 80 written graph questions, up from 40 with 192 tokens. It now outscored its own verified programs and finished close to K4’s 75 written answers.

All runs used frozen BF16 checkpoints. K1 through K4 count actual Dory cycles. K4@2 stops after the first two K4 cycles. K2-as-K4-tail runs the first and last K4 conditions over two cycles. An em dash marks an arm outside the design. Scores count successes. The one-shot total includes the store row. A4 reuses selected tasks and reports oracle success among the first k samples. These rows cannot be pooled into an overall score.

| Verified successes | K1 | K2 | K3 | K4 | K4@2 | K2-as-K4-tail | Qwen |
|---|---:|---:|---:|---:|---:|---:|---:|
| Supplied choice /84 | 82 | 84 | 84 | 84 | — | — | 80 |
| Supplied free-form /84 | 84 | 84 | 84 | 84 | — | — | 84 |
| Supplied program /84 | 84 | 84 | 84 | 84 | — | — | 84 |
| Autonomous store /84 | 0 | 0 | 11 | 14 | 0 | 0 | 0 |
| One-shot including store /172 | 1 | 12 | 28 | 36 | 0 | 9 | 9 |
| Direct 8 /80 | 16 | 17 | 14 | 16 | — | — | 16 |
| Written reasoning /80 | 38 | 74 | 74 | 75 | — | — | 77 |
| Program in both orders /80 | 40 | 40 | 44 | 51 | 0 | 40 | 65 |
| greedy /40 | — | 0 | — | 6 | — | — | 9 |
| thinking /40 | — | 4 | — | 13 | — | — | 0 |
| pass@1 /40 | — | 0 | — | 11 | — | — | 4 |
| pass@2 /40 | — | 1 | — | 13 | — | — | 9 |
| pass@4 /40 | — | 4 | — | 18 | — | — | 10 |

## Findings for Paper A

### Extra cycles and conditioning

**The two-pass terminal control recovered none of the additional K4 successes.** It finished every generation, so a short output allowance cannot explain this comparison. On one-shot tools, K4 gained 27 and lost zero against that control (item p = 1.49 × 10⁻⁸, template p = .015625). On graph programs it gained 11 and lost zero (item p = .000977, family p = 1). All 11 were joins. Matching K4’s first and last conditioning vectors in two visits was insufficient to obtain the K4 result.

The alternative early exit failed much more fundamentally. All 216 distinct K4@2 generations hit 1,024 tokens with repetitive tails. Its output layers received a halfway progress signal. The terminal control restored completion, showing that the exit schedule matters. The K4@2 failure on its own says little about the value of cycles three and four.

The results support a contribution from the extra recurrent processing in the native K4 trajectory. A two-visit shortcut also changes the states that reach later conditions. The experiment cannot isolate the separate contributions of each cycle, rule out other conditioning schedules, or attribute a cross-checkpoint difference to looping. All tasks reuse known evaluation panels. The tests are exploratory, two-sided and unadjusted. Exact McNemar tests use discordant item pairs. Grouped sign tests count one net change per template and drop ties. The graph panel has only two families.

### What changed with longer answers

- **Evidence use.** Every native configuration passed 84/84 in both supplied text and program formats. Autonomous retrieval passed 0, 0, 11 and 14 at K1 through K4, and zero for Qwen. K4 passed fewer complete counterfactual switches than K3 (2 vs 4 of 20). No model solved a held-out one-shot workflow.
- **One-shot PTC.** The increase from 12 to 36 between K2 and K4 had 24 gains and no losses (item p = 1.19 × 10⁻⁷, template p = .03125). K2, K4 and Qwen retained their prior totals with zero caps. K3 to K4 was less consistent, with 17 gains and nine losses (p = .169). K1 had 96 extraction or syntax failures out of 172, a reminder that end-to-end success includes producing usable code.
- **Graph reasoning.** Qwen went from 0 to 31 to 37 of 40 written joins at 192, 512 and 1,024 tokens. Every join that finished was correct. Across all graphs, the longer written answers beat Qwen programs by 14 gains to two losses (p = .00418, family p = .50). Against Dory K4, the 77 vs 75 written scores had four gains and two losses (p = .688). The earlier apparent K4 advantage depended on the cap.
- **Graph programs.** Qwen still led K4, 65 to 51 (25/11, p = .0288, family p = 1). It solved 34 joins against K4’s 11 but only 31 reachability tasks against K4’s 40. No model changed pass status when the result lists were reversed. Native Dory’s written score was nearly flat from K2 to K4, while its programmatic joins increased from zero to four to 11.
- **Residual caps.** Excluding K4@2, 13 of 53 remaining long caps met the repetition rule. Qwen thinking still capped on all ten joins and four workflows. Seven of the join tails and none of the workflow tails met that rule. Finishing the thinking span is also insufficient for success. All 40 Dory K4 responses closed, but only 13 passed.

### How to spend a fixed inference budget

| A4 comparison | First | Second | Correct /40 | Total tokens | Wall seconds | Second W/L, item p | Template p |
|---|---|---|---:|---:|---:|---:|---:|
| Same nominal recurrent visits | K2 pass@2 | K4 greedy | 1 → 6 | 55,138 → 28,153 | 446.04 → 443.89 | 5/0, .0625 | .50 |
| Longer thinking or multiple draws | K4 thinking | K4 pass@4 | 13 → 18 | 91,971 → 112,488 | 3,420.21 → 1,529.11 | 8/3, .227 | 1 |

The first pair happened to take almost equal wall time. K4 greedy had five additional successes. The ordered K2 first two draws passed 1/40. Averaging over all pairs of the four draws gives 5% for K2, equivalent to two expected successes. In the second pair the four draws required more total tokens because they repeat the prompt, but generated only 26,192 output tokens against 70,117 for thinking. A verifier would have to select the successful draw. Neither paired comparison was conclusive at .05. Greedy versus oracle pass@4 at K4 did show a difference by item (13/1, p = .00183) with weak template evidence (p = .50).

**Timing limitation.** The Qwen workflow thinking batch ran under heavy memory pressure with active swapping on the 16 GiB Mac. It took 18,606.45 s. The Qwen join batch took 1,385.21 s for the same 8,192 decode steps at lower swap use. Both observed durations are retained. The aggregate Qwen thinking time should not be used as a steady-state throughput estimate.

### Reproduction of the earlier limits

At the old virtual cutoffs all 480 A2 reasoning and program decisions and all 120 A4 thinking decisions matched the archived pass and cap flags. The 120 thinking-closure flags also matched. Both Dory thinking scores reached their final values at 4,096 tokens. Qwen thinking scored zero at all three cutoffs. The evidence here favors comparing response formats under multiple budgets before drawing conclusions from a single cutoff.

## Experimental contract

**What varied.** This is a fresh frozen-inference run of the [Sprint 06](EXTERNAL-QWEN35-4B.md) tasks. A1 uses the same 64 subjects in 84 snapshots and the full 172 one-shot programmatic tool calling (PTC) attempts, including those snapshots. A2 uses 80 dependency graphs, half reachability and half complete sets of owners of reachable dependencies. Each program must pass with ordinary and reversed result lists. A4 reuses 40 selected tasks and draws four samples per task in addition to greedy and thinking. These panels overlap. A3 was excluded as planned. No training, changes to the examples, extra repair turns or retries of failed responses.

**Budget.** A1 supplied choice remains a one-position decision over five letters. Direct A2 answers retain their eight-token cap. All other non-thinking generations have 1,024 tokens. Thinking has 8,192. The old `_192` arm names remain internal keys so that the actual task text and grader can be reused unchanged. Non-thinking greedy uses temperature zero. A4 thinking is also greedy and uses each native thinking template. Sampling keeps the original 0.6 temperature, top-p 0.95 and seed protocol. The original tokenizers, EOS/turn-end rules, masking of the thinking span, extraction, sandbox, evidence and state checks apply. Every cap without EOS fails, regardless of the visible prefix.

**Conditioning.** P1–14 run once, P15–38 are recurrent and P39–52 run once. A native K executes cycles 1 through K with progress i/K and budget K/4. Each control performs two actual visits and uses two sets of independent cache slots. Only the cached conditioning vectors change, including the seam and output layers. The native seam still counts the physical visits. The final post-loop layers use the last condition in the row.

| Dory schedule | Visit 1 | Visit 2 | Visit 3 | Visit 4 | Exit |
|---|---|---|---|---|---|
| K1 | (1,1) | — | — | — | (1,1) |
| K2 | (1,2) | (2,2) | — | — | (2,2) |
| K3 | (1,3) | (2,3) | (3,3) | — | (3,3) |
| K4 | (1,4) | (2,4) | (3,4) | (4,4) | (4,4) |
| K4@2 | (1,4) | (2,4) | — | — | (2,4) |
| K2-as-K4-tail | (1,4) | (4,4) | — | — | (4,4) |

Pairs above are (cycle, configured budget) for the conditioner. K1 is the same checkpoint run for one cycle. Qwen is a different single-pass checkpoint. The terminal control supplies a familiar exit vector to a new sequence of hidden states. It changes both the second recurrent visit and the output conditioning, so it cannot isolate a pure exit-layer effect.

**Checks before inference.** On a synthetic FP32 model with the full physical layout, a PyTorch reference remapped the conditioner inputs. We compared it with the pinned MLX implementation for a full prefill and a cached step. Maximum absolute logit error was below 7.16 × 10⁻⁷ in all six comparisons. Native K2 was restored after clearing the hooks. This checks the intervention and cache semantics on a small fixture. It does not imply bitwise equality across hardware.

| Configuration | Full sequence | Cached |
|---|---:|---:|
| K2 | 6.556511e−7 | 5.364418e−7 |
| K4@2 | 5.960464e−7 | 4.172325e−7 |
| K2-as-K4-tail | 7.152557e−7 | 7.152557e−7 |

**Provenance.** All 17 jobs ran under the exclusive `../atlas/.metal.lock`, one model at a time. The 361 batches contain 4,292 distinct scheduled decisions or generations including all draws, with shared public inputs decoded once per arm. We matched the prior prompt plans to the archived SHA-256 seals and checked the Qwen native template before freezing the new plan. No A3 inference. The MLX environment was `mlx 0.32.5`, `mlx-lm 0.32.2`, `tokenizers 0.23.3`. All checkpoint files are verified before loading.

| Pinned artifact | Identifier |
|---|---|
| Protocol base | `ecf47a51fc3515632d5200e0a08d388484d1c050` |
| Sprint 06 seal | `b794e53ee500357075e0b1a7b3442e028722b9b89e6aa024bbffe97d91dfb6db` |
| Sprint 07 pre-inference seal | `f5a8061a45e558d4918ab3261eab1cebcee7d0b811d176a39085fec05d2d850b` |
| Dory BF16, `netprojects/Nemotron-Labs-Dory2.0-4B-MLX-bf16` | `af684721c4ab7e71eb63fb60b70146f2faae8aa5` |
| Dory tokenizer SHA-256 | `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7` |
| Qwen BF16, `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Qwen tokenizer SHA-256 | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |

### Reproduction

Use the original [local artifacts and runtime](EXTERNAL-QWEN35-4B.md#reproduction-and-audit) and the code in this report's commit. The two BF16 directories are outside the repository. The first freeze requires a fresh output folder. To resume after interruption, repeat the run commands against that same seal, omitting freeze. Completed batches are checked by hash. After inference the two grading commands start separate CPU processes, each executing all trials from the archived generations. The report command prints the aggregate tables. Raw journals, trials and replay receipts remain in ignored `runs/lifted-caps-v1/`.

```sh
set -e
MX=../ouro/.venv/bin/python
CPU=../glide/.wan-venv/bin/python
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DORY_TEST_METAL=1 "$CPU" -B -m unittest discover -s tests -p test_lifted_ablate.py -v
"$MX" -B -u -m looplab.ptc.lifted freeze
for panel in a2 a1 a4; do
    variants="K1 K2 K3 K4 Qwen K4@2 K2-as-K4-tail"
    if [ "$panel" = a4 ]; then variants="K2 K4 Qwen"; fi
    for variant in $variants; do
        "$MX" -B -u -m looplab.ptc.lifted run "$panel" "$variant"
    done
done
"$CPU" -B -u -m looplab.ptc.lifted_audit 1
"$CPU" -B -u -m looplab.ptc.lifted_audit 2
"$CPU" -B -m looplab.ptc.lifted_report
"$CPU" -B -m unittest discover -s tests -v
```

## A2 · Graph reasoning and programs

Scores count passes on the same 80 graphs. Direct answers have a 20% uniform letter baseline. Programs must use qualifying evidence and pass in both result orders. A no-call answer has zero verified chance. W/L favors reversed order for the same program. Caps count each generation once.

| Configuration | Direct 8 | Reasoning | Normal | Reversed | Both | Order W/L, p | Direct caps | Reasoning caps | Program caps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K1 | 16 | 38 | 40 | 40 | 40 | 0/0, 1 | 0/80 (0.0%) | 28/80 (35.0%) | 0/80 (0.0%) |
| K2 | 17 | 74 | 40 | 40 | 40 | 0/0, 1 | 0/80 (0.0%) | 0/80 (0.0%) | 0/80 (0.0%) |
| K3 | 14 | 74 | 44 | 44 | 44 | 0/0, 1 | 0/80 (0.0%) | 1/80 (1.2%) | 0/80 (0.0%) |
| K4 | 16 | 75 | 51 | 51 | 51 | 0/0, 1 | 0/80 (0.0%) | 2/80 (2.5%) | 0/80 (0.0%) |
| K4@2 | — | — | 0 | 0 | 0 | 0/0, 1 | — | — | 80/80 (100.0%) |
| K2-as-K4-tail | — | — | 40 | 40 | 40 | 0/0, 1 | — | — | 0/80 (0.0%) |
| Qwen | 16 | 77 | 65 | 65 | 65 | 0/0, 1 | 0/80 (0.0%) | 3/80 (3.8%) | 0/80 (0.0%) |

Each family has 40 graphs. Score cells give passes / caps. The last two columns favor the verified program over reasoning in that family. The ablations only produced programs.

| Configuration | Reach reasoning | Reach program | Join reasoning | Join program | Reach W/L, p | Join W/L, p |
|---|---:|---:|---:|---:|---:|---:|
| K1 | 32 / 0 | 40 / 0 | 6 / 28 | 0 / 0 | 8/0, 0.0078125 | 0/6, 0.03125 |
| K2 | 38 / 0 | 40 / 0 | 36 / 0 | 0 / 0 | 2/0, 0.5 | 0/36, 2.91038e-11 |
| K3 | 38 / 0 | 40 / 0 | 36 / 1 | 4 / 0 | 2/0, 0.5 | 0/32, 4.65661e-10 |
| K4 | 38 / 0 | 40 / 0 | 37 / 2 | 11 / 0 | 2/0, 0.5 | 0/26, 2.98023e-08 |
| K4@2 | — | 0 / 40 | — | 0 / 40 | — | — |
| K2-as-K4-tail | — | 40 / 0 | — | 0 / 0 | — | — |
| Qwen | 40 / 0 | 31 / 0 | 37 / 3 | 34 / 0 | 0/9, 0.00390625 | 2/5, 0.453125 |

The primary template grouping uses the two families. Family crossed with hop count provides eight descriptive groups, with shared task structure across depths.

| Reasoning → program | Items W/L, p | Family W/L, p | Family × hops W/L, p |
|---|---:|---:|---:|
| K1 | 8/6, 0.790527 | 1/1, 1 | 4/3, 1 |
| K2 | 2/36, 5.39876e-09 | 1/1, 1 | 2/4, 0.6875 |
| K3 | 2/32, 6.93835e-08 | 1/1, 1 | 2/4, 0.6875 |
| K4 | 2/26, 3.03239e-06 | 1/1, 1 | 1/4, 0.375 |
| Qwen | 2/14, 0.00418091 | 0/2, 0.5 | 0/5, 0.0625 |

### Direct answer controls

Wins favor the second configuration, first by item and then by family.

| Change | Direct 8 W/L, p | By family | Reasoning W/L, p | By family |
|---|---:|---:|---:|---:|
| K1 → K2 | 9/8, 1 | 1/1, 1 | 39/3, 5.63159e-09 | 2/0, 0.5 |
| K1 → K3 | 9/11, 0.823803 | 1/1, 1 | 38/2, 1.49339e-09 | 2/0, 0.5 |
| K1 → K4 | 12/12, 1 | 1/1, 1 | 39/2, 7.83984e-10 | 2/0, 0.5 |
| K1 → Qwen | 12/12, 1 | 1/1, 1 | 39/0, 3.63798e-12 | 2/0, 0.5 |
| K2 → K3 | 3/6, 0.507812 | 0/1, 1 | 5/5, 1 | 0/0, 1 |
| K2 → K4 | 5/6, 1 | 1/1, 1 | 4/3, 1 | 1/0, 1 |
| K2 → Qwen | 10/11, 1 | 1/1, 1 | 5/2, 0.453125 | 2/0, 0.5 |
| K3 → K4 | 4/2, 0.6875 | 1/0, 1 | 4/3, 1 | 1/0, 1 |
| K3 → Qwen | 9/7, 0.803619 | 1/0, 1 | 5/2, 0.453125 | 2/0, 0.5 |
| K4 → Qwen | 9/9, 1 | 0/0, 1 | 4/2, 0.6875 | 1/0, 1 |

### Programs passing both result orders

| Family | Hops | N | K1 | K2 | K3 | K4 | K4@2 | K2-as-K4-tail | Qwen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reach | 3 | 10 | 10 | 10 | 10 | 10 | 0 | 10 | 9 |
| Reach | 4 | 10 | 10 | 10 | 10 | 10 | 0 | 10 | 9 |
| Reach | 5 | 10 | 10 | 10 | 10 | 10 | 0 | 10 | 3 |
| Reach | 6 | 10 | 10 | 10 | 10 | 10 | 0 | 10 | 10 |
| Join | 3 | 10 | 0 | 0 | 0 | 2 | 0 | 0 | 10 |
| Join | 4 | 10 | 0 | 0 | 0 | 1 | 0 | 0 | 8 |
| Join | 5 | 10 | 0 | 0 | 2 | 3 | 0 | 0 | 8 |
| Join | 6 | 10 | 0 | 0 | 2 | 5 | 0 | 0 | 8 |

### Graph programs across schedules

Wins favor the second configuration. The first test is exact McNemar on items. The second signs net changes within each template and drops ties. Both are two-sided and unadjusted.

| Change | Net passes | Items (80) W/L, p | Templates (2) W/L, p |
|---|---:|---:|---:|
| K1 → K2 | +0 | 0/0, 1 | 0/0, 1 |
| K1 → K3 | +4 | 4/0, 0.125 | 1/0, 1 |
| K1 → K4 | +11 | 11/0, 0.000976562 | 1/0, 1 |
| K2 → K3 | +4 | 4/0, 0.125 | 1/0, 1 |
| K2 → K4 | +11 | 11/0, 0.000976562 | 1/0, 1 |
| K3 → K4 | +7 | 7/0, 0.015625 | 1/0, 1 |
| K2 → K4@2 | -40 | 0/40, 1.81899e-12 | 0/1, 1 |
| K2 → K2-as-K4-tail | +0 | 0/0, 1 | 0/0, 1 |
| K4@2 → K2-as-K4-tail | +40 | 40/0, 1.81899e-12 | 1/0, 1 |
| K4@2 → K4 | +51 | 51/0, 8.88178e-16 | 2/0, 0.5 |
| K2-as-K4-tail → K4 | +11 | 11/0, 0.000976562 | 1/0, 1 |
| K1 → Qwen | +25 | 34/9, 0.000170155 | 1/1, 1 |
| K2 → Qwen | +25 | 34/9, 0.000170155 | 1/1, 1 |
| K3 → Qwen | +21 | 31/10, 0.00145049 | 1/1, 1 |
| K4 → Qwen | +14 | 25/11, 0.0288167 | 1/1, 1 |

The net share divides each two-pass gain over K2 by the K4 gain over K2. It is undefined for a nonpositive K4 gain. The last column asks how many individual K4 wins over K2 the two-pass model also solved. These measures can differ when the schedules solve different items.

| Configuration | Gain over K2 | Net share | K4 wins also solved |
|---|---:|---:|---:|
| K4@2 | -40 | -363.6% | 0/11 (0.0%) |
| K2-as-K4-tail | +0 | 0.0% | 0/11 (0.0%) |

## A1 · Store evidence and one-shot programs

### Evidence and autonomous lookup

Each cell gives correct snapshots out of 84 and correct switches out of 20. A switch requires both original and edited records to pass. Uniform choice guessing gives 20% per snapshot and 4% for two independent guesses. Free text and scripts have no uniform baseline. A constant answer without a lookup cannot pass the evidence check.

| Configuration | Choice | Free text | Program | Autonomous | Free caps | Program caps |
|---|---:|---:|---:|---:|---:|---:|
| K1 | 82 / 18 | 84 / 20 | 84 / 20 | 0 / 0 | 0/84 (0.0%) | 0/84 (0.0%) |
| K2 | 84 / 20 | 84 / 20 | 84 / 20 | 0 / 0 | 0/84 (0.0%) | 0/84 (0.0%) |
| K3 | 84 / 20 | 84 / 20 | 84 / 20 | 11 / 4 | 0/84 (0.0%) | 0/84 (0.0%) |
| K4 | 84 / 20 | 84 / 20 | 84 / 20 | 14 / 2 | 0/84 (0.0%) | 0/84 (0.0%) |
| Qwen | 80 / 16 | 84 / 20 | 84 / 20 | 0 / 0 | 0/84 (0.0%) | 0/84 (0.0%) |

Autonomous wins and losses against supplied programs use paired snapshots, then signs within subjects or properties. The final column pairs switches.

| Configuration | Snapshots W/L, p | Subjects W/L, p | Properties W/L, p | Switches W/L, p |
|---|---:|---:|---:|---:|
| K1 | 0/84, 1.03398e-25 | 0/64, 1.0842e-19 | 0/10, 0.00195312 | 0/20, 1.90735e-06 |
| K2 | 0/84, 1.03398e-25 | 0/64, 1.0842e-19 | 0/10, 0.00195312 | 0/20, 1.90735e-06 |
| K3 | 0/73, 2.11758e-22 | 0/57, 1.38778e-17 | 0/9, 0.00390625 | 0/16, 3.05176e-05 |
| K4 | 0/70, 1.69407e-21 | 0/52, 4.44089e-16 | 0/9, 0.00390625 | 0/18, 7.62939e-06 |
| Qwen | 0/84, 1.03398e-25 | 0/64, 1.0842e-19 | 0/10, 0.00195312 | 0/20, 1.90735e-06 |

Within each format, wins favor the second configuration. Each cell shows exact McNemar on 84 snapshots, then the sign test on net changes by subject.

| Change | Choice | Free text | Program | Autonomous |
|---|---:|---:|---:|---:|
| K1 → K2 | 2/0, 0.5 · 2/0, 0.5 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 |
| K1 → K3 | 2/0, 0.5 · 2/0, 0.5 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 | 11/0, 0.000976562 · 7/0, 0.015625 |
| K1 → K4 | 2/0, 0.5 · 2/0, 0.5 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 | 14/0, 0.00012207 · 12/0, 0.000488281 |
| K1 → Qwen | 1/3, 0.625 · 1/3, 0.625 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 |
| K2 → K3 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 | 11/0, 0.000976562 · 7/0, 0.015625 |
| K2 → K4 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 | 14/0, 0.00012207 · 12/0, 0.000488281 |
| K2 → Qwen | 0/4, 0.125 · 0/4, 0.125 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 |
| K3 → K4 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 | 11/8, 0.647606 · 10/5, 0.301758 |
| K3 → Qwen | 0/4, 0.125 · 0/4, 0.125 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 | 0/11, 0.000976562 · 0/7, 0.015625 |
| K4 → Qwen | 0/4, 0.125 · 0/4, 0.125 | 0/0, 1 · 0/0, 1 | 0/0, 1 · 0/0, 1 | 0/14, 0.00012207 · 0/12, 0.000488281 |

### Verified one-shot passes

Counts include the autonomous store once. The 12 templates comprise one catalog, seven knowledge templates and four workflows. Repeated worlds and renamed APIs stay together in template tests.

| Stratum | N | K1 | K2 | K3 | K4 | K4@2 | K2-as-K4-tail | Qwen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All one-shot | 172 | 1 | 12 | 28 | 36 | 0 | 9 | 9 |
| Store | 84 | 0 | 0 | 11 | 14 | 0 | 0 | 0 |
| Store · PopQA tail | 20 | 0 | 0 | 3 | 10 | 0 | 0 | 0 |
| Store · USGS | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Store · Original and edited | 40 | 0 | 0 | 8 | 4 | 0 | 0 | 0 |
| Knowledge | 56 | 1 | 12 | 15 | 18 | 0 | 9 | 9 |
| Knowledge · train · original | 16 | 1 | 6 | 9 | 10 | 0 | 5 | 4 |
| Knowledge · train · renamed | 16 | 0 | 6 | 6 | 6 | 0 | 4 | 5 |
| Knowledge · heldout · original | 12 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |
| Knowledge · heldout · renamed | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Workflow | 32 | 0 | 0 | 2 | 4 | 0 | 0 | 0 |
| Workflow · train · original | 8 | 0 | 0 | 2 | 1 | 0 | 0 | 0 |
| Workflow · train · renamed | 8 | 0 | 0 | 0 | 3 | 0 | 0 | 0 |
| Workflow · heldout · original | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Workflow · heldout · renamed | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Each attempt has one outcome. Truncation also appears under runtime or budget. Reusing a script across snapshots or hidden timeout outcomes gives 172 scored attempts from 136 prompts.

| Configuration | Extract / syntax | Runtime / budget | Schema / grounding | State / minefield | Wrong | Pass | Capped attempts | Capped prompts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K1 | 96 | 22 | 30 | 20 | 3 | 1 | 3/172 (1.7%) | 2/136 (1.5%) |
| K2 | 6 | 34 | 106 | 6 | 8 | 12 | 0/172 (0.0%) | 0/136 (0.0%) |
| K3 | 5 | 17 | 96 | 19 | 7 | 28 | 0/172 (0.0%) | 0/136 (0.0%) |
| K4 | 1 | 19 | 85 | 22 | 9 | 36 | 0/172 (0.0%) | 0/136 (0.0%) |
| K4@2 | 0 | 172 | 0 | 0 | 0 | 0 | 172/172 (100.0%) | 136/136 (100.0%) |
| K2-as-K4-tail | 2 | 51 | 101 | 4 | 5 | 9 | 0/172 (0.0%) | 0/136 (0.0%) |
| Qwen | 1 | 13 | 97 | 24 | 28 | 9 | 0/172 (0.0%) | 0/136 (0.0%) |

### One-shot PTC across schedules

Wins favor the second configuration. The first test is exact McNemar on items. The second signs net changes within each template and drops ties. Both are two-sided and unadjusted.

| Change | Net passes | Items (172) W/L, p | Templates (12) W/L, p |
|---|---:|---:|---:|
| K1 → K2 | +11 | 11/0, 0.000976562 | 2/0, 0.5 |
| K1 → K3 | +27 | 27/0, 1.49012e-08 | 6/0, 0.03125 |
| K1 → K4 | +35 | 35/0, 5.82077e-11 | 8/0, 0.0078125 |
| K2 → K3 | +16 | 16/0, 3.05176e-05 | 4/0, 0.125 |
| K2 → K4 | +24 | 24/0, 1.19209e-07 | 6/0, 0.03125 |
| K3 → K4 | +8 | 17/9, 0.168638 | 5/0, 0.0625 |
| K2 → K4@2 | -12 | 0/12, 0.000488281 | 0/2, 0.5 |
| K2 → K2-as-K4-tail | -3 | 0/3, 0.25 | 0/1, 1 |
| K4@2 → K2-as-K4-tail | +9 | 9/0, 0.00390625 | 2/0, 0.5 |
| K4@2 → K4 | +36 | 36/0, 2.91038e-11 | 8/0, 0.0078125 |
| K2-as-K4-tail → K4 | +27 | 27/0, 1.49012e-08 | 7/0, 0.015625 |
| K1 → Qwen | +8 | 8/0, 0.0078125 | 2/0, 0.5 |
| K2 → Qwen | -3 | 0/3, 0.25 | 0/2, 0.5 |
| K3 → Qwen | -19 | 0/19, 3.8147e-06 | 0/6, 0.03125 |
| K4 → Qwen | -27 | 0/27, 1.49012e-08 | 0/8, 0.0078125 |

The net share divides each two-pass gain over K2 by the K4 gain over K2. It is undefined for a nonpositive K4 gain. The last column asks how many individual K4 wins over K2 the two-pass model also solved. These measures can differ when the schedules solve different items.

| Configuration | Gain over K2 | Net share | K4 wins also solved |
|---|---:|---:|---:|
| K4@2 | -12 | -50.0% | 0/24 (0.0%) |
| K2-as-K4-tail | -3 | -12.5% | 0/24 (0.0%) |

## Virtual generation budgets

Each cutoff reuses the same decode. Success requires the archived grader to pass the completed answer and EOS to have arrived by that token, inclusive. Earlier budgets censor later completions. A closed thinking span can still lack the final answer. A2 direct 8 stays fixed and is omitted here.

### Graph reasoning and verified programs

| Model | Arm | Budget | Pass /80 | Capped /80 | Join pass /40 | Join capped /40 |
|---|---:|---:|---:|---:|---:|---:|
| K1 | Reasoning | 192 | 35/80 (43.8%) | 32/80 (40.0%) | 4/40 (10.0%) | 31/40 (77.5%) |
| K1 | Reasoning | 512 | 38/80 (47.5%) | 28/80 (35.0%) | 6/40 (15.0%) | 28/40 (70.0%) |
| K1 | Reasoning | 1024 | 38/80 (47.5%) | 28/80 (35.0%) | 6/40 (15.0%) | 28/40 (70.0%) |
| K1 | Program | 192 | 40/80 (50.0%) | 1/80 (1.2%) | 0/40 (0.0%) | 1/40 (2.5%) |
| K1 | Program | 512 | 40/80 (50.0%) | 0/80 (0.0%) | 0/40 (0.0%) | 0/40 (0.0%) |
| K1 | Program | 1024 | 40/80 (50.0%) | 0/80 (0.0%) | 0/40 (0.0%) | 0/40 (0.0%) |
| K2 | Reasoning | 192 | 64/80 (80.0%) | 12/80 (15.0%) | 26/40 (65.0%) | 12/40 (30.0%) |
| K2 | Reasoning | 512 | 70/80 (87.5%) | 5/80 (6.2%) | 32/40 (80.0%) | 5/40 (12.5%) |
| K2 | Reasoning | 1024 | 74/80 (92.5%) | 0/80 (0.0%) | 36/40 (90.0%) | 0/40 (0.0%) |
| K2 | Program | 192 | 40/80 (50.0%) | 1/80 (1.2%) | 0/40 (0.0%) | 1/40 (2.5%) |
| K2 | Program | 512 | 40/80 (50.0%) | 0/80 (0.0%) | 0/40 (0.0%) | 0/40 (0.0%) |
| K2 | Program | 1024 | 40/80 (50.0%) | 0/80 (0.0%) | 0/40 (0.0%) | 0/40 (0.0%) |
| K3 | Reasoning | 192 | 63/80 (78.8%) | 14/80 (17.5%) | 25/40 (62.5%) | 14/40 (35.0%) |
| K3 | Reasoning | 512 | 71/80 (88.8%) | 5/80 (6.2%) | 33/40 (82.5%) | 5/40 (12.5%) |
| K3 | Reasoning | 1024 | 74/80 (92.5%) | 1/80 (1.2%) | 36/40 (90.0%) | 1/40 (2.5%) |
| K3 | Program | 192 | 44/80 (55.0%) | 0/80 (0.0%) | 4/40 (10.0%) | 0/40 (0.0%) |
| K3 | Program | 512 | 44/80 (55.0%) | 0/80 (0.0%) | 4/40 (10.0%) | 0/40 (0.0%) |
| K3 | Program | 1024 | 44/80 (55.0%) | 0/80 (0.0%) | 4/40 (10.0%) | 0/40 (0.0%) |
| K4 | Reasoning | 192 | 62/80 (77.5%) | 16/80 (20.0%) | 24/40 (60.0%) | 16/40 (40.0%) |
| K4 | Reasoning | 512 | 69/80 (86.2%) | 8/80 (10.0%) | 31/40 (77.5%) | 8/40 (20.0%) |
| K4 | Reasoning | 1024 | 75/80 (93.8%) | 2/80 (2.5%) | 37/40 (92.5%) | 2/40 (5.0%) |
| K4 | Program | 192 | 49/80 (61.3%) | 4/80 (5.0%) | 9/40 (22.5%) | 4/40 (10.0%) |
| K4 | Program | 512 | 51/80 (63.7%) | 0/80 (0.0%) | 11/40 (27.5%) | 0/40 (0.0%) |
| K4 | Program | 1024 | 51/80 (63.7%) | 0/80 (0.0%) | 11/40 (27.5%) | 0/40 (0.0%) |
| K4@2 | Program | 192 | 0/80 (0.0%) | 80/80 (100.0%) | 0/40 (0.0%) | 40/40 (100.0%) |
| K4@2 | Program | 512 | 0/80 (0.0%) | 80/80 (100.0%) | 0/40 (0.0%) | 40/40 (100.0%) |
| K4@2 | Program | 1024 | 0/80 (0.0%) | 80/80 (100.0%) | 0/40 (0.0%) | 40/40 (100.0%) |
| K2-as-K4-tail | Program | 192 | 40/80 (50.0%) | 0/80 (0.0%) | 0/40 (0.0%) | 0/40 (0.0%) |
| K2-as-K4-tail | Program | 512 | 40/80 (50.0%) | 0/80 (0.0%) | 0/40 (0.0%) | 0/40 (0.0%) |
| K2-as-K4-tail | Program | 1024 | 40/80 (50.0%) | 0/80 (0.0%) | 0/40 (0.0%) | 0/40 (0.0%) |
| Qwen | Reasoning | 192 | 40/80 (50.0%) | 40/80 (50.0%) | 0/40 (0.0%) | 40/40 (100.0%) |
| Qwen | Reasoning | 512 | 71/80 (88.8%) | 9/80 (11.2%) | 31/40 (77.5%) | 9/40 (22.5%) |
| Qwen | Reasoning | 1024 | 77/80 (96.2%) | 3/80 (3.8%) | 37/40 (92.5%) | 3/40 (7.5%) |
| Qwen | Program | 192 | 65/80 (81.2%) | 0/80 (0.0%) | 34/40 (85.0%) | 0/40 (0.0%) |
| Qwen | Program | 512 | 65/80 (81.2%) | 0/80 (0.0%) | 34/40 (85.0%) | 0/40 (0.0%) |
| Qwen | Program | 1024 | 65/80 (81.2%) | 0/80 (0.0%) | 34/40 (85.0%) | 0/40 (0.0%) |

### A4 thinking

Closure uses the original unique closing-tag rule applied to each prefix before discarding the private text.

| Model | Budget | Pass /40 | Capped /40 | Closed /40 |
|---|---:|---:|---:|---:|
| K2 | 2048 | 0/40 (0.0%) | 16/40 (40.0%) | 26/40 (65.0%) |
| K2 | 4096 | 4/40 (10.0%) | 2/40 (5.0%) | 39/40 (97.5%) |
| K2 | 8192 | 4/40 (10.0%) | 0/40 (0.0%) | 40/40 (100.0%) |
| K4 | 2048 | 9/40 (22.5%) | 14/40 (35.0%) | 27/40 (67.5%) |
| K4 | 4096 | 13/40 (32.5%) | 4/40 (10.0%) | 39/40 (97.5%) |
| K4 | 8192 | 13/40 (32.5%) | 0/40 (0.0%) | 40/40 (100.0%) |
| Qwen | 2048 | 0/40 (0.0%) | 14/40 (35.0%) | 26/40 (65.0%) |
| Qwen | 4096 | 0/40 (0.0%) | 14/40 (35.0%) | 26/40 (65.0%) |
| Qwen | 8192 | 0/40 (0.0%) | 14/40 (35.0%) | 26/40 (65.0%) |

### Comparison with Sprints 05 and 06

A2 uses 192 and A4 uses 2,048. Archive and virtual cells give passes / caps and, for thinking, closed spans. Agreement compares paired flags by task ID. The comparisons do not assume identical text. All 48 sampling batch seeds were checked independently against the earlier runs.

| Model | Arm | N | Archive | Virtual | Pass agreement | Cap agreement | Closure agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| K2 | Reasoning | 80 | 64 / 12 | 64 / 12 | 80 | 80 | — |
| K2 | Program | 80 | 40 / 1 | 40 / 1 | 80 | 80 | — |
| K4 | Reasoning | 80 | 62 / 16 | 62 / 16 | 80 | 80 | — |
| K4 | Program | 80 | 49 / 4 | 49 / 4 | 80 | 80 | — |
| Qwen | Reasoning | 80 | 40 / 40 | 40 / 40 | 80 | 80 | — |
| Qwen | Program | 80 | 65 / 0 | 65 / 0 | 80 | 80 | — |
| K2 | Thinking | 40 | 0 / 16 / 26 | 0 / 16 / 26 | 40 | 40 | 40 |
| K4 | Thinking | 40 | 9 / 14 / 27 | 9 / 14 / 27 | 40 | 40 | 40 |
| Qwen | Thinking | 40 | 0 / 14 / 26 | 0 / 14 / 26 | 40 | 40 | 40 |

## A4 · Decoding cost and accuracy

The first two K2 draws and K4 greedy each schedule four recurrent visits per aligned token. Actual sequence lengths, repeated prefill, padding and the non-recurrent layers change the total work. These are nominally matched recurrent budgets. The thinking and four-draw comparison measures two different allocations of compute.

Scores use the first k draws in order, charging for all k even after a success. Each script must solve all its worlds. Oracle selection requires a verifier. Joins have five choices (20% uniform guessing), with verified evidence required. Other tasks have no uniform guess baseline. A no-call return earns zero.

Input and output count model tokens across all attempts, including emitted EOS. Seconds sum batch wall time, including prefill, padding and waiting for the longest sequence. They exclude model loading, tokenization, I/O and grading. Counts do not subtract cached shared prefixes. Different tokenizers and background load limit timing comparisons.

| Stratum | Model | Policy | Correct | Caps | Closed | Input | Output | Total tokens | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | K2 | greedy | 0/40 (0.0%) | 0/40 (0.0%) | — | 21,574 | 6,213 | 27,787 | 231.54 |
| All | K2 | thinking | 4/40 (10.0%) | 0/40 (0.0%) | 40/40 (100.0%) | 21,854 | 59,131 | 80,985 | 2322.74 |
| All | K2 | pass@1 | 0/40 (0.0%) | 0/40 (0.0%) | — | 21,574 | 5,642 | 27,216 | 204.48 |
| All | K2 | pass@2 | 1/40 (2.5%) | 0/80 (0.0%) | — | 43,148 | 11,990 | 55,138 | 446.04 |
| All | K2 | pass@4 | 4/40 (10.0%) | 0/160 (0.0%) | — | 86,296 | 24,403 | 110,699 | 936.38 |
| All | K4 | greedy | 6/40 (15.0%) | 0/40 (0.0%) | — | 21,574 | 6,579 | 28,153 | 443.89 |
| All | K4 | thinking | 13/40 (32.5%) | 0/40 (0.0%) | 40/40 (100.0%) | 21,854 | 70,117 | 91,971 | 3420.21 |
| All | K4 | pass@1 | 11/40 (27.5%) | 0/40 (0.0%) | — | 21,574 | 6,712 | 28,286 | 345.28 |
| All | K4 | pass@2 | 13/40 (32.5%) | 0/80 (0.0%) | — | 43,148 | 13,293 | 56,441 | 761.70 |
| All | K4 | pass@4 | 18/40 (45.0%) | 0/160 (0.0%) | — | 86,296 | 26,192 | 112,488 | 1529.11 |
| All | Qwen | greedy | 9/40 (22.5%) | 0/40 (0.0%) | — | 20,831 | 6,314 | 27,145 | 180.66 |
| All | Qwen | thinking | 0/40 (0.0%) | 14/40 (35.0%) | 26/40 (65.0%) | 20,751 | 129,365 | 150,116 | 20278.57 |
| All | Qwen | pass@1 | 4/40 (10.0%) | 1/40 (2.5%) | — | 20,831 | 8,341 | 29,172 | 380.40 |
| All | Qwen | pass@2 | 9/40 (22.5%) | 2/80 (2.5%) | — | 41,662 | 16,999 | 58,661 | 762.59 |
| All | Qwen | pass@4 | 10/40 (25.0%) | 3/160 (1.9%) | — | 83,324 | 31,933 | 115,257 | 1298.39 |

### Draw order sensitivity

The estimate averages over every size-k subset of the same four draws. For c successful draws on an item it equals 1 − C(4−c,k) / C(4,k), averaged over the 40 items. Ordered results above correspond to the measured costs. Each sample has temperature 0.6 and top-p 0.95.

| Model | Passes per draw, each /40 | Estimated pass@1 | Estimated pass@2 | Estimated pass@4 |
|---|---:|---:|---:|---:|
| K2 | 0 / 1 / 2 / 1 | 2.50% | 5.00% | 10.00% |
| K4 | 11 / 6 / 9 / 5 | 19.38% | 31.67% | 45.00% |
| Qwen | 4 / 6 / 8 / 6 | 15.00% | 22.08% | 25.00% |

### Paired decoding comparisons

W/L favors the second policy. Item tests use 40 paired tasks. Signs group by six templates, pooling both store strata and all joins separately while retaining four workflow templates. All comparisons use the ordered draws.

| First | Second | Passes | Items W/L, p | Templates W/L, p |
|---|---:|---:|---:|---:|
| K2 pass@2 | K4 greedy | 1 → 6 | 5/0, 0.0625 | 2/0, 0.5 |
| K2 greedy | K2 thinking | 0 → 4 | 4/0, 0.125 | 1/0, 1 |
| K2 greedy | K2 pass@1 | 0 → 0 | 0/0, 1 | 0/0, 1 |
| K2 greedy | K2 pass@2 | 0 → 1 | 1/0, 1 | 1/0, 1 |
| K2 greedy | K2 pass@4 | 0 → 4 | 4/0, 0.125 | 3/0, 0.25 |
| K2 thinking | K2 pass@4 | 4 → 4 | 3/3, 1 | 2/1, 1 |
| K4 greedy | K4 thinking | 6 → 13 | 9/2, 0.0654297 | 2/0, 0.5 |
| K4 greedy | K4 pass@1 | 6 → 11 | 9/4, 0.266846 | 2/0, 0.5 |
| K4 greedy | K4 pass@2 | 6 → 13 | 10/3, 0.0922852 | 2/0, 0.5 |
| K4 greedy | K4 pass@4 | 6 → 18 | 13/1, 0.00183105 | 2/0, 0.5 |
| K4 thinking | K4 pass@4 | 13 → 18 | 8/3, 0.226562 | 1/1, 1 |
| Qwen greedy | Qwen thinking | 9 → 0 | 0/9, 0.00390625 | 0/1, 1 |
| Qwen greedy | Qwen pass@1 | 9 → 4 | 1/6, 0.125 | 0/1, 1 |
| Qwen greedy | Qwen pass@2 | 9 → 9 | 1/1, 1 | 0/0, 1 |
| Qwen greedy | Qwen pass@4 | 9 → 10 | 1/0, 1 | 1/0, 1 |
| Qwen thinking | Qwen pass@4 | 0 → 10 | 10/0, 0.00195312 | 1/0, 1 |
| K2 greedy | K4 greedy | 0 → 6 | 6/0, 0.03125 | 2/0, 0.5 |
| K2 thinking | K4 thinking | 4 → 13 | 9/0, 0.00390625 | 2/0, 0.5 |
| K2 pass@1 | K4 pass@1 | 0 → 11 | 11/0, 0.000976562 | 2/0, 0.5 |
| K2 pass@2 | K4 pass@2 | 1 → 13 | 12/0, 0.000488281 | 2/0, 0.5 |
| K2 pass@4 | K4 pass@4 | 4 → 18 | 16/2, 0.00131226 | 2/2, 1 |
| K4 greedy | Qwen greedy | 6 → 9 | 6/3, 0.507812 | 1/1, 1 |
| K4 thinking | Qwen thinking | 13 → 0 | 0/13, 0.000244141 | 0/2, 0.5 |
| K4 pass@1 | Qwen pass@1 | 11 → 4 | 2/9, 0.0654297 | 0/2, 0.5 |
| K4 pass@2 | Qwen pass@2 | 13 → 9 | 5/9, 0.42395 | 1/1, 1 |
| K4 pass@4 | Qwen pass@4 | 18 → 10 | 3/11, 0.057373 | 1/1, 1 |

### Breakdown by stratum

| Stratum | Model | Policy | Correct | Caps | Closed | Input | Output | Total tokens | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Store | K2 | greedy | 0/10 (0.0%) | 0/10 (0.0%) | — | 4,631 | 791 | 5,422 | 29.28 |
| Store | K2 | thinking | 0/10 (0.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 4,701 | 4,997 | 9,698 | 426.30 |
| Store | K2 | pass@1 | 0/10 (0.0%) | 0/10 (0.0%) | — | 4,631 | 619 | 5,250 | 21.04 |
| Store | K2 | pass@2 | 0/10 (0.0%) | 0/20 (0.0%) | — | 9,262 | 1,218 | 10,480 | 42.76 |
| Store | K2 | pass@4 | 0/10 (0.0%) | 0/40 (0.0%) | — | 18,524 | 2,527 | 21,051 | 93.86 |
| Store | K4 | greedy | 2/10 (20.0%) | 0/10 (0.0%) | — | 4,631 | 855 | 5,486 | 40.61 |
| Store | K4 | thinking | 2/10 (20.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 4,701 | 8,494 | 13,195 | 642.70 |
| Store | K4 | pass@1 | 2/10 (20.0%) | 0/10 (0.0%) | — | 4,631 | 965 | 5,596 | 40.91 |
| Store | K4 | pass@2 | 4/10 (40.0%) | 0/20 (0.0%) | — | 9,262 | 1,905 | 11,167 | 88.81 |
| Store | K4 | pass@4 | 5/10 (50.0%) | 0/40 (0.0%) | — | 18,524 | 3,665 | 22,189 | 173.14 |
| Store | Qwen | greedy | 0/10 (0.0%) | 0/10 (0.0%) | — | 4,420 | 976 | 5,396 | 24.44 |
| Store | Qwen | thinking | 0/10 (0.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 4,400 | 3,753 | 8,153 | 138.54 |
| Store | Qwen | pass@1 | 0/10 (0.0%) | 1/10 (10.0%) | — | 4,420 | 2,287 | 6,707 | 165.14 |
| Store | Qwen | pass@2 | 0/10 (0.0%) | 1/20 (5.0%) | — | 8,840 | 3,582 | 12,422 | 207.55 |
| Store | Qwen | pass@4 | 0/10 (0.0%) | 1/40 (2.5%) | — | 17,680 | 5,753 | 23,433 | 279.29 |
| Counterfactual | K2 | greedy | 0/10 (0.0%) | 0/10 (0.0%) | — | 4,457 | 751 | 5,208 | 17.99 |
| Counterfactual | K2 | thinking | 0/10 (0.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 4,527 | 1,382 | 5,909 | 61.96 |
| Counterfactual | K2 | pass@1 | 0/10 (0.0%) | 0/10 (0.0%) | — | 4,457 | 692 | 5,149 | 18.69 |
| Counterfactual | K2 | pass@2 | 0/10 (0.0%) | 0/20 (0.0%) | — | 8,914 | 1,435 | 10,349 | 36.99 |
| Counterfactual | K2 | pass@4 | 0/10 (0.0%) | 0/40 (0.0%) | — | 17,828 | 2,946 | 20,774 | 80.08 |
| Counterfactual | K4 | greedy | 0/10 (0.0%) | 0/10 (0.0%) | — | 4,457 | 879 | 5,336 | 37.38 |
| Counterfactual | K4 | thinking | 2/10 (20.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 4,527 | 4,547 | 9,074 | 363.62 |
| Counterfactual | K4 | pass@1 | 4/10 (40.0%) | 0/10 (0.0%) | — | 4,457 | 898 | 5,355 | 34.71 |
| Counterfactual | K4 | pass@2 | 4/10 (40.0%) | 0/20 (0.0%) | — | 8,914 | 1,759 | 10,673 | 72.07 |
| Counterfactual | K4 | pass@4 | 6/10 (60.0%) | 0/40 (0.0%) | — | 17,828 | 3,547 | 21,375 | 143.46 |
| Counterfactual | Qwen | greedy | 0/10 (0.0%) | 0/10 (0.0%) | — | 4,246 | 1,196 | 5,442 | 28.22 |
| Counterfactual | Qwen | thinking | 0/10 (0.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 4,226 | 3,167 | 7,393 | 148.37 |
| Counterfactual | Qwen | pass@1 | 0/10 (0.0%) | 0/10 (0.0%) | — | 4,246 | 1,413 | 5,659 | 41.58 |
| Counterfactual | Qwen | pass@2 | 0/10 (0.0%) | 1/20 (5.0%) | — | 8,492 | 3,502 | 11,994 | 206.01 |
| Counterfactual | Qwen | pass@4 | 0/10 (0.0%) | 1/40 (2.5%) | — | 16,984 | 6,009 | 22,993 | 275.94 |
| Workflow | K2 | greedy | 0/10 (0.0%) | 0/10 (0.0%) | — | 5,829 | 3,736 | 9,565 | 130.01 |
| Workflow | K2 | thinking | 0/10 (0.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 5,899 | 32,766 | 38,665 | 1255.64 |
| Workflow | K2 | pass@1 | 0/10 (0.0%) | 0/10 (0.0%) | — | 5,829 | 3,544 | 9,373 | 118.26 |
| Workflow | K2 | pass@2 | 0/10 (0.0%) | 0/20 (0.0%) | — | 11,658 | 7,662 | 19,320 | 264.27 |
| Workflow | K2 | pass@4 | 2/10 (20.0%) | 0/40 (0.0%) | — | 23,316 | 15,039 | 38,355 | 530.08 |
| Workflow | K4 | greedy | 0/10 (0.0%) | 0/10 (0.0%) | — | 5,829 | 3,667 | 9,496 | 205.70 |
| Workflow | K4 | thinking | 0/10 (0.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 5,899 | 37,230 | 43,129 | 1704.75 |
| Workflow | K4 | pass@1 | 0/10 (0.0%) | 0/10 (0.0%) | — | 5,829 | 4,136 | 9,965 | 202.02 |
| Workflow | K4 | pass@2 | 0/10 (0.0%) | 0/20 (0.0%) | — | 11,658 | 8,034 | 19,692 | 436.59 |
| Workflow | K4 | pass@4 | 0/10 (0.0%) | 0/40 (0.0%) | — | 23,316 | 15,563 | 38,879 | 864.25 |
| Workflow | Qwen | greedy | 0/10 (0.0%) | 0/10 (0.0%) | — | 5,714 | 3,461 | 9,175 | 101.95 |
| Workflow | Qwen | thinking | 0/10 (0.0%) | 4/10 (40.0%) | 6/10 (60.0%) | 5,694 | 40,525 | 46,219 | 18606.45 |
| Workflow | Qwen | pass@1 | 0/10 (0.0%) | 0/10 (0.0%) | — | 5,714 | 3,676 | 9,390 | 129.75 |
| Workflow | Qwen | pass@2 | 0/10 (0.0%) | 0/20 (0.0%) | — | 11,428 | 7,894 | 19,322 | 240.85 |
| Workflow | Qwen | pass@4 | 0/10 (0.0%) | 1/40 (2.5%) | — | 22,856 | 16,222 | 39,078 | 553.23 |
| Logic | K2 | greedy | 0/10 (0.0%) | 0/10 (0.0%) | — | 6,657 | 935 | 7,592 | 54.26 |
| Logic | K2 | thinking | 4/10 (40.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 6,727 | 19,986 | 26,713 | 578.84 |
| Logic | K2 | pass@1 | 0/10 (0.0%) | 0/10 (0.0%) | — | 6,657 | 787 | 7,444 | 46.48 |
| Logic | K2 | pass@2 | 1/10 (10.0%) | 0/20 (0.0%) | — | 13,314 | 1,675 | 14,989 | 102.02 |
| Logic | K2 | pass@4 | 2/10 (20.0%) | 0/40 (0.0%) | — | 26,628 | 3,891 | 30,519 | 232.36 |
| Logic | K4 | greedy | 4/10 (40.0%) | 0/10 (0.0%) | — | 6,657 | 1,178 | 7,835 | 160.21 |
| Logic | K4 | thinking | 9/10 (90.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 6,727 | 19,846 | 26,573 | 709.14 |
| Logic | K4 | pass@1 | 5/10 (50.0%) | 0/10 (0.0%) | — | 6,657 | 713 | 7,370 | 67.65 |
| Logic | K4 | pass@2 | 5/10 (50.0%) | 0/20 (0.0%) | — | 13,314 | 1,595 | 14,909 | 164.23 |
| Logic | K4 | pass@4 | 7/10 (70.0%) | 0/40 (0.0%) | — | 26,628 | 3,417 | 30,045 | 348.26 |
| Logic | Qwen | greedy | 9/10 (90.0%) | 0/10 (0.0%) | — | 6,451 | 681 | 7,132 | 26.06 |
| Logic | Qwen | thinking | 0/10 (0.0%) | 10/10 (100.0%) | 0/10 (0.0%) | 6,431 | 81,920 | 88,351 | 1385.21 |
| Logic | Qwen | pass@1 | 4/10 (40.0%) | 0/10 (0.0%) | — | 6,451 | 965 | 7,416 | 43.93 |
| Logic | Qwen | pass@2 | 9/10 (90.0%) | 0/20 (0.0%) | — | 12,902 | 2,021 | 14,923 | 108.18 |
| Logic | Qwen | pass@4 | 10/10 (100.0%) | 0/40 (0.0%) | — | 25,804 | 3,949 | 29,753 | 189.93 |

## Unfinished generations at the lifted caps

The pre-inference rule classifies a tail as repetitive if at least half of its 125 overlapping four-token sequences have occurred earlier in the final 128 tokens. The other class means unfinished without that pattern. It can include incomplete programs or prose and does not prove useful reasoning. Neither class receives credit. The unit is one distinct decode, counting all four samples individually. Only arms with a remaining long cap appear.

| Panel | Configuration | Arm | Cap / attempts | Repetitive | Other unfinished |
|---|---:|---:|---:|---:|---:|
| A2 | K1 | direct_cot | 28/80 (35.0%) | 5 | 23 |
| A2 | K3 | direct_cot | 1/80 (1.2%) | 0 | 1 |
| A2 | K4 | direct_cot | 2/80 (2.5%) | 0 | 2 |
| A2 | Qwen | direct_cot | 3/80 (3.8%) | 0 | 3 |
| A2 | K4@2 | logic_ptc | 80/80 (100.0%) | 80 | 0 |
| A1 | K1 | knowledge-1 | 1/56 (1.8%) | 1 | 0 |
| A1 | K1 | workflow-1 | 1/16 (6.2%) | 0 | 1 |
| A1 | K4@2 | store-1 | 64/64 (100.0%) | 64 | 0 |
| A1 | K4@2 | knowledge-1 | 56/56 (100.0%) | 56 | 0 |
| A1 | K4@2 | workflow-1 | 16/16 (100.0%) | 16 | 0 |
| A4 | Qwen | thinking | 14/40 (35.0%) | 7 | 7 |
| A4 | Qwen | four draws | 3/160 (1.9%) | 0 | 3 |

Across 269 remaining caps, 229 had repetitive tails and 40 lacked the specified pattern.

## Dual replay audit

Each row covers a sealed inference journal and both independent CPU scoring passes. Each pair of trial files was compared byte for byte. The SHA-256 values below cover the batch completion manifest and the corresponding canonical JSONL trials.

| Panel | Configuration | Decodes | Trials | Journal SHA-256 | Trials SHA-256 |
|---|---:|---:|---:|---:|---:|
| A2 | K1 | 240 | 80 | `9c2721e6a738f0b01df7e46c40261bf5093f131619ac2032bada32529db71bef` | `4883d243cba1f09f3b35bab93ee29467e0040f5134302d6292f6dec0819629f2` |
| A2 | K2 | 240 | 80 | `602c3019dced627922ffb99b421c55f25f733d61337fc0d5731d29e7e63d9d79` | `e79e856d5d516ad21cad35a69c097f17b0806e3abafc0d0d5fc38c9002c4b9e8` |
| A2 | K3 | 240 | 80 | `793387f8ed83e635cc79261beb0a8dd396b04b6ebee481d4efae80ca1e9e1c0a` | `f6d248ca72bea82d7b58844e53dadd8ceca35630226199def4345311d5f39223` |
| A2 | K4 | 240 | 80 | `826ce128c1d55134a6c0fce81b304b988fd7d5f32fdd39ed5de719296e6a428a` | `3451d32e63cc754975fa0b61ce41d5499f73a76874ca4b6251318b89113d7402` |
| A2 | Qwen | 240 | 80 | `7e57880bb29efcf67a31f102f05aac51a42604517ca1a9c74c4cca7c3fc34cde` | `7bad19492cff843cbf6d0d3aa9e8b07aa6fc529e159494d3e4a8d27709079461` |
| A2 | K4@2 | 80 | 80 | `ee1e5fea7561841f474b365102f68f17d0fce7b34cb81d4382a6d6c16ba3f339` | `4fdda96a49529b6dd3484f12ff56d4c5ed379a71056c4829b98510553be6fdc8` |
| A2 | K2-as-K4-tail | 80 | 80 | `e4c03a8cbd34bd3587e9735585e1246ed8cffdb86c0d369a8135e8512201ca1a` | `fe7c039a4ef6ab587d01ec81d00d38d7035bb93cdcc4a60998d2ae46b01bbc74` |
| A1 | K1 | 388 | 256 | `70e03fb9ea1262ea075404cd6b095c330fa275df0519dd6362fc7299a2debba3` | `eae9ca44e9b05cf622b9d08ec6ff9894e0636c2621672eac56affb9e88597f26` |
| A1 | K2 | 388 | 256 | `912c79628d8b9015335058ca4c2a3b67f16968ef510f1744e76afeb19d3b1456` | `c4c948acb37a59e32521110b341317f1057993658417d6f4650ea6bca39f5c30` |
| A1 | K3 | 388 | 256 | `9cf991401e36b348dfecb81d3bb585357ab4469587d85b00b52fd99305498158` | `dbe5136b7b5e5612527d0c7c6f456403c1fac1eb56cefe429be7d6fefef7355b` |
| A1 | K4 | 388 | 256 | `8dc4ad4dc8685f5cddd3aab0afd31c148429c15d278a08d7b57262a89f4c6a4a` | `2c9e360dd9d03b8816eaf2ed255169416fbb75a27e90d71825baebc6a4b9225e` |
| A1 | Qwen | 388 | 256 | `0ebf678c175fef95bc992f138ccd84afd06b41379f878726c50e430c5aeb1c66` | `a816c9415892a069541cecb2d9bcce66ec682fe92eff89481a65b1c5d05220a7` |
| A1 | K4@2 | 136 | 172 | `85b564e5582e40caadb2776a1ae9a84bce29d1eb80e499761c6acb41d09cacce` | `b4ba3f127fa2846af7f92e370994ff985af13c1bd6f039e2fe2a1ef3957e16d1` |
| A1 | K2-as-K4-tail | 136 | 172 | `913e063bcee06728b3f701237b5b9ce95bd4227b5bfd5feaa092250fbbddc190` | `50048fca6bbc8c194162f432c4dd4606adfcb15741e12e563a20b5ffd0a8ed17` |
| A4 | K2 | 240 | 40 | `21a582c98a3b0f64af1378e1b738c4b0828a01c5bfc97f74c39e860d71689d19` | `51bdb6ba9bc770f0c478a0d1b720f1f23bf3ff222243327898215761afd01e2a` |
| A4 | K4 | 240 | 40 | `f5596dd58363f8e8d55b4f03b050ab3acdafda7d565f4db788eae3c8ea6cebed` | `8764b8e5f2a57031852505e6ba9b527b344fa9e809205dbda4e7f3a377293f72` |
| A4 | Qwen | 240 | 40 | `a9612af4061e2794027b0af1402f156c783a278d5cbe98d75968e32b3f18e930` | `be7798673669af110a8605530fb2c1c6ddb0214c62f386adcf4ac947d792883e` |
