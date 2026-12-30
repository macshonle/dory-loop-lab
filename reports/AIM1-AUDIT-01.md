# Aim 1 audit · Tool use, loop conditioning and thinking

**The join advantage depends on what the prompt teaches.** In the [original archive](LIFTED-CAPS-V1.md), K4 solved 11 joins that K2 missed as programs. K2 already got **10 of those 11** right in writing. All 11 K4 successes and all 34 Qwen successes survive a stricter check for a successful owner call at the root. This pattern points to a difference in producing executable programs on this template. An 11-item gain in graph reasoning would be a stronger claim than the evidence supports.

## What changes the conclusion?

| Question | Finding | Implication for Aim 1 |
|---|---|---|
| Does the original grader inflate join success? | Zero passes lost across six archived schedules. Every successful program made the root owner call in both executions. | Retain the scores. Successful invocation alone cannot establish that the program relied on the returned values. |
| Does better documentation suffice? | On the original presentation, K2 made 1 → 28 valid calls and solved 0 → 3. K4 made 16 → 38 valid calls and solved 9 → 14. | Clarifying the argument fixes a frequent API error. Many calls still fail to yield the correct option. |
| What happens with a worked example? | With the example, K2 and K4 both passed 40/40 under **both** presentations and **both** tool result orders, with or without the clarification. | This template reaches ceiling. The example demonstrates the owner call **and** the set comparison. Transfer to different templates is untested. |
| Does one retry help? | Zero additional passes from 127 fresh retries and 63 retries on archived first answers. | Feedback was often just a generic argument error. This tests one feedback policy. |
| Does the Qwen writing advantage survive schema relaxation? | Ignoring unsupported fields on seven five-hop cases changes 14/2 writing wins/losses to 7/2, exact p = .00418 → .17969. | Keep the benchmark score and disclose the sensitivity. |
| Does matching K2’s budget isolate a depth benefit? | Four visits with budget ½ produced a constant token until the cap on all 320 generations. | This schedule breaks decoding. Accuracy under it cannot resolve how many useful reasoning steps the model performed. |
| Does K4 benefit from model-card sampling? | One sampled thinking draw gave **14/40**, against 13/40 for greedy thinking and 18/40 for the four-draw oracle. All 40 sampled responses closed and stopped in budget. | The net change versus greedy was one item, with 5 wins and 4 losses, p = 1. No workflow passed. |

The [A4 comparison](#qwen-model-card-sampling-on-the-razer) uses **4/40** for Qwen at 8,192 tokens and **6/40** at 32,768. At the matched cap, the three possible item pairings all favor Dory (exact p from .00195 to .01294). Grouping by template gives p = .5. The published Razer totals alone cannot identify the exact item overlap.

## Implications for the review

**Separate using the tool from answering correctly.** The valid-call gain with the clarification alone was large on the original presentation (K2 28 wins and 1 loss, K4 23 and 1). The corresponding strict answer changes were 3/0 and 10/5, p = .25 and .30176. With the clarification, K4 still led K2 on the original presentation by 12/1 discordances (p = .00342), but the four depth groups gave 4/0 (p = .125). The worked example alone removed the difference on every graph. A clean follow-up would vary the invocation and the set comparison separately and test transfer on new templates.

**Keep first-attempt accuracy and recovery separate.** The fresh K2 and K4 runs supplied 74 and 53 retry opportunities across the two presentations. Of these, 123 followed a schema or grounding error and four followed a runtime error. Another 38 and 25 came from archived K2 and K4 answers. Every retry still failed. These counts describe attempts on overlapping graphs. No retry was triggered in either worked-example condition.

**Check the A4 signal against its costs.** Relative to greedy thinking, sampled K4 gained one Store and one Counterfactual item in aggregate and lost one join. It emitted 79,423 tokens versus 70,117. It finished every workflow but lost eight to state or minefield checks and two to runtime or budget errors. Increasing the generation cap alone would leave all of these outcomes unchanged on the recorded draws. A separate post-hoc check applied the A2 strict owner rule to every passing A4 join draw in both executions. All 8 sampled thinking passes, all 9 greedy thinking passes and all 13 passing non-thinking draws across 7 pass@4 items survived. The primary A4 comparison retains the original grader for both models.

**Account for the verifier.** Against K4 pass@4, the sampled thinking draw won five items and lost nine (p = .42395). The four-draw score counts an item as correct if any candidate passes. A deployment would need a reliable way to choose that candidate. The one-draw experiment also leaves substantial uncertainty about variation with the sampling seed.

**Use the correct Qwen cutoff.** The comparable limit is 8,192 generated tokens on both models. The 6/40 figure belongs to the longer Qwen allowance. The Razer general sampler uses extra filters, so this comparison concerns two recommended policies. Qwen’s gain over greedy Qwen comes from a single template. The comparison with sampled Dory is sensitive to grouping, with two positive template groups out of six and no negative groups (p = .5).

## Reading the comparisons

The A2 panel has 40 reachability graphs and 40 joins, ten per depth from three to six hops in each family. There are five answer options. Uniform guessing gives a 20% letter hit rate. A bare literal fails the program grounding rule. A4 reuses the original 40 tasks, including ten joins. These panels overlap. Each comparison uses matched item IDs. Prompt variants, executable result orders, retry attempts and virtual cutoffs do not increase the sample size.

W/L counts discordant items. For an arrow, wins favor the setting on the right. Otherwise the table names the focal policy. We report two-sided exact McNemar p-values, computed as the doubled smaller binomial tail under equal win and loss probability, capped at one. Grouped columns apply the exact sign test to the net change within each group, dropping ties and assigning p = 1 if all tie. A2 groups by hop within a family, by family × hop across the full panel, and where shown by family alone. Four depth groups can yield at best p = .125. A4 uses the original template and task clusters. These are paired sensitivity analyses on reused panels with no multiplicity correction. Small item-level p-values need particular caution when few templates account for all the changes.

The [archived analysis](#archived-a2-audit) uses the actual Sprint 07 generations. The [new join experiment](#join-interventions) compares freshly generated controls with the same smaller batch layout as the interventions. In particular, the original-presentation K4 join count is **11/40 archived** and **9/40 fresh**. The [budget comparison](#four-visits-with-the-k2-budget-signal) gives both references. The archive varied tool result order only. We additionally varied the order of facts displayed to the model.

## Archived A2 audit

This CPU-only analysis verifies the original prompt plan, rendered batch requests, the source hashes frozen by Sprint 07 and both replay receipts against the [published journal and trial digests](LIFTED-CAPS-V1.md#dual-replay-audit). The `freeze.json` SHA-256 is `f5a8061a45e558d4918ab3261eab1cebcee7d0b811d176a39085fec05d2d850b`. The original data remain read-only.

### Exact tool documentation and thinking marker

The following is the verbatim A2 program system message from `logic_v2.prompt`, including the only worked example. Dory and Qwen saw the same message content. The old `logic_ptc_192` key identifies the template. The archived token budget was 1,024.

```text
Write one executable Psychoscript JavaScript program, no fences or explanation. Use the logic namespace and top-level return of only the correct letter A–E. All displayed rows are already loaded. choices is an object mapping option letters to package names for package questions, or arrays of team names for owner-set questions. Results are unordered. Match sets exactly. await logic.query_reach({start}) returns an array of all package names reached by one or more dep edges. await logic.run_rules({start,relation:"owner"}) returns an array of owners of reached packages. await logic.assert_facts({relation,rows}) can insert unary or binary arrays into a fresh relation. Use string IDs. Every question has one matching option.
Example: One edge Birch→Ford. Starting at Birch, which package is reached? A. Bay  B. Ford
Response:
const nodes = await logic.query_reach({start:"Birch"});
for (const key of Object.keys(choices)) {
  if (nodes.includes(choices[key])) return key;
}
```

For A4 thinking, `decode_panel.thinking` appended two newlines and the literal marker `{reasoning effort: efficient}` **inside Dory’s final user message**, then closed that message and opened the assistant’s thinking span. The exact suffix after the question, with newlines escaped, was

```text
\n\n{reasoning effort: efficient}<|im_end|>\n<|im_start|>assistant\n<think>\n
```

A2 programs used thinking off. Qwen’s native A4 thinking opening did not include the Dory marker.

### Strict owner evidence in the archived A2 panel

One program per graph was executed twice, with the ordinary and reversed result lists. The two orders are executions of the same generated script. Each of the 240 model–graph pairs had identical diagnoses in both orders. Count each graph once. Tail denotes `K2-as-K4-tail`.

The original grader accepts the right letter after either a grounded reach query or a successful root owner call. The strict grader additionally requires an accepted host event for `run_rules` with the exact string root, relation `owner` and a nonempty result, in both executions. Rejected calls and off-root calls give no credit. This verifies invocation, without proving that the script used the returned values.

| Model | Returns /40 | Root owner /40 | Original | Strict | Pass via reach alone | Pass with neither | Strict vs original W/L, p |
|---|---:|---:|---:|---:|---:|---:|---:|
| K1 | 38 | 0 | 0 | 0 | 0 | 0 | 0/0, 1 |
| K2 | 0 | 0 | 0 | 0 | 0 | 0 | 0/0, 1 |
| K3 | 6 | 6 | 4 | 4 | 0 | 0 | 0/0, 1 |
| K4 | 14 | 14 | 11 | 11 | 0 | 0 | 0/0, 1 |
| Tail | 28 | 0 | 0 | 0 | 0 | 0 | 0/0, 1 |
| Qwen | 40 | 40 | 34 | 34 | 0 | 0 | 0/0, 1 |

All **34/34 Qwen passes** included a successful owner call from the root. All six other Qwen joins also queried owners and returned null. There were no archived passes lost under the stricter rule. The grouped exact sign tests therefore also give 0/0, p = 1 at every schedule.

### All forty joins per model

The following exhaustive buckets count the same items in each order. Owner right and owner wrong require a successful owner call and a normal return. Wrong includes null. Array includes a rejected array argument. Syntax covers extraction or parse errors. Non-return/cap covers remaining failures to complete. Other consists entirely of normal reach-only null results. The VM records both explicit null and undefined fall-through as null.

| Model | Owner right | Owner wrong | Array | Syntax | Non-return/cap | Other | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| K1 | 0 | 0 | 0 | 2 | 0 | 38 | 40 |
| K2 | 0 | 0 | 38 | 2 | 0 | 0 | 40 |
| K3 | 4 | 2 | 34 | 0 | 0 | 0 | 40 |
| K4 | 11 | 3 | 25 | 1 | 0 | 0 | 40 |
| Tail | 0 | 0 | 12 | 0 | 0 | 28 | 40 |
| Qwen | 34 | 6 | 0 | 0 | 0 | 0 | 40 |

K4’s 26 non-returns comprise 25 rejected arrays and one parse error. Its 14 normal returns all called the root owner rule, with 11 right answers, two wrong letters and one null. Tail had 12 rejected arrays and 28 normal returns, all 28 from reach alone and all null. No program in this audit hit the cap.

<details><summary>Complete classification by depth, ten worlds per row in each order</summary>

| Model | Hops | Owner right | Owner wrong | Array | Syntax | Non-return/cap | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| K1 | 3 | 0 | 0 | 0 | 1 | 0 | 9 |
| K1 | 4 | 0 | 0 | 0 | 0 | 0 | 10 |
| K1 | 5 | 0 | 0 | 0 | 0 | 0 | 10 |
| K1 | 6 | 0 | 0 | 0 | 1 | 0 | 9 |
| K2 | 3 | 0 | 0 | 9 | 1 | 0 | 0 |
| K2 | 4 | 0 | 0 | 10 | 0 | 0 | 0 |
| K2 | 5 | 0 | 0 | 10 | 0 | 0 | 0 |
| K2 | 6 | 0 | 0 | 9 | 1 | 0 | 0 |
| K3 | 3 | 0 | 1 | 9 | 0 | 0 | 0 |
| K3 | 4 | 0 | 0 | 10 | 0 | 0 | 0 |
| K3 | 5 | 2 | 1 | 7 | 0 | 0 | 0 |
| K3 | 6 | 2 | 0 | 8 | 0 | 0 | 0 |
| K4 | 3 | 2 | 1 | 6 | 1 | 0 | 0 |
| K4 | 4 | 1 | 2 | 7 | 0 | 0 | 0 |
| K4 | 5 | 3 | 0 | 7 | 0 | 0 | 0 |
| K4 | 6 | 5 | 0 | 5 | 0 | 0 | 0 |
| Tail | 3 | 0 | 0 | 3 | 0 | 0 | 7 |
| Tail | 4 | 0 | 0 | 4 | 0 | 0 | 6 |
| Tail | 5 | 0 | 0 | 3 | 0 | 0 | 7 |
| Tail | 6 | 0 | 0 | 2 | 0 | 0 | 8 |
| Qwen | 3 | 10 | 0 | 0 | 0 | 0 | 0 |
| Qwen | 4 | 8 | 2 | 0 | 0 | 0 | 0 |
| Qwen | 5 | 8 | 2 | 0 | 0 | 0 | 0 |
| Qwen | 6 | 8 | 2 | 0 | 0 | 0 | 0 |

</details>

### Which K4 gains were already correct in K2 writing?

On the 11 K4 program gains over K2, **K2 writing was correct on exactly 10/11**. Separately, K2 passed the full reachability array as `start` on 10/11. These overlap on **9/11**. K2’s one parse error coincided with a correct written answer. Its one written miss coincided with an array failure.

The event check required equality with the actual preceding reach result, including its order and every element, followed by a host rejection. The remaining script failed parsing before any call. Each K4 replacement first queried reachability at the root and then successfully called the owner rule at that same string root in both orders. K4 writing was correct on all 11.

| Depth | K4 gains | K2 arrays | K2 parse | K2 writing right | Array and writing right |
|---|---:|---:|---:|---:|---:|
| 3 | 2 | 2 | 0 | 2 | 2 |
| 4 | 1 | 1 | 0 | 1 | 1 |
| 5 | 3 | 3 | 0 | 2 | 2 |
| 6 | 5 | 4 | 1 | 5 | 4 |
| All | 11 | 10 | 1 | 10 | 9 |

Across 40 joins, K4 vs K2 was 11/0, 0.0009765625 by world and 4/0, 0.125 by depth (W/L, two-sided exact p). The four depth groups limit resolution.

### Qwen reachability with unsupported fields ignored

CPU replay reproduced the archived failures before relaxing the schema. Only the observed extra fields on the original `query_reach` request were accepted and then discarded. Start, code, graph, grader, seed and result-order tests stayed fixed. Replayed successes still require both orders. None of the extra fields acquired traversal semantics.

| Hops | Rejected fields | Scripts | Correct after relaxation |
|---|---:|---:|---:|
| 3 | `depth` | 1 | 1 |
| 4 | `depth` | 1 | 1 |
| 5 | `depth` | 4 | 4 |
| 5 | `depth`, `relation` | 1 | 1 |
| 5 | `limit` | 2 | 2 |

All seven five-hop misses became successes, taking that stratum from 3 to 10 of 10. The primary sensitivity changes only those seven. The last row separately applies the same rule to one three-hop miss and one four-hop miss. All 80 written answers remain unchanged. Wins favor writing. The family and family × depth columns sign each group’s net difference and omit ties.

| Schema | Reach /40 | Joins /40 | Programs /80 | Written /80 | Items W/L, p | Families W/L, p | Family × depth W/L, p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 31 | 34 | 65 | 77 | 14/2, 0.00418090820312 | 2/0, 0.5 | 5/0, 0.0625 |
| Five-hop only | 38 | 34 | 72 | 77 | 7/2, 0.1796875 | 2/0, 0.5 | 4/0, 0.125 |
| All nine | 40 | 34 | 74 | 77 | 5/2, 0.453125 | 1/0, 1 | 2/0, 0.5 |

The five-hop correction alone changes the item-level result from p = 0.00418 to p = 0.17969. The contrast is sensitive to schema enforcement. This post-hoc alternative leaves the original benchmark scores intact.

### Reproducible local evidence

Run `python -B -m looplab.ptc.aim_audit` with the archived journal in the sibling checkout and the locked Psychoscript runtime installed. The following deterministic local exports under ignored `runs/aim1-audit/audit/` contain 240 paired join classifications, the 11 exact K2/K4 gain traces and nine schema replays respectively.

| Local evidence | SHA-256 |
|---|---:|
| `joins.jsonl` | `9b307c7718e54ca21eda846147b1eeca790f7f5d946096721ffa2648e665b07d` |
| `gains.jsonl` | `762ed74844ad592adac50125148b243b6830d0e63f3640bbb1627159799ea0f2` |
| `extras.jsonl` | `77e9ae6739d7e0faa6168540e775330ba440b88cc6a25c744b920c28e1ab2a1e` |

## Intervention text and scoring conventions

We crossed the clarification, the owner demonstration and the option of one retry. Including the example alone and retries in both example conditions completes the 2 × 2 × 2 design. All first attempts keep the original reachability example. The clarification adds exactly this line in the system message before the examples.

```text
For logic.run_rules, start is a single root package name (a string). The tool traverses dependencies internally.
```

The worked example appends the following to the system message. It demonstrates both the owner request and unordered set matching. A change after this example cannot separate those two skills.

```text
Example: Willow→Marsh→Dune. Marsh belongs to Blue and Dune belongs to Red. Starting at Willow, which set owns all reached packages? A. {Blue, Green}  B. {Red, Blue}
Response:
const owners = await logic.run_rules({start:"Willow",relation:"owner"});
for (const key of Object.keys(choices)) {
  const option = choices[key];
  if (option.length === owners.length && option.every(t => owners.includes(t))) return key;
}
```

On an eligible failure the full first answer remains in the assistant turn. The next user message uses this template. The placeholder stands for the unedited VM error message, including line positions. The second assistant opening is again `<think></think>`. Each attempt has its own 1,024-token cap.

```text
The program failed with the following error:
{exact message}
Return one corrected executable program only.
```

The host intentionally hides argument details. Its generic error for the array rejection is shown below. It does not name the expected argument type.

```text
Error: Invalid tool request
    at <program>:4:22
```

## Join interventions

Each row has 40 joins. The same first attempt supports the no-retry and one-retry policies. We retry only a runtime or tool exception with an actual message in the normal execution. No feedback follows a wrong letter, null return, generation cap, syntax error, timeout or worker failure. The corrected script runs in two new worlds. When there is no retry, the first response stands. Feedback contains no label or correctness bit.

The first two tables change the displayed fact order. **Original** keeps the Sprint 07 presentation and **flipped** reverses each displayed edge table, leaving choices and the execution fixture unchanged. Every program must pass with ordinary and reversed tool result arrays. **Both** requires success on the same graph under both presentations, for four successful executions. It remains a 40-graph analysis. The extra archive rows start from the actual batch-ten Sprint 07 generation. The other rows use fresh batches of up to five.

Owner counts require a successful owner call at the specified root in both executions. Array counts a rejected array argument in either execution. Flip counts pass-status disagreements between tool result orders. In the both-presentation panel, retry, array, flip and cap count a graph affected under either presentation. The remaining counts refer to the final answer under the named policy.

### Original presentation

| Visits | Prompt | Retry used | Owner | Array | Flip | Cap | Original grade | Strict | Strict vs original W/L, p | By depth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K2 | Original | 0 | 1 | 37 | 0 | 0 | 0 | 0 | 0/0, 1 | 0/0, 1 |
| K2 | Original + retry | 37 | 1 | 37 | 0 | 0 | 0 | 0 | 0/0, 1 | 0/0, 1 |
| K2 | Doc | 0 | 28 | 0 | 2 | 0 | 3 | 3 | 0/0, 1 | 0/0, 1 |
| K2 | Doc + retry | 0 | 28 | 0 | 2 | 0 | 3 | 3 | 0/0, 1 | 0/0, 1 |
| K2 | Example | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K2 | Example + retry | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K2 | Doc + example | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K2 | Doc + example + retry | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K2 | Archive | 0 | 0 | 38 | 0 | 0 | 0 | 0 | 0/0, 1 | 0/0, 1 |
| K2 | Archive + retry | 38 | 0 | 38 | 0 | 0 | 0 | 0 | 0/0, 1 | 0/0, 1 |
| K4 | Original | 0 | 16 | 23 | 0 | 0 | 9 | 9 | 0/0, 1 | 0/0, 1 |
| K4 | Original + retry | 23 | 16 | 23 | 0 | 0 | 9 | 9 | 0/0, 1 | 0/0, 1 |
| K4 | Doc | 0 | 38 | 0 | 2 | 0 | 14 | 14 | 0/0, 1 | 0/0, 1 |
| K4 | Doc + retry | 2 | 38 | 0 | 2 | 0 | 14 | 14 | 0/0, 1 | 0/0, 1 |
| K4 | Example | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K4 | Example + retry | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K4 | Doc + example | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K4 | Doc + example + retry | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K4 | Archive | 0 | 14 | 25 | 0 | 0 | 11 | 11 | 0/0, 1 | 0/0, 1 |
| K4 | Archive + retry | 25 | 14 | 25 | 0 | 0 | 11 | 11 | 0/0, 1 | 0/0, 1 |

### Flipped presentation

| Visits | Prompt | Retry used | Owner | Array | Flip | Cap | Original grade | Strict | Strict vs original W/L, p | By depth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K2 | Original | 0 | 1 | 37 | 0 | 0 | 1 | 1 | 0/0, 1 | 0/0, 1 |
| K2 | Original + retry | 37 | 1 | 37 | 0 | 0 | 1 | 1 | 0/0, 1 | 0/0, 1 |
| K2 | Doc | 0 | 34 | 0 | 2 | 0 | 4 | 4 | 0/0, 1 | 0/0, 1 |
| K2 | Doc + retry | 0 | 34 | 0 | 2 | 0 | 4 | 4 | 0/0, 1 | 0/0, 1 |
| K2 | Example | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K2 | Example + retry | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K2 | Doc + example | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K2 | Doc + example + retry | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K4 | Original | 0 | 12 | 26 | 0 | 0 | 11 | 11 | 0/0, 1 | 0/0, 1 |
| K4 | Original + retry | 26 | 12 | 26 | 0 | 0 | 11 | 11 | 0/0, 1 | 0/0, 1 |
| K4 | Doc | 0 | 39 | 0 | 1 | 0 | 16 | 16 | 0/0, 1 | 0/0, 1 |
| K4 | Doc + retry | 2 | 39 | 0 | 1 | 0 | 16 | 16 | 0/0, 1 | 0/0, 1 |
| K4 | Example | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K4 | Example + retry | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K4 | Doc + example | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K4 | Doc + example + retry | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |

### Both presentations

| Visits | Prompt | Retry used | Owner | Array | Flip | Cap | Original grade | Strict | Strict vs original W/L, p | By depth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K2 | Original | 0 | 0 | 39 | 0 | 0 | 0 | 0 | 0/0, 1 | 0/0, 1 |
| K2 | Original + retry | 39 | 0 | 39 | 0 | 0 | 0 | 0 | 0/0, 1 | 0/0, 1 |
| K2 | Doc | 0 | 27 | 0 | 2 | 0 | 1 | 1 | 0/0, 1 | 0/0, 1 |
| K2 | Doc + retry | 0 | 27 | 0 | 2 | 0 | 1 | 1 | 0/0, 1 | 0/0, 1 |
| K2 | Example | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K2 | Example + retry | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K2 | Doc + example | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K2 | Doc + example + retry | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K4 | Original | 0 | 7 | 31 | 0 | 0 | 6 | 6 | 0/0, 1 | 0/0, 1 |
| K4 | Original + retry | 31 | 7 | 31 | 0 | 0 | 6 | 6 | 0/0, 1 | 0/0, 1 |
| K4 | Doc | 0 | 37 | 0 | 2 | 0 | 9 | 9 | 0/0, 1 | 0/0, 1 |
| K4 | Doc + retry | 4 | 37 | 0 | 2 | 0 | 9 | 9 | 0/0, 1 | 0/0, 1 |
| K4 | Example | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K4 | Example + retry | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K4 | Doc + example | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |
| K4 | Doc + example + retry | 0 | 40 | 0 | 0 | 0 | 40 | 40 | 0/0, 1 | 0/0, 1 |

### K4 relative to K2 on the same questions

| Presentation | Policy | Original K2→K4 | Item W/L, p | By depth | Strict K2→K4 | Item W/L, p | By depth |
|---|---:|---:|---:|---:|---:|---:|---:|
| original | Original | 0 → 9 | 9/0, 0.00390625 | 4/0, 0.125 | 0 → 9 | 9/0, 0.00390625 | 4/0, 0.125 |
| original | Original + retry | 0 → 9 | 9/0, 0.00390625 | 4/0, 0.125 | 0 → 9 | 9/0, 0.00390625 | 4/0, 0.125 |
| original | Doc | 3 → 14 | 12/1, 0.00341796875 | 4/0, 0.125 | 3 → 14 | 12/1, 0.00341796875 | 4/0, 0.125 |
| original | Doc + retry | 3 → 14 | 12/1, 0.00341796875 | 4/0, 0.125 | 3 → 14 | 12/1, 0.00341796875 | 4/0, 0.125 |
| original | Example | 40 → 40 | 0/0, 1 | 0/0, 1 | 40 → 40 | 0/0, 1 | 0/0, 1 |
| original | Example + retry | 40 → 40 | 0/0, 1 | 0/0, 1 | 40 → 40 | 0/0, 1 | 0/0, 1 |
| original | Doc + example | 40 → 40 | 0/0, 1 | 0/0, 1 | 40 → 40 | 0/0, 1 | 0/0, 1 |
| original | Doc + example + retry | 40 → 40 | 0/0, 1 | 0/0, 1 | 40 → 40 | 0/0, 1 | 0/0, 1 |
| original | Archive | 0 → 11 | 11/0, 0.0009765625 | 4/0, 0.125 | 0 → 11 | 11/0, 0.0009765625 | 4/0, 0.125 |
| original | Archive + retry | 0 → 11 | 11/0, 0.0009765625 | 4/0, 0.125 | 0 → 11 | 11/0, 0.0009765625 | 4/0, 0.125 |
| flipped | Original | 1 → 11 | 10/0, 0.001953125 | 3/0, 0.25 | 1 → 11 | 10/0, 0.001953125 | 3/0, 0.25 |
| flipped | Original + retry | 1 → 11 | 10/0, 0.001953125 | 3/0, 0.25 | 1 → 11 | 10/0, 0.001953125 | 3/0, 0.25 |
| flipped | Doc | 4 → 16 | 13/1, 0.00183105469 | 4/0, 0.125 | 4 → 16 | 13/1, 0.00183105469 | 4/0, 0.125 |
| flipped | Doc + retry | 4 → 16 | 13/1, 0.00183105469 | 4/0, 0.125 | 4 → 16 | 13/1, 0.00183105469 | 4/0, 0.125 |
| flipped | Example | 40 → 40 | 0/0, 1 | 0/0, 1 | 40 → 40 | 0/0, 1 | 0/0, 1 |
| flipped | Example + retry | 40 → 40 | 0/0, 1 | 0/0, 1 | 40 → 40 | 0/0, 1 | 0/0, 1 |
| flipped | Doc + example | 40 → 40 | 0/0, 1 | 0/0, 1 | 40 → 40 | 0/0, 1 | 0/0, 1 |
| flipped | Doc + example + retry | 40 → 40 | 0/0, 1 | 0/0, 1 | 40 → 40 | 0/0, 1 | 0/0, 1 |
| both | Original | 0 → 6 | 6/0, 0.03125 | 3/0, 0.25 | 0 → 6 | 6/0, 0.03125 | 3/0, 0.25 |
| both | Original + retry | 0 → 6 | 6/0, 0.03125 | 3/0, 0.25 | 0 → 6 | 6/0, 0.03125 | 3/0, 0.25 |
| both | Doc | 1 → 9 | 8/0, 0.0078125 | 4/0, 0.125 | 1 → 9 | 8/0, 0.0078125 | 4/0, 0.125 |
| both | Doc + retry | 1 → 9 | 8/0, 0.0078125 | 4/0, 0.125 | 1 → 9 | 8/0, 0.0078125 | 4/0, 0.125 |
| both | Example | 40 → 40 | 0/0, 1 | 0/0, 1 | 40 → 40 | 0/0, 1 | 0/0, 1 |
| both | Example + retry | 40 → 40 | 0/0, 1 | 0/0, 1 | 40 → 40 | 0/0, 1 | 0/0, 1 |
| both | Doc + example | 40 → 40 | 0/0, 1 | 0/0, 1 | 40 → 40 | 0/0, 1 | 0/0, 1 |
| both | Doc + example + retry | 40 → 40 | 0/0, 1 | 0/0, 1 | 40 → 40 | 0/0, 1 | 0/0, 1 |

<details><summary>Factor-by-factor paired comparisons at fixed depth</summary>

Each pair changes one switch. Wins favor the second setting in both item and depth tests. These exploratory contrasts share items and are unadjusted.

| Presentation | K | Switch | Original W/L, p | By depth | Strict W/L, p | By depth |
|---|---:|---:|---:|---:|---:|---:|
| original | K2 | Original → Doc | 3/0, 0.25 | 2/0, 0.5 | 3/0, 0.25 | 2/0, 0.5 |
| original | K2 | Original + retry → Doc + retry | 3/0, 0.25 | 2/0, 0.5 | 3/0, 0.25 | 2/0, 0.5 |
| original | K2 | Original → Example | 40/0, 1.8189894e-12 | 4/0, 0.125 | 40/0, 1.8189894e-12 | 4/0, 0.125 |
| original | K2 | Original + retry → Example + retry | 40/0, 1.8189894e-12 | 4/0, 0.125 | 40/0, 1.8189894e-12 | 4/0, 0.125 |
| original | K2 | Doc → Doc + example | 37/0, 1.45519152e-11 | 4/0, 0.125 | 37/0, 1.45519152e-11 | 4/0, 0.125 |
| original | K2 | Doc + retry → Doc + example + retry | 37/0, 1.45519152e-11 | 4/0, 0.125 | 37/0, 1.45519152e-11 | 4/0, 0.125 |
| original | K2 | Example → Doc + example | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| original | K2 | Example + retry → Doc + example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| original | K2 | Original → Original + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| original | K2 | Doc → Doc + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| original | K2 | Example → Example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| original | K2 | Doc + example → Doc + example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| original | K2 | Archive → Archive + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| original | K4 | Original → Doc | 10/5, 0.301757812 | 3/0, 0.25 | 10/5, 0.301757812 | 3/0, 0.25 |
| original | K4 | Original + retry → Doc + retry | 10/5, 0.301757812 | 3/0, 0.25 | 10/5, 0.301757812 | 3/0, 0.25 |
| original | K4 | Original → Example | 31/0, 9.31322575e-10 | 4/0, 0.125 | 31/0, 9.31322575e-10 | 4/0, 0.125 |
| original | K4 | Original + retry → Example + retry | 31/0, 9.31322575e-10 | 4/0, 0.125 | 31/0, 9.31322575e-10 | 4/0, 0.125 |
| original | K4 | Doc → Doc + example | 26/0, 2.98023224e-08 | 4/0, 0.125 | 26/0, 2.98023224e-08 | 4/0, 0.125 |
| original | K4 | Doc + retry → Doc + example + retry | 26/0, 2.98023224e-08 | 4/0, 0.125 | 26/0, 2.98023224e-08 | 4/0, 0.125 |
| original | K4 | Example → Doc + example | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| original | K4 | Example + retry → Doc + example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| original | K4 | Original → Original + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| original | K4 | Doc → Doc + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| original | K4 | Example → Example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| original | K4 | Doc + example → Doc + example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| original | K4 | Archive → Archive + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| flipped | K2 | Original → Doc | 4/1, 0.375 | 3/0, 0.25 | 4/1, 0.375 | 3/0, 0.25 |
| flipped | K2 | Original + retry → Doc + retry | 4/1, 0.375 | 3/0, 0.25 | 4/1, 0.375 | 3/0, 0.25 |
| flipped | K2 | Original → Example | 39/0, 3.63797881e-12 | 4/0, 0.125 | 39/0, 3.63797881e-12 | 4/0, 0.125 |
| flipped | K2 | Original + retry → Example + retry | 39/0, 3.63797881e-12 | 4/0, 0.125 | 39/0, 3.63797881e-12 | 4/0, 0.125 |
| flipped | K2 | Doc → Doc + example | 36/0, 2.91038305e-11 | 4/0, 0.125 | 36/0, 2.91038305e-11 | 4/0, 0.125 |
| flipped | K2 | Doc + retry → Doc + example + retry | 36/0, 2.91038305e-11 | 4/0, 0.125 | 36/0, 2.91038305e-11 | 4/0, 0.125 |
| flipped | K2 | Example → Doc + example | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| flipped | K2 | Example + retry → Doc + example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| flipped | K2 | Original → Original + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| flipped | K2 | Doc → Doc + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| flipped | K2 | Example → Example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| flipped | K2 | Doc + example → Doc + example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| flipped | K4 | Original → Doc | 11/6, 0.332305908 | 2/1, 1 | 11/6, 0.332305908 | 2/1, 1 |
| flipped | K4 | Original + retry → Doc + retry | 11/6, 0.332305908 | 2/1, 1 | 11/6, 0.332305908 | 2/1, 1 |
| flipped | K4 | Original → Example | 29/0, 3.7252903e-09 | 4/0, 0.125 | 29/0, 3.7252903e-09 | 4/0, 0.125 |
| flipped | K4 | Original + retry → Example + retry | 29/0, 3.7252903e-09 | 4/0, 0.125 | 29/0, 3.7252903e-09 | 4/0, 0.125 |
| flipped | K4 | Doc → Doc + example | 24/0, 1.1920929e-07 | 4/0, 0.125 | 24/0, 1.1920929e-07 | 4/0, 0.125 |
| flipped | K4 | Doc + retry → Doc + example + retry | 24/0, 1.1920929e-07 | 4/0, 0.125 | 24/0, 1.1920929e-07 | 4/0, 0.125 |
| flipped | K4 | Example → Doc + example | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| flipped | K4 | Example + retry → Doc + example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| flipped | K4 | Original → Original + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| flipped | K4 | Doc → Doc + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| flipped | K4 | Example → Example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| flipped | K4 | Doc + example → Doc + example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| both | K2 | Original → Doc | 1/0, 1 | 1/0, 1 | 1/0, 1 | 1/0, 1 |
| both | K2 | Original + retry → Doc + retry | 1/0, 1 | 1/0, 1 | 1/0, 1 | 1/0, 1 |
| both | K2 | Original → Example | 40/0, 1.8189894e-12 | 4/0, 0.125 | 40/0, 1.8189894e-12 | 4/0, 0.125 |
| both | K2 | Original + retry → Example + retry | 40/0, 1.8189894e-12 | 4/0, 0.125 | 40/0, 1.8189894e-12 | 4/0, 0.125 |
| both | K2 | Doc → Doc + example | 39/0, 3.63797881e-12 | 4/0, 0.125 | 39/0, 3.63797881e-12 | 4/0, 0.125 |
| both | K2 | Doc + retry → Doc + example + retry | 39/0, 3.63797881e-12 | 4/0, 0.125 | 39/0, 3.63797881e-12 | 4/0, 0.125 |
| both | K2 | Example → Doc + example | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| both | K2 | Example + retry → Doc + example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| both | K2 | Original → Original + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| both | K2 | Doc → Doc + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| both | K2 | Example → Example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| both | K2 | Doc + example → Doc + example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| both | K4 | Original → Doc | 8/5, 0.581054688 | 3/1, 0.625 | 8/5, 0.581054688 | 3/1, 0.625 |
| both | K4 | Original + retry → Doc + retry | 8/5, 0.581054688 | 3/1, 0.625 | 8/5, 0.581054688 | 3/1, 0.625 |
| both | K4 | Original → Example | 34/0, 1.16415322e-10 | 4/0, 0.125 | 34/0, 1.16415322e-10 | 4/0, 0.125 |
| both | K4 | Original + retry → Example + retry | 34/0, 1.16415322e-10 | 4/0, 0.125 | 34/0, 1.16415322e-10 | 4/0, 0.125 |
| both | K4 | Doc → Doc + example | 31/0, 9.31322575e-10 | 4/0, 0.125 | 31/0, 9.31322575e-10 | 4/0, 0.125 |
| both | K4 | Doc + retry → Doc + example + retry | 31/0, 9.31322575e-10 | 4/0, 0.125 | 31/0, 9.31322575e-10 | 4/0, 0.125 |
| both | K4 | Example → Doc + example | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| both | K4 | Example + retry → Doc + example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| both | K4 | Original → Original + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| both | K4 | Doc → Doc + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| both | K4 | Example → Example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| both | K4 | Doc + example → Doc + example + retry | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |

</details>

<details><summary>Strict joins by hop count and sensitivity to displayed order</summary>

| K | Policy | Original 3/4/5/6 | Flipped 3/4/5/6 | Flipped vs original W/L, p | By depth | Both 3/4/5/6 |
|---|---:|---:|---:|---:|---:|---:|
| K2 | Original | 0 / 0 / 0 / 0 | 0 / 0 / 1 / 0 | 1/0, 1 | 1/0, 1 | 0 / 0 / 0 / 0 |
| K2 | Original + retry | 0 / 0 / 0 / 0 | 0 / 0 / 1 / 0 | 1/0, 1 | 1/0, 1 | 0 / 0 / 0 / 0 |
| K2 | Doc | 0 / 2 / 0 / 1 | 1 / 1 / 1 / 1 | 3/2, 1 | 2/1, 1 | 0 / 0 / 0 / 1 |
| K2 | Doc + retry | 0 / 2 / 0 / 1 | 1 / 1 / 1 / 1 | 3/2, 1 | 2/1, 1 | 0 / 0 / 0 / 1 |
| K2 | Example | 10 / 10 / 10 / 10 | 10 / 10 / 10 / 10 | 0/0, 1 | 0/0, 1 | 10 / 10 / 10 / 10 |
| K2 | Example + retry | 10 / 10 / 10 / 10 | 10 / 10 / 10 / 10 | 0/0, 1 | 0/0, 1 | 10 / 10 / 10 / 10 |
| K2 | Doc + example | 10 / 10 / 10 / 10 | 10 / 10 / 10 / 10 | 0/0, 1 | 0/0, 1 | 10 / 10 / 10 / 10 |
| K2 | Doc + example + retry | 10 / 10 / 10 / 10 | 10 / 10 / 10 / 10 | 0/0, 1 | 0/0, 1 | 10 / 10 / 10 / 10 |
| K4 | Original | 1 / 2 / 2 / 4 | 0 / 2 / 3 / 6 | 5/3, 0.7265625 | 2/1, 1 | 0 / 1 / 1 / 4 |
| K4 | Original + retry | 1 / 2 / 2 / 4 | 0 / 2 / 3 / 6 | 5/3, 0.7265625 | 2/1, 1 | 0 / 1 / 1 / 4 |
| K4 | Doc | 2 / 5 / 3 / 4 | 4 / 5 / 3 / 4 | 7/5, 0.774414062 | 1/0, 1 | 1 / 3 / 2 / 3 |
| K4 | Doc + retry | 2 / 5 / 3 / 4 | 4 / 5 / 3 / 4 | 7/5, 0.774414062 | 1/0, 1 | 1 / 3 / 2 / 3 |
| K4 | Example | 10 / 10 / 10 / 10 | 10 / 10 / 10 / 10 | 0/0, 1 | 0/0, 1 | 10 / 10 / 10 / 10 |
| K4 | Example + retry | 10 / 10 / 10 / 10 | 10 / 10 / 10 / 10 | 0/0, 1 | 0/0, 1 | 10 / 10 / 10 / 10 |
| K4 | Doc + example | 10 / 10 / 10 / 10 | 10 / 10 / 10 / 10 | 0/0, 1 | 0/0, 1 | 10 / 10 / 10 / 10 |
| K4 | Doc + example + retry | 10 / 10 / 10 / 10 | 10 / 10 / 10 / 10 | 0/0, 1 | 0/0, 1 | 10 / 10 / 10 / 10 |

</details>

### What did the one-line clarification change?

Paired first attempts isolate the clarification with the reach example held fixed. A root owner call can succeed even when the script later fails. A strict pass also requires the correct answer. The clarification eliminates the array error on this panel, but many scripts still fail after calling the owner tool.

| Presentation | K | Root calls before → after | Item W/L, p | By depth | Strict before → after | Item W/L, p | By depth |
|---|---:|---:|---:|---:|---:|---:|---:|
| original | K2 | 1 → 28 | 28/1, 1.11758709e-07 | 4/0, 0.125 | 0 → 3 | 3/0, 0.25 | 2/0, 0.5 |
| original | K4 | 16 → 38 | 23/1, 2.98023224e-06 | 4/0, 0.125 | 9 → 14 | 10/5, 0.301757812 | 3/0, 0.25 |
| flipped | K2 | 1 → 34 | 33/0, 2.32830644e-10 | 4/0, 0.125 | 1 → 4 | 4/1, 0.375 | 3/0, 0.25 |
| flipped | K4 | 12 → 39 | 28/1, 1.11758709e-07 | 4/0, 0.125 | 11 → 16 | 11/6, 0.332305908 | 2/1, 1 |
| both | K2 | 0 → 27 | 27/0, 1.49011612e-08 | 4/0, 0.125 | 0 → 1 | 1/0, 1 | 1/0, 1 |
| both | K4 | 7 → 37 | 32/2, 6.93835318e-08 | 4/0, 0.125 | 6 → 9 | 8/5, 0.581054688 | 3/1, 0.625 |

## Four visits with the K2 budget signal

B2 runs four physical visits. Progress stays at ¼, ½, ¾ and 1. Only the budget coordinate changes from 1 to ½ for every recurrent and seam vector and the conditioned output layers. Native K2 has two visits at progress ½ and 1 with the same ½ budget. Thus B2 vs K4 isolates budget within the four-visit schedule. B2 vs K2 changes the number and spacing of visits. Both start from new independent caches.

Each family has 40 graphs. All totals use 80 graphs. Strict applies the owner requirement to joins only. Written scoring uses the last line of one response per presentation. Cap counts on the joint panel denote at least one cap. No capped answer receives credit.

| Presentation | Schedule | Written reach | Written joins | Written /80 | Caps | Program reach | Program joins | Strict joins | Program /80 | Strict /80 | Caps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| archive | K2 | 38 | 36 | 74 | 0 | 40 | 0 | 0 | 40 | 40 | 0 |
| archive | K4 | 38 | 37 | 75 | 2 | 40 | 11 | 11 | 51 | 51 | 0 |
| original | K2 | 38 | 35 | 73 | 2 | 40 | 0 | 0 | 40 | 40 | 0 |
| original | K4 | 38 | 37 | 75 | 1 | 40 | 9 | 9 | 49 | 49 | 0 |
| original | B2 | 0 | 0 | 0 | 80 | 0 | 0 | 0 | 0 | 0 | 80 |
| flipped | K2 | 38 | 34 | 72 | 3 | 40 | 1 | 1 | 41 | 41 | 0 |
| flipped | K4 | 39 | 37 | 76 | 0 | 40 | 11 | 11 | 51 | 51 | 0 |
| flipped | B2 | 0 | 0 | 0 | 80 | 0 | 0 | 0 | 0 | 0 | 80 |
| both | K2 | 36 | 31 | 67 | 5 | 40 | 0 | 0 | 40 | 40 | 0 |
| both | K4 | 37 | 35 | 72 | 1 | 40 | 6 | 6 | 46 | 46 | 0 |
| both | B2 | 0 | 0 | 0 | 80 | 0 | 0 | 0 | 0 | 0 | 80 |

### Why the budget comparison cannot measure useful reasoning depth

The four-visit half-budget condition (B2) scored zero in both formats. Every one of its 320 responses emitted ID `38061` from the very first token through token 1,024. That accounts for all 327,680 emitted tokens. These are four responses per graph across formats and presentations. The 80 graphs remain the units of analysis. The paired losses measure a failure of generation. They cannot establish a four-visit reasoning penalty, or tell us what fraction of the native K2–K4 difference comes from depth.

We checked the intervention at three levels.

1. On a synthetic Dory fixture, a PyTorch implementation changed the conditioner input independently of the MLX vector-table replacement. Maximum absolute logit errors for the intervention were 8.91 × 10⁻⁷ at prefill and 7.75 × 10⁻⁷ at the cached step. The tests also check which layers receive which coordinates.
2. In a post-hoc check on the BF16 checkpoint, we took the first graph in each family × depth cell in both formats, with the original presentation, for 16 singletons. We disabled prefix sharing and created a fresh cache per prefill. The intervention’s exit vectors equaled the native K2 exit vectors exactly. Logits were finite and all 16 runs repeated ID `38061` for the first four greedy choices. The first token’s probability was only **0.190%–0.260%**. A fixed argmax can coexist with diffuse probabilities.
3. On each singleton, restoring native K4 reproduced the two pre-intervention native logit vectors bit for bit. Native K4 gave five distinct two-token prefixes across the 16 prompts. These checks reduce concern about batch padding, shared prefixes, a stale cache or a lingering override. They leave the internal cause of the collapse open.

The singleton check used 147.06 s and peaked at 9.208 GiB. Its ignored receipt has SHA-256 `233ed4ea0ba16f1132e652a151e726ccae0c37512f330e17bb34781ee7aeb9ed`.

### Paired schedule contrasts

The archive rows compare B2 on the original presentation directly to the archived native scores. Use the fresh rows to compare under common batch shapes. Each W/L pair favors B2. Family signs are shown only for the pooled 80 graphs. Depth groups on pooled rows are family × hop.

| Reference | K | Task | Subset | Reference → B2 | Item W/L, p | By depth | By family |
|---|---:|---:|---:|---:|---:|---:|---:|
| archive | K2 | Written | all | 74 → 0 | 0/74, 1.05879118e-22 | 0/8, 0.0078125 | 0/2, 0.5 |
| archive | K2 | Written | reach | 38 → 0 | 0/38, 7.27595761e-12 | 0/4, 0.125 | — |
| archive | K2 | Written | join | 36 → 0 | 0/36, 2.91038305e-11 | 0/4, 0.125 | — |
| archive | K2 | Program | all | 40 → 0 | 0/40, 1.8189894e-12 | 0/4, 0.125 | 0/1, 1 |
| archive | K2 | Program | reach | 40 → 0 | 0/40, 1.8189894e-12 | 0/4, 0.125 | — |
| archive | K2 | Program | join | 0 → 0 | 0/0, 1 | 0/0, 1 | — |
| archive | K2 | Strict | all | 40 → 0 | 0/40, 1.8189894e-12 | 0/4, 0.125 | 0/1, 1 |
| archive | K2 | Strict | join | 0 → 0 | 0/0, 1 | 0/0, 1 | — |
| archive | K4 | Written | all | 75 → 0 | 0/75, 5.29395592e-23 | 0/8, 0.0078125 | 0/2, 0.5 |
| archive | K4 | Written | reach | 38 → 0 | 0/38, 7.27595761e-12 | 0/4, 0.125 | — |
| archive | K4 | Written | join | 37 → 0 | 0/37, 1.45519152e-11 | 0/4, 0.125 | — |
| archive | K4 | Program | all | 51 → 0 | 0/51, 8.8817842e-16 | 0/8, 0.0078125 | 0/2, 0.5 |
| archive | K4 | Program | reach | 40 → 0 | 0/40, 1.8189894e-12 | 0/4, 0.125 | — |
| archive | K4 | Program | join | 11 → 0 | 0/11, 0.0009765625 | 0/4, 0.125 | — |
| archive | K4 | Strict | all | 51 → 0 | 0/51, 8.8817842e-16 | 0/8, 0.0078125 | 0/2, 0.5 |
| archive | K4 | Strict | join | 11 → 0 | 0/11, 0.0009765625 | 0/4, 0.125 | — |
| original | K2 | Written | all | 73 → 0 | 0/73, 2.11758237e-22 | 0/8, 0.0078125 | 0/2, 0.5 |
| original | K2 | Written | reach | 38 → 0 | 0/38, 7.27595761e-12 | 0/4, 0.125 | — |
| original | K2 | Written | join | 35 → 0 | 0/35, 5.82076609e-11 | 0/4, 0.125 | — |
| original | K2 | Program | all | 40 → 0 | 0/40, 1.8189894e-12 | 0/4, 0.125 | 0/1, 1 |
| original | K2 | Program | reach | 40 → 0 | 0/40, 1.8189894e-12 | 0/4, 0.125 | — |
| original | K2 | Program | join | 0 → 0 | 0/0, 1 | 0/0, 1 | — |
| original | K2 | Strict | all | 40 → 0 | 0/40, 1.8189894e-12 | 0/4, 0.125 | 0/1, 1 |
| original | K2 | Strict | join | 0 → 0 | 0/0, 1 | 0/0, 1 | — |
| original | K4 | Written | all | 75 → 0 | 0/75, 5.29395592e-23 | 0/8, 0.0078125 | 0/2, 0.5 |
| original | K4 | Written | reach | 38 → 0 | 0/38, 7.27595761e-12 | 0/4, 0.125 | — |
| original | K4 | Written | join | 37 → 0 | 0/37, 1.45519152e-11 | 0/4, 0.125 | — |
| original | K4 | Program | all | 49 → 0 | 0/49, 3.55271368e-15 | 0/8, 0.0078125 | 0/2, 0.5 |
| original | K4 | Program | reach | 40 → 0 | 0/40, 1.8189894e-12 | 0/4, 0.125 | — |
| original | K4 | Program | join | 9 → 0 | 0/9, 0.00390625 | 0/4, 0.125 | — |
| original | K4 | Strict | all | 49 → 0 | 0/49, 3.55271368e-15 | 0/8, 0.0078125 | 0/2, 0.5 |
| original | K4 | Strict | join | 9 → 0 | 0/9, 0.00390625 | 0/4, 0.125 | — |
| flipped | K2 | Written | all | 72 → 0 | 0/72, 4.23516474e-22 | 0/8, 0.0078125 | 0/2, 0.5 |
| flipped | K2 | Written | reach | 38 → 0 | 0/38, 7.27595761e-12 | 0/4, 0.125 | — |
| flipped | K2 | Written | join | 34 → 0 | 0/34, 1.16415322e-10 | 0/4, 0.125 | — |
| flipped | K2 | Program | all | 41 → 0 | 0/41, 9.09494702e-13 | 0/5, 0.0625 | 0/2, 0.5 |
| flipped | K2 | Program | reach | 40 → 0 | 0/40, 1.8189894e-12 | 0/4, 0.125 | — |
| flipped | K2 | Program | join | 1 → 0 | 0/1, 1 | 0/1, 1 | — |
| flipped | K2 | Strict | all | 41 → 0 | 0/41, 9.09494702e-13 | 0/5, 0.0625 | 0/2, 0.5 |
| flipped | K2 | Strict | join | 1 → 0 | 0/1, 1 | 0/1, 1 | — |
| flipped | K4 | Written | all | 76 → 0 | 0/76, 2.64697796e-23 | 0/8, 0.0078125 | 0/2, 0.5 |
| flipped | K4 | Written | reach | 39 → 0 | 0/39, 3.63797881e-12 | 0/4, 0.125 | — |
| flipped | K4 | Written | join | 37 → 0 | 0/37, 1.45519152e-11 | 0/4, 0.125 | — |
| flipped | K4 | Program | all | 51 → 0 | 0/51, 8.8817842e-16 | 0/7, 0.015625 | 0/2, 0.5 |
| flipped | K4 | Program | reach | 40 → 0 | 0/40, 1.8189894e-12 | 0/4, 0.125 | — |
| flipped | K4 | Program | join | 11 → 0 | 0/11, 0.0009765625 | 0/3, 0.25 | — |
| flipped | K4 | Strict | all | 51 → 0 | 0/51, 8.8817842e-16 | 0/7, 0.015625 | 0/2, 0.5 |
| flipped | K4 | Strict | join | 11 → 0 | 0/11, 0.0009765625 | 0/3, 0.25 | — |
| both | K2 | Written | all | 67 → 0 | 0/67, 1.35525272e-20 | 0/8, 0.0078125 | 0/2, 0.5 |
| both | K2 | Written | reach | 36 → 0 | 0/36, 2.91038305e-11 | 0/4, 0.125 | — |
| both | K2 | Written | join | 31 → 0 | 0/31, 9.31322575e-10 | 0/4, 0.125 | — |
| both | K2 | Program | all | 40 → 0 | 0/40, 1.8189894e-12 | 0/4, 0.125 | 0/1, 1 |
| both | K2 | Program | reach | 40 → 0 | 0/40, 1.8189894e-12 | 0/4, 0.125 | — |
| both | K2 | Program | join | 0 → 0 | 0/0, 1 | 0/0, 1 | — |
| both | K2 | Strict | all | 40 → 0 | 0/40, 1.8189894e-12 | 0/4, 0.125 | 0/1, 1 |
| both | K2 | Strict | join | 0 → 0 | 0/0, 1 | 0/0, 1 | — |
| both | K4 | Written | all | 72 → 0 | 0/72, 4.23516474e-22 | 0/8, 0.0078125 | 0/2, 0.5 |
| both | K4 | Written | reach | 37 → 0 | 0/37, 1.45519152e-11 | 0/4, 0.125 | — |
| both | K4 | Written | join | 35 → 0 | 0/35, 5.82076609e-11 | 0/4, 0.125 | — |
| both | K4 | Program | all | 46 → 0 | 0/46, 2.84217094e-14 | 0/7, 0.015625 | 0/2, 0.5 |
| both | K4 | Program | reach | 40 → 0 | 0/40, 1.8189894e-12 | 0/4, 0.125 | — |
| both | K4 | Program | join | 6 → 0 | 0/6, 0.03125 | 0/3, 0.25 | — |
| both | K4 | Strict | all | 46 → 0 | 0/46, 2.84217094e-14 | 0/7, 0.015625 | 0/2, 0.5 |
| both | K4 | Strict | join | 6 → 0 | 0/6, 0.03125 | 0/3, 0.25 | — |

### Native replication and presentation sensitivity

Identical text can give different BF16 greedy outputs with different batch sizes, padding and prefix sharing. The first comparison changes from the archived layout to the smaller batches. The second changes only the displayed edge order within our current schedule.

| Schedule | Task | Subset | Archive → fresh original W/L, p | By depth | Original → flipped W/L, p | By depth |
|---|---:|---:|---:|---:|---:|---:|
| K2 | Written | all | 2/3, 1 | 2/3, 1 | 5/6, 1 | 1/2, 1 |
| K2 | Written | reach | 1/1, 1 | 1/1, 1 | 2/2, 1 | 1/1, 1 |
| K2 | Written | join | 1/2, 1 | 1/2, 1 | 3/4, 1 | 0/1, 1 |
| K2 | Program | all | 0/0, 1 | 0/0, 1 | 1/0, 1 | 1/0, 1 |
| K2 | Program | reach | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| K2 | Program | join | 0/0, 1 | 0/0, 1 | 1/0, 1 | 1/0, 1 |
| K2 | Strict | all | 0/0, 1 | 0/0, 1 | 1/0, 1 | 1/0, 1 |
| K2 | Strict | join | 0/0, 1 | 0/0, 1 | 1/0, 1 | 1/0, 1 |
| K4 | Written | all | 1/1, 1 | 0/0, 1 | 4/3, 1 | 3/3, 1 |
| K4 | Written | reach | 0/0, 1 | 0/0, 1 | 2/1, 1 | 1/1, 1 |
| K4 | Written | join | 1/1, 1 | 0/0, 1 | 2/2, 1 | 2/2, 1 |
| K4 | Program | all | 1/3, 0.625 | 1/3, 0.625 | 5/3, 0.7265625 | 2/1, 1 |
| K4 | Program | reach | 0/0, 1 | 0/0, 1 | 0/0, 1 | 0/0, 1 |
| K4 | Program | join | 1/3, 0.625 | 1/3, 0.625 | 5/3, 0.7265625 | 2/1, 1 |
| K4 | Strict | all | 1/3, 0.625 | 1/3, 0.625 | 5/3, 0.7265625 | 2/1, 1 |
| K4 | Strict | join | 1/3, 0.625 | 1/3, 0.625 | 5/3, 0.7265625 | 2/1, 1 |
| B2 | Written | all | — | — | 0/0, 1 | 0/0, 1 |
| B2 | Written | reach | — | — | 0/0, 1 | 0/0, 1 |
| B2 | Written | join | — | — | 0/0, 1 | 0/0, 1 |
| B2 | Program | all | — | — | 0/0, 1 | 0/0, 1 |
| B2 | Program | reach | — | — | 0/0, 1 | 0/0, 1 |
| B2 | Program | join | — | — | 0/0, 1 | 0/0, 1 |
| B2 | Strict | all | — | — | 0/0, 1 | 0/0, 1 |
| B2 | Strict | join | — | — | 0/0, 1 | 0/0, 1 |

## A2 inference cost

Wall time sums batch prefill and decoding. Counts include emitted EOS and exclude padding. Join first attempts are shared by the factorial and budget analyses. Archive retries are separate generations after earlier first attempts. No archived decoding time is included.

| Schedule | Condition | Batches | Responses | Inputs | Outputs | At cap | Single-ID caps | Wall s | Peak MLX GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B2 | base-join | 16 | 80 | 52739 | 81920 | 80 | 80 | 4955.04 | 10.493 |
| B2 | base-reach | 16 | 80 | 33973 | 81920 | 80 | 80 | 4822.20 | 10.086 |
| B2 | written-join | 16 | 80 | 40659 | 81920 | 80 | 80 | 5009.33 | 10.450 |
| B2 | written-reach | 16 | 80 | 21893 | 81920 | 80 | 80 | 4857.93 | 10.043 |
| K2 | Archive retries | 8 | 38 | 29927 | 3263 | 0 | 0 | 231.63 | 9.653 |
| K2 | Join retries | 16 | 74 | 58673 | 6465 | 0 | 0 | 455.59 | 9.644 |
| K2 | base-join | 16 | 80 | 52739 | 7146 | 0 | 0 | 477.05 | 9.620 |
| K2 | base-reach | 16 | 80 | 33973 | 3144 | 0 | 0 | 185.05 | 9.376 |
| K2 | both-join | 16 | 80 | 62979 | 5812 | 0 | 0 | 357.20 | 9.643 |
| K2 | doc-join | 16 | 80 | 54579 | 5006 | 0 | 0 | 389.54 | 9.624 |
| K2 | example-join | 16 | 80 | 61139 | 5812 | 0 | 0 | 355.66 | 9.639 |
| K2 | written-join | 16 | 80 | 40659 | 21282 | 5 | 0 | 1894.23 | 9.596 |
| K2 | written-reach | 16 | 80 | 21893 | 3914 | 0 | 0 | 223.87 | 9.350 |
| K4 | Archive retries | 5 | 25 | 19593 | 1908 | 0 | 0 | 267.66 | 10.622 |
| K4 | Join retries | 13 | 53 | 41162 | 3997 | 0 | 0 | 586.53 | 10.834 |
| K4 | base-join | 16 | 80 | 52739 | 8522 | 0 | 0 | 1162.79 | 10.491 |
| K4 | base-reach | 16 | 80 | 33973 | 3144 | 0 | 0 | 313.28 | 10.084 |
| K4 | both-join | 16 | 80 | 62979 | 5237 | 0 | 0 | 574.82 | 10.529 |
| K4 | doc-join | 16 | 80 | 54579 | 7175 | 0 | 0 | 1018.83 | 10.498 |
| K4 | example-join | 16 | 80 | 61139 | 5611 | 0 | 0 | 591.69 | 10.522 |
| K4 | written-join | 16 | 80 | 40659 | 20841 | 1 | 0 | 2896.34 | 10.448 |
| K4 | written-reach | 16 | 80 | 21893 | 4112 | 0 | 0 | 388.88 | 10.041 |
| All | All | 330 | 1630 | 954541 | 450071 | 326 | 320 | 32015.13 | 10.834 |

Single-ID caps repeat exactly one token ID from the first token to the 1,024th. The set of such IDs across B2 responses was `38061`.

## A4 · Dory K4 sampled thinking

Dory 2.0 4B used one BF16 draw per item with thinking enabled, temperature 1.0, top-p 0.95 and an 8,192-token cap. We kept the literal `{reasoning effort: efficient}` marker from Sprint 07 and did not run a marker-free arm. The 40 native prompts match the archive. For each singleton the seed is the first 32 bits of the canonical SHA-256 of `[50421, "thinking", [prompt_token_ids]]`.

Every pass requires a unique thinking closure, a native stop by the cap and success in every required world. The 60 checks include both catalog versions for counterfactuals and both result orders for joins. The original A4 grader applies throughout. Five choices give a 20% random letter baseline on joins, but a bare guess fails grounding. Other strata have no uniform chance rate.

| Stratum | Sampled K4 | Greedy-thinking K4 | K4 pass@4 | Greedy-thinking Qwen | Sampled caps | Closed | Input | Emitted | Wall s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Store | 3/10 (30.0%) | 2/10 (20.0%) | 5/10 (50.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 4,701 | 12,813 | 1,579.92 | 8.723 |
| Counterfactual | 3/10 (30.0%) | 2/10 (20.0%) | 6/10 (60.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 4,527 | 11,202 | 1,361.16 | 8.658 |
| Workflow | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 5,899 | 33,526 | 4,002.92 | 8.992 |
| Joins | 8/10 (80.0%) | 9/10 (90.0%) | 7/10 (70.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 6,727 | 21,882 | 2,704.89 | 9.238 |
| All | 14/40 (35.0%) | 13/40 (32.5%) | 18/40 (45.0%) | 0/40 (0.0%) | 0/40 (0.0%) | 40/40 (100.0%) | 21,854 | 79,423 | 9,648.89 | 9.238 |

### Sampled outcomes

Each item counts once. A cap takes precedence over closure. Missing or ambiguous thinking boundaries at EOS count separately. With two worlds, one failure type determines the diagnosis even if the other world passes. Mixed means two distinct failure types.

| Stratum | Cap | Invalid closure | Extraction or syntax | Other runtime or budget | Schema or grounding | State or minefield | Wrong answer | Mixed | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Store | 0 | 0 | 1 | 2 | 4 | 0 | 0 | 0 | 3 |
| Counterfactual | 0 | 0 | 3 | 1 | 3 | 0 | 0 | 0 | 3 |
| Workflow | 0 | 0 | 0 | 2 | 0 | 8 | 0 | 0 | 0 |
| Joins | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 8 |
| All | 0 | 0 | 4 | 6 | 8 | 8 | 0 | 0 | 14 |

### Cost on the Mac

Input includes every prefill. Emitted tokens include EOS. Seconds include prefill and decoding, excluding model loading, I/O and grading. The new arm used batch one with an 11 GiB MLX allocation guard. Archived batches of ten include padding and waiting for the longest answer. Heavy swap affected the original Qwen timing. The oracle requires a verifier and charges all four non-thinking draws at 1,024 tokens each, temperature 0.6 and top-p 0.95.

| Policy | Draws | Cap / draws | Closed / draws | Input | Emitted | Total tokens | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| K4 sampled thinking | 40 | 0/40 (0.0%) | 40/40 (100.0%) | 21,854 | 79,423 | 101,277 | 9,648.89 |
| K4 greedy thinking | 40 | 0/40 (0.0%) | 40/40 (100.0%) | 21,854 | 70,117 | 91,971 | 3,420.21 |
| K4 oracle pass@4 | 160 | 0/160 (0.0%) | — | 86,296 | 26,192 | 112,488 | 1,529.11 |
| Qwen greedy thinking | 40 | 14/40 (35.0%) | 26/40 (65.0%) | 20,751 | 129,365 | 150,116 | 20,278.57 |

### Paired Mac comparisons

Wins favor sampled K4 and losses favor the comparator. Item p-values are two-sided exact McNemar tests. Grouped tests sign the net change within each group and omit ties. Template grouping pools both store strata as one catalog. Cluster grouping separates catalog properties. Both retain workflow templates and one join group. All tests are exploratory and unadjusted.

| Stratum | Comparator | Item W/L, p | Templates | Template W/L, p | Clusters | Cluster W/L, p |
|---|---:|---:|---:|---:|---:|---:|
| Store | K4 greedy thinking | 1/0, 1 | 1 | 1/0, 1 | 4 | 1/0, 1 |
| Store | K4 oracle pass@4 | 1/3, 0.625 | 1 | 0/1, 1 | 4 | 1/2, 1 |
| Store | Qwen greedy thinking | 3/0, 0.25 | 1 | 1/0, 1 | 4 | 3/0, 0.25 |
| Counterfactual | K4 greedy thinking | 3/2, 1 | 1 | 1/0, 1 | 6 | 3/1, 0.625 |
| Counterfactual | K4 oracle pass@4 | 2/5, 0.453125 | 1 | 0/1, 1 | 6 | 1/2, 1 |
| Counterfactual | Qwen greedy thinking | 3/0, 0.25 | 1 | 1/0, 1 | 6 | 3/0, 0.25 |
| Workflow | K4 greedy thinking | 0/0, 1 | 4 | 0/0, 1 | 4 | 0/0, 1 |
| Workflow | K4 oracle pass@4 | 0/0, 1 | 4 | 0/0, 1 | 4 | 0/0, 1 |
| Workflow | Qwen greedy thinking | 0/0, 1 | 4 | 0/0, 1 | 4 | 0/0, 1 |
| Joins | K4 greedy thinking | 1/2, 1 | 1 | 0/1, 1 | 1 | 0/1, 1 |
| Joins | K4 oracle pass@4 | 2/1, 1 | 1 | 1/0, 1 | 1 | 1/0, 1 |
| Joins | Qwen greedy thinking | 8/0, 0.0078125 | 1 | 1/0, 1 | 1 | 1/0, 1 |
| All | K4 greedy thinking | 5/4, 1 | 6 | 1/1, 1 | 13 | 4/2, 0.6875 |
| All | K4 oracle pass@4 | 5/9, 0.423950195 | 6 | 1/1, 1 | 13 | 3/4, 1 |
| All | Qwen greedy thinking | 14/0, 0.000122070312 | 6 | 2/0, 0.5 | 13 | 6/0, 0.03125 |

### Qwen model-card sampling on the Razer

The [Razer general preset, commit 81ca968](https://github.com/macshonle/dory-loop-lab/blob/81ca9688477a7fbab97fb66e8355d6c5729e1401/reports/QWEN-THINKING-A4.md) used one CUDA draw with temperature 1.0, top-p 0.95, top-k 20 and presence penalty 1.5. Both models used their recommended samplers. The backend, tokenizer, effort framing and extra filters differ. The matched 8,192-token cutoff gave Qwen 4/40 with five caps and 37 closed spans. Its longer 32,768-token budget gave 6/40 with no caps and all spans closed. These are two cutoffs of the same responses. Dory remains at 8,192 in both comparisons.

All Qwen general passes were joins. At 8,192 it solved four of the nine joins solved by K4 greedy thinking. At 32,768 it solved five of those nine and the one remaining join. All joins share one template and one cluster, so these totals identify both grouped tests.

The published totals leave individual join identities unspecified. Sampled K4 missed two joins that greedy K4 passed. The number Qwen solved among those two is the only missing count at each cutoff. That count is the Qwen-only column below. We enumerate every compatible item-level W/L and exact p per cutoff. The bounds quantify uncertainty about the missing overlap. They exclude sampling uncertainty. The two cutoffs can constrain one another, so their extremes may occur in different pairings.

| Qwen cap | Sampled K4 /40 | Qwen /40 | Item W range | Item L range | Item p range | Templates | Template W/L, p | Clusters | Cluster W/L, p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 14 | 4 | 10–12 | 0–2 | 0.001953125–0.0129394531 | 6 | 2/0, 0.5 | 13 | 6/0, 0.03125 |
| 32,768 | 14 | 6 | 8–10 | 0–2 | 0.0078125–0.0385742188 | 6 | 2/0, 0.5 | 13 | 6/0, 0.03125 |

| Qwen cap | Both correct | K4 only | Qwen only | Exact item p |
|---|---:|---:|---:|---:|
| 8,192 | 2 | 12 | 2 | 0.0129394531 |
| 8,192 | 3 | 11 | 1 | 0.00634765625 |
| 8,192 | 4 | 10 | 0 | 0.001953125 |
| 32,768 | 4 | 10 | 2 | 0.0385742188 |
| 32,768 | 5 | 9 | 1 | 0.021484375 |
| 32,768 | 6 | 8 | 0 | 0.0078125 |

With only these two aggregate counts, rerun `python -B -m looplab.ptc.aim_thinking_report --qwen-only COUNT_AT_8192 COUNT_AT_32768`. For independent verification from the original replays, use the audit branch on the Razer. Run `python -B -m looplab.ptc.aim_thinking export-flags --general runs/qwen-thinking-a4/general` in the checkout with the two local general replays. The command verifies both hashes. Save only the printed JSON locally in `runs/aim1-audit/a4/qwen-flags.json` on the Mac, preserving selector order. Rebuild with `python -B -m looplab.ptc.aim_thinking_report --flags runs/aim1-audit/a4/qwen-flags.json`. Keep flags and replays out of Git.

A4 input seal SHA-256 `99b1c50b9f1fdfac817ee6f422d4d6e1972c2c08cebfa9f236219fdfe0b80ed0`. Both CPU replays agreed on trial SHA-256 `ee07a3445b56ce91f7369a36cf88e14a0ffc735a0c9f0a86705246f28c158113`.

## Verification and reproduction

All new inference used the frozen [Dory 2.0 4B MLX BF16 checkpoint](https://huggingface.co/netprojects/Nemotron-Labs-Dory2.0-4B-MLX-bf16/tree/af684721c4ab7e71eb63fb60b70146f2faae8aa5) at revision `af684721c4ab7e71eb63fb60b70146f2faae8aa5`. Its [generation configuration](https://huggingface.co/netprojects/Nemotron-Labs-Dory2.0-4B-MLX-bf16/blob/af684721c4ab7e71eb63fb60b70146f2faae8aa5/generation_config.json) sets the A4 sampling parameters. All Metal processes acquired the same exclusive `../atlas/.metal.lock` before loading MLX. No training or Qwen inference ran. The MLX allocation limits were 12 GiB for A2 and 11 GiB for A4 and the separate numerical check. Reported peaks measure MLX allocation, not total system memory or swap.

The CPU environment used Python 3.11.18, Node 26.15.1 and Psychoscript 0.21.0. The inference environment used Python 3.12.11, MLX 0.32.5, MLX-LM 0.32.2 and tokenizers 0.23.3. The CPU trace audit reproduced the same exports in 5.44 and 5.68 seconds. A2 inference took 32,015.13 s summed across batches. A separate CPU replay reproduced the complete stored trial objects across all 38 blocks in 337.61 s. A4 took 9,648.89 s summed across individual draws. Its two CPU grading passes took 12.69 and 11.00 s. These timings exclude lock waits.

| Input or receipt | SHA-256 |
|---|---|
| New A2 design and prompt manifest | `8c52b91cea48530ec17e0ea9961e11c8327d81120a330ddcc30e723dbe159e18` |
| A2 manifest of all 38 graded blocks | `9fc24d099d8958d785141313c1750b773d5ae4fcdce3374408cd3a697b4bd671` |
| A4 ordered sampled-thinking prompts | `2d26225f48abc4c4c975ad46a7b5b583cd7733eb828f567da5bda273c2ec8b98` |
| A4 generation configuration | `a6bd505cb66d4a5a24150c04d73123c6782e2dcde32288a1f306acdab23ff196` |
| A4 completed journal | `8cce5dc141bade87cbade79245a393102856ea2df37e46ba4c960e3dd9178333` |
| Razer general-preset replay, published digest | `6be978d0e11a71dbe120e050962ca551372c1f8208568c6e41c577deb83c396a` |

### Source checkpoints

| Scope | Git commit |
|---|---|
| Base of this worktree on `mac/curve-v1` | `40644838b1e08a9ffc886e13fd3d92b82ad4ede7` |
| Sprint 07 lifted-cap report | `691bddef91191e2e61bb647afda30d021e7da9ab` |
| Razer model-card comparison | `81ca9688477a7fbab97fb66e8355d6c5729e1401` |
| A2 driver, grader and budget condition | `48fc9e0c68a4ae01ab305d964933c9ac06ab5a4d` |
| A4 sampled thinking | `18510020ab0ba7df5388d7a605053e10d04149e3` |
| Archive evidence and schema replay | `2c2e95bbbd4a26287cdbc4d02b5961a3ba0435a7` |
| Independent singleton check | `675e22397e0b766a16a0c321a9379b6570b6564e` |
| Aggregate analysis and tests | `471bc92c02d3c3fedb47765ee5dee5628d21daa9` |

### Commands

Use a fresh audit worktree with pinned assets in the same sibling layout. The archive lives under `../dory-loop-lab/runs/lifted-caps-v1/`. The A4 selector reads the existing `../dory-loop-lab/data/store-v1/` fixtures. The two interpreters below name the CPU and MLX environments on the audit machine. All new journals, traces and derived tables live under ignored `runs/aim1-audit/`. Freeze once. The two `run` commands check existing receipts before resuming. The separate singleton diagnostic expects a fresh output file.

```bash
set -e
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CPU=../glide/.wan-venv/bin/python
MLX=../ouro/.venv/bin/python
npm ci --ignore-scripts --prefix looplab/ptc --offline --no-audit --no-fund

"$CPU" -B -m looplab.ptc.aim_audit
"$CPU" -B -m looplab.ptc.aim_graph freeze
"$CPU" -B -m looplab.ptc.aim_thinking freeze
DORY_TEST_METAL=1 "$CPU" -B -m unittest tests.test_aim_budget -v
"$MLX" -B -u -m looplab.ptc.aim_graph run
"$CPU" -B -m looplab.ptc.aim_graph replay
"$CPU" -B -m looplab.ptc.aim_graph_report >runs/aim1-audit/graphs.md
"$MLX" -B -u -m looplab.ptc.aim_thinking run
PYTHONHASHSEED=37 "$CPU" -B -m looplab.ptc.aim_thinking grade --replay 1
PYTHONHASHSEED=59 "$CPU" -B -m looplab.ptc.aim_thinking grade --replay 2
"$CPU" -B -m looplab.ptc.aim_thinking pairs
"$CPU" -B -m looplab.ptc.aim_thinking_report >runs/aim1-audit/thought.md
"$MLX" -B -u -m looplab.ptc.aim_sanity
"$CPU" -B -m unittest discover -s tests -v
```

### Tests and file isolation

The full CPU discovery run took 92.04 s. **359 passed and eight optional Metal tests skipped. All eight passed separately under the Metal lock**, covering all 367 discovered tests. The CPU suite included the checksum-verified PopQA and USGS inputs copied to ignored `data/store-inputs/`. For the optional checkpoint parity test we staged the pinned validation array in ignored `data/curve-v1/` and read the existing Dory S0 test fixture. This adapter was confined to that regression test. Ruff check and format checks passed on the 14 new Python files.

The two PyTorch/MLX parity modules acquire the lock within their MLX subprocesses. The other optional tests require an external lock around the suite. The following combines the optional invocations for reproduction.

```bash
export DORY_TEST_METAL=1 DORY_MLX_DIR=../dory2/bf16
export DORY_S0_ARCHIVE=../dory-loop-lab/runs/sprint-03
"$CPU" -B -m unittest tests.test_aim_budget tests.test_lifted_ablate -v
"$MLX" -B - <<'PY'
from pathlib import Path
import unittest
from looplab.ptc.greedy import exclusive
with exclusive(Path("../atlas/.metal.lock")):
    import mlx.core as mx
    mx.set_memory_limit(11 * 2**30)
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ["tests.test_decay_mlx", "tests.test_mac_history", "tests.test_mac_s0"]
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful() and not result.skipped
PY
```

All 456 archived files retained the same relative paths, byte counts, modification timestamps and SHA-256 digests as the pre-run inventory. The local inventory hash is `129ed478bcb28ef52de6c38715ddaa0b09141791dca920c406c6be9c611ee5f1`. Timing fields and filesystem timestamps are run-specific. The branch contains only the audit source, tests and this aggregate report.
