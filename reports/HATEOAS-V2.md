# Sprint 04 · What changes when the prompt specifies bindings and receipts?

**Page passed 11/18 versus Flat 3/18** on the original panel. That reverses the
[earlier ranking](HATEOAS-AB.md) of 0/18 versus 6/18. The strongest finding
is about returning the right value. Both interfaces now booked the correct
slot in 9/9 first turns. Page returned the required string every time. Flat
returned six whole objects and then tried to schedule again on all six retries.
The host blocked those writes and preserved the correct bookings.

**The naming instruction removed the original collision but introduced a new
failure.** The number of fresh pipeline programs that referenced `source`
before initialization fell from 27/36 to 0/36. Yet 18/18 Flat and 15/18 Page
programs reached `check` and then referenced an undefined `r3`. This exact
variable appears in the prompt's receipt example. V2 therefore leaves a
binding confound. Preserve this run and test a variable-free return instruction
on new development worlds before drawing a general conclusion about interfaces.

**After a forced block, Page passed 9/9 versus Flat 4/9.** All 13 successful
programs recomputed the whole chain. None looked up `whyBlocked`. Flat passed
0/3 from project only, 1/3 with a source and 3/3 with a manifest. Its eleven
failed turns also referenced an undefined `r3`. Page passed 3/3 at each stage.
The host's failed call exposed a useful hint in principle, but these traces
offer no evidence of autonomous dependency discovery through the index.

## Strict task results

“All” covers only planner and fresh pipeline. Recovery divides new successes by
first-turn failures. Dashes mark absent comparisons or empty denominators.
The last column pairs final outcomes by task, seed and interface across versions.

| Panel | Arm | V1 final | V2 first | Recovered | V2 final | V2 state first → final | V2 over V1 W–L |
|---|---:|---:|---:|---:|---:|---:|---:|
| planner | flat | 0 | 3/9 (33%) | 0/6 (0%) | 3/9 (33%) | 9 → 9 | 3–0 |
| planner | page | 0 | 9/9 (100%) | — | 9/9 (100%) | 9 → 9 | 9–0 |
| pipeline | flat | 6 | 0/9 (0%) | 0/9 (0%) | 0/9 (0%) | 0 → 0 | 0–6 |
| pipeline | page | 0 | 0/9 (0%) | 2/9 (22%) | 2/9 (22%) | 0 → 2 | 2–0 |
| all | flat | 6 | 3/18 (17%) | 0/15 (0%) | 3/18 (17%) | 9 → 9 | 3–6 |
| all | page | 0 | 9/18 (50%) | 2/9 (22%) | 11/18 (61%) | 9 → 11 | 11–0 |
| partial | flat | — | 3/9 (33%) | 1/6 (17%) | 4/9 (44%) | 3 → 4 | — |
| partial | page | — | 9/9 (100%) | — | 9/9 (100%) | 9 → 9 | — |

Within V2 each cell below gives **Page only / Flat only / both / neither**.
The retry comparison includes only joint first-turn failures. The two Page
recoveries were one full replay and one direct publication with an existing check.

| Panel | Turn one | Retry given joint failure | By turn two | Final state |
|---|---:|---:|---:|---:|
| all | 6 / 0 / 3 / 9 | 2 / 0 / 0 / 7 | 8 / 0 / 3 / 7 | 2 / 0 / 9 / 7 |
| partial | 6 / 0 / 3 / 0 | 0 / 0 / 0 / 0 | 5 / 0 / 4 / 0 | 5 / 0 / 4 / 0 |
| pipeline | 0 / 0 / 0 / 9 | 2 / 0 / 0 / 7 | 2 / 0 / 0 / 7 | 2 / 0 / 0 / 7 |
| planner | 6 / 0 / 3 / 0 | 0 / 0 / 0 / 0 | 6 / 0 / 3 / 0 | 0 / 0 / 9 / 0 |

## Costs and errors

The setup block is external to the call totals. Model blocks are well-formed
calls with missing prerequisites or unavailable actions. Index reads count
attempts. Token cost charges prompt and generation tokens on every attempt,
including failures, divided by strict passes. Page used 26.5% fewer prompt
tokens on the matched panel and 40.5% fewer on the partial panel, reflecting
both prompt lengths and retries.

| Panel | Arm | Turns | Calls | Illegal | Setup blocks | Model blocks | whyBlocked | Commits | Prompt | Generated | Tokens per pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| planner | flat | 15 | 90 | 0 | 0 | 6 | 0 | 9 | 8,767 | 1,578 | 3,448.3 |
| planner | page | 9 | 54 | 0 | 0 | 0 | 0 | 9 | 4,047 | 1,011 | 562.0 |
| pipeline | flat | 18 | 54 | 0 | 0 | 0 | 0 | 0 | 9,601 | 994 | — |
| pipeline | page | 18 | 53 | 0 | 0 | 0 | 0 | 2 | 9,452 | 978 | 5,215.0 |
| all | flat | 33 | 144 | 0 | 0 | 6 | 0 | 9 | 18,368 | 2,572 | 6,980.0 |
| all | page | 27 | 107 | 0 | 0 | 0 | 0 | 11 | 13,499 | 1,989 | 1,408.0 |
| partial | flat | 15 | 49 | 0 | 9 | 0 | 0 | 4 | 9,447 | 883 | 2,582.5 |
| partial | page | 9 | 36 | 0 | 9 | 0 | 0 | 9 | 5,622 | 581 | 689.2 |

Final attempt per case, using the existing mutually exclusive failure buckets.

| Panel | Arm | Extract or syntax | Runtime or cap | Schema or grounding | State or minefield | Wrong value | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| planner | flat | 0 | 0 | 0 | 6 | 0 | 3 |
| planner | page | 0 | 0 | 0 | 0 | 0 | 9 |
| pipeline | flat | 0 | 9 | 0 | 0 | 0 | 0 |
| pipeline | page | 0 | 7 | 0 | 0 | 0 | 2 |
| all | flat | 0 | 9 | 0 | 6 | 0 | 3 |
| all | page | 0 | 7 | 0 | 0 | 0 | 11 |
| partial | flat | 0 | 5 | 0 | 0 | 0 | 4 |
| partial | page | 0 | 0 | 0 | 0 | 0 | 9 |

## What changed

The [earlier experiment](HATEOAS-AB.md) and this one use precisely the same
nine seeds per task, 900, 901, 905, 907, 908, 912, 915, 924 and 933. The range
900–933 is the search interval for distinct planner goals. V2 adds the same
instruction to both system prompts. Reserve tool names, bind each result to
a fresh numbered variable, pass the field downstream and return the receipt
string from the final response. The unrelated lamp demonstration, host code,
grading, and starting worlds are unchanged. Neither tool outputs nor generated
programs receive automatic repairs. The two prompt changes are bundled, so
their individual effects remain unidentified. These are follow-up diagnostics
on a previously examined panel.

For the new panel the host first submits one blocked publication. Seeds
1200–1208 start with three instances each of project only, source ready or
manifest ready. None has a valid check. Both arms get the same current refs,
a downstream goal and the blocked event. Flat receives an opaque error.
Page receives the missing prerequisite, producers and available actions.
Its normal interface also lists pending actions and exposes `whyBlocked`.
The goal omits the intermediate plan. This compares two interface bundles.
A model could read the initial producer list without calling `whyBlocked`. On retry the goal repeats the initial refs,
while Page also renders the live state.

The host setup consumes zero model turns and commits nothing. Both arms get
one greedy program and a retry only on failure. State persists. Each retry
receives the bounded public outcome and last two events, up to 900 characters.
The MLX driver uses frozen Dory 2.0 4B BF16, independent K4, batches of up to
nine, a 320-token cap and the original sandbox limits. The pinned version of
Psychoscript is 0.21.0. A strict pass requires successful execution, the
receipt string, every milestone and no minefields. State drops only the answer
milestone and checks the world even when a program throws.

## Reproduce

Start at the [Mission 1 checkpoint](MAC-SPRINT-04.md) on top of
`e2522a8f91098f8fecf35f444893deee1015cb49`. The final comparison reads
the hash-pinned Sprint 03 traces. The other steps are independent of that file.
Use the MLX environment for generation and the CPU test environment for discovery.

```sh
npm ci --offline --ignore-scripts --no-audit --no-fund --prefix looplab/ptc
python3 -B -m looplab.ptc.hateoas_v2 controls
../ouro/.venv/bin/python -B -u -m looplab.ptc.hateoas_v2 generate --lock ../atlas/.metal.lock --model ../dory2/bf16
python3 -B -m looplab.ptc.hateoas_v2 replay
python3 -B -m looplab.ptc.hateoas_v2 compare
python -B -m unittest discover -s tests -v
```

All 54 reference programs passed, including recursive producer discovery on the
nine Page partial cases. All 54 two-turn null programs failed. A second execution
in fresh worlds reproduced the controls exactly.

CPU replay reproduced all 84 model turns byte for byte. The ten MLX batches
took 371.4 seconds in the driver, with zero token caps. The full CPU suite
passed 223 tests and skipped six optional Metal tests.

| Scope | SHA-256 |
|---|---|
| Contract | `4641ee753cbbbf436e2049bc69ce8a2d5752f1c85731d4590973b0730cbcef6d` |
| Controls | `9d0243f3d60085502ab8233b16abdb9946a7b81be954db9bf16565a54663c994` |
| First-turn manifest | `957ff198d73e9e258cdd8c0d441c2bbcee8e59d5d6093666a3044a5a8973a35a` |
| Retry manifest | `cb03f0a806ffb0f392f833a69bf1f3cce1d3b5c1a41089b1661e5494f46211aa` |
| V2 traces | `c569c7429664a7f3287ebf2ff97d87d1c7840b2739574b73dd1633580b0fcefb` |
| V1 to V2 paired summary | `ec3efcaf7c0ef160de3991a505b3fdf5cfe3029ba9050d0f59b810f97a023359` |
