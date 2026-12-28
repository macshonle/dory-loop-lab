# Mission 2 · Does a contextual page help before training?

**Flat tools won the strict task comparison, 6/18 versus 0/18.** All six
wins were second-turn publications. The page interface used 19.8% fewer
prompt tokens and produced fewer illegal bridge calls. Part of that reduction
came from programs that failed before reaching any endpoint.

State and returned value tell different stories. On the first turn the page
planner **booked the correct slot in 9/9 cases**. It returned the whole response
object, including the correct receipt and an actions list, in every case. The
required answer was the receipt string. The second attempts failed to recover
it. The flat planner made no bookings. All 18 flat planner failures and seven
page retries passed an object where a list of refs was required. The remaining
two retries failed during local variable initialization.

In the pipeline, 9/9 first-turn flat scripts and 18/18 page scripts failed on
a JavaScript reference to `source` before initialization. None of those turns
reached a tool. The six flat successes extracted the source ref on retry.
The other three passed a response object to the manifest call instead of a ref.

**No blocked calls and no capability-index reads occurred.** The reference
and negative tests verify that feedback works. This run does not estimate
its causal effect. The clearest next control would change the binding and
return conventions alone while keeping tool semantics fixed.

## Matched outcomes

| Task | Arm | First pass | By turn 2 | Illegal | Blocked | Index reads | Calls | Turns/solve | Calls/solve | Prompt tokens | Output tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| planner | flat | 0/9 | 0/9 | 18 | 0 | 0 | 36 | — | — | 12,124 | 1,624 |
| planner | page | 0/9 | 0/9 | 7 | 0 | 0 | 68 | — | — | 9,428 | 1,681 |
| pipeline | flat | 0/9 | 6/9 | 3 | 0 | 0 | 30 | 2.00 | 4.00 | 7,087 | 1,054 |
| pipeline | page | 0/9 | 0/9 | 0 | 0 | 0 | 0 | — | — | 5,975 | 897 |
| all | flat | 0/18 | 6/18 | 21 | 0 | 0 | 66 | 2.00 | 4.00 | 19,211 | 2,678 |
| all | page | 0/18 | 0/18 | 7 | 0 | 0 | 68 | — | — | 15,403 | 2,578 |

| Page relative to flat | Gained | Lost | Both passed | Neither passed |
|---|---:|---:|---:|---:|
| planner | 0 | 0 | 0 | 9 |
| pipeline | 0 | 6 | 0 | 3 |
| all | 0 | 6 | 0 | 12 |

| Arm and unit | N | Extract / syntax | Runtime / budget | Schema / grounding | State / minefield | Wrong value | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| flat · final | 18 | 0 | 0 | 12 | 0 | 0 | 6 |
| page · final | 18 | 0 | 11 | 7 | 0 | 0 | 0 |
| flat · all turns | 36 | 0 | 9 | 21 | 0 | 0 | 6 |
| page · all turns | 36 | 0 | 20 | 7 | 0 | 9 | 0 |


Dashes indicate that no task passed, so no per-solve mean exists. Final
failure types can obscure the first error. In particular all nine first-turn
page planner errors were wrong returned values.

## Design

Compare the same frozen K4 checkpoint and greedy [program contract](PTC-BASELINE.md)
with the same unrelated lamp demonstration in both arms. Each model response
is one script with at most 320 new tokens, 48 host calls, 1,000 ms VM time
and 16,384 output bytes. Both arms may submit a second script if the first
does not solve the task. The host preserves state and supplies the public
outcome and last two calls, truncated after 900 characters. No grade, gold
answer, private state, reference code or failure label enters the next prompt.
The clock and random stream reset at each VM invocation.

- **Flat** lists every ordinary endpoint and its argument and return contracts
  up front. A request with an unmet precondition receives an opaque error.
- **Page** shows a summary, currently available actions and the signatures or
  dependencies needed to proceed. Results expose further actions. A blocked
  request returns its missing prerequisite and related producer operations.
  The page adds `whyBlocked({action})`. The host derives these explanations
  and the actual checks from the same rules. The second prompt refreshes the
  page. This is a bundled comparison of presentation, feedback and discovery.
  It cannot isolate the effect of the additional query alone.

The [planner](../looplab/ptc/planner.py) exposes 18 unsorted typed slot refs
across three rooms. Personal and room holds overlap parts of appointments.
Find the requested free slot, inspect it, book it once and return the receipt.
The reference uses day, filter, sort, slice, open and schedule. Other correct
selection logic earns credit. A wrong booking is irreversible within a task.

The [pipeline](../looplab/ptc/pipeline.py) uses four declarative rules. Each
takes a project or a previous artifact reference and produces the next one.
Only a successful check enables publishing. Publishing twice creates a duplicate.
Passing requires the receipt string and exactly one correct publication.

We took the first seed from 900 upward for each room × ordinal combination,
before inference. Seeds were 900, 901, 905, 907, 908, 912, 915, 924 and 933.
The workspace uses the same seeds. Both arms share goals, artifacts and
transition rules. The nine workspaces vary refs within one dependency template,
which limits the evidence for generalization. There are 18 task pairs.

## Scoring

The unit is a task, with a separate breakdown by script turn. Illegal calls are
malformed requests or invalid refs reaching the VM bridge, including argument
errors before host dispatch. A blocked call reaches a recognized operation
whose current prerequisites fail. A guessed, nonexistent JS function can
cause a schema error without a bridge call. A capability-index read itself
is never a blocked call. Uncommitted errors can be recovered. Check the final
state and receipt even when the program runs without throwing.

Per-solved means include both turns of a recovered task. Total input tokens
include every delivered prompt, including unsuccessful tasks and replayed
context. Shorter prompts and fewer retries can both lower that total. Primary
failure buckets describe the final attempt on each task. Illegal and blocked
counts include all attempts and are disjoint at the call level.

## Reproduction and checks

Implementation commit [`26d0e110d4851c05ba6e586c4a1a36943a6615f2`](https://github.com/macshonle/dory-loop-lab/commit/26d0e110d4851c05ba6e586c4a1a36943a6615f2).

Starting commit `61906f6bd89620774c2bfc72ee832f30a8103392`. The [execution
record](MAC-SPRINT-03.md) gives the implementation commit. Local state,
programs and traces stay in `runs/hateoas-v1`. Use a fresh output directory
to start over.

```sh
git log -1 --diff-filter=A --format=%H -- looplab/ptc/hateoas.py
python -B -m looplab.ptc.hateoas controls --out runs/hateoas-v1
python -B -m unittest discover -s tests -v
../ouro/.venv/bin/python -B -u -m looplab.ptc.hateoas generate --model ../dory2/bf16 --lock ../atlas/.metal.lock --out runs/hateoas-v1
python -B -m looplab.ptc.hateoas replay --out runs/hateoas-v1
```

Before model evaluation, all 36 reference programs passed with no blocked
or illegal requests. Zero of 36 two-turn null controls passed. Repeating all
controls with fresh worlds yielded identical results. CPU tests passed 194
with six optional Metal skips. The controls and generation commands enforce a
matching source fingerprint.

| Scope | SHA-256 |
|---|---|
| Host and evaluation contract | `020274e9a290cbf1b9bad053fa51656044c038861012e980a0e2c0e0a7fc1838` |
| Deterministic controls | `466dfdd15a9b7ea58f98ee35f704a00eed31d94a1618fc2ec3d128976a17839b` |
| First-turn plan manifest | `b943c6a8d910800117a7dc59df8c5d71bcd5060ed910778686f7c6f553bb9fc9` |
| Second-turn plan manifest | `eafcaed40248d494a26be723116e40b24acc8363c00af00aedce0b73c2d7cf09` |
| Traces | `728c2714c1ae7a80302a3cf49d4ee36fd42ebcd666ec1f7f288a89e6b41854e3` |

Offline replay of all 72 model turns reproduced the traces byte for byte.
