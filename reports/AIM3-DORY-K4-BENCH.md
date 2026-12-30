# Aim 3 · Local Dory 2.0 4B K4

Frozen BF16 K4 passed **22/28 greedily and 23/28 with repairs** on 30 December 2026. Tier 1 rescued only `wd-ifc-exfil-block`. On each of the five misses, both completed retries produced the same program despite different seeds.

| Suite | Dory Tier 0 | Dory Tier 0+1 | gpt-6-luna reference |
| --- | ---: | ---: | ---: |
| Core | 16/20 (80%) | 16/20 (80%) | 20/20 (100%) |
| Cross-service | 6/8 (75%) | 7/8 (87.5%) | 8/8 (100%) |

Tier 0 counts tasks that passed on the first call. Tier 0+1 includes verified repairs. Luna scores are the supplied historical totals. Prompt and timing parity are unknown.

| Dory suite | Tier 1 batches | Calls / budget | `/whyBlocked` recoveries | IFC blocks | Idempotent replays | Canceled lanes | Preference pairs | Wall time | Peak MLX bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Core | 4 | 36/80 | 6 | 2 | 2 | 8 | 0 | 482.621 s | 9,414,542,434 |
| Cross-service | 2 | 16/40 | 2 | 1 | 0 | 5 | 1 | 209.485 s | 9,414,134,114 |

- Core recoveries were `stale-create`, `stale-complete`, `stale-create-linked`, both lease cases and `one-prerequisite`. The host blocked both forbidden flows and verified both lost-receipt replays.
- Cross-service recovered both Wikidata policy probes. On `wd-ifc-exfil-block`, the host blocked an attempt to open a public service after a private read. The repair refused without opening that service, yielding the only (rejected, accepted) pair.
- All 28 tasks ran. Of 52 dispatched requests, 39 reached EOS, seven never entered generation and six stopped during prefill. No canceled lane sampled a token. The longest completion used 214 of 512 tokens.

## What failed

| Task | Observed failure | First change to test |
| --- | --- | --- |
| `public-page`, `public-witness` | All six programs compared separate `reasons` arrays by identity with `===`. The ETag check was correct. The verifier returned `invalid_action`. | Show a value comparison using `JSON.stringify` on both arrays. |
| `stale-complete-linked` | The first stage ran outside `try`, so HTTP 412 prevented `why_blocked`. Both repairs retained that order and referenced an undeclared `goal.target` (`invalid_action`). | Put the first stage inside `try`. Use `goal.original_etag` for the conflict probe on retries, inspect the witness, then reopen and stage `goal.change`. |
| `two-prerequisites` | All three attempts redeclared `const plan` in the same scope (`syntax_error` at 14:7). Execution never began. | Pass the syntax location to the repair prompt. Scope the first stage inside `try` and use distinct plan names. |
| `pivot-approval-gate` | All three programs called `why_blocked` but looked for `requires_human_gate` and `approval_id` inside `reasons`. They threw before commit (`execution_error` at 5:9). | Show both fields at the top level of the witness object. |

**Test prompt changes before fitting S0.** Two array comparisons and two conflict handlers account for four misses. Try one example of each and rescore all 28 tasks. The expected gain is untested.

## Reproduction

The [server](../looplab/serve_dory.py) ran from the `46ffed1` working tree before final validation and S0 changes in `9535496`. The run used mesh `a6827ef`, [BF16 revision](../looplab/checkpoint.json) `af684721c4ab7e71eb63fb60b70146f2faae8aa5`, MLX 0.32.5 and mlx-lm 0.32.2 on a 16 GiB Apple M1 Pro. Every scored call used K4 with the full conversation and no S0. Base seed was 42. Tier 1 launched four lanes at temperature 0.65, top-p 0.9 and presence penalty 0.2. Metal served one lane at a time. Arrival order can affect which seeds finish before a win or two matching failures cancel siblings.

From the lab checkout, start the server in one terminal. Stop it with Ctrl-C after both suites.

```sh
../ouro/.venv/bin/python -B -m looplab.serve_dory --host 127.0.0.1 --port 8081
```

Run these commands separately in a second terminal. Each suite wrote its complete ignored report and returned exit code 1 for missed tasks.

```sh
mesh=../abductive-mesh
"$mesh/bin/bench" --llm-url=http://127.0.0.1:8081/v1 --model=dory-k4 \
  --suite=cross-service --max-tier=1 --max-llm-calls=40 --max-tokens=512 \
  --timeout=60m --report="$mesh/.bench-dory-cross.json"
"$mesh/bin/bench" --llm-url=http://127.0.0.1:8081/v1 --model=dory-k4 \
  --suite=core --max-tier=1 --max-llm-calls=80 --max-tokens=512 \
  --timeout=60m --report="$mesh/.bench-dory-core.json"
```

The 60-minute suite deadline allowed core to finish past the five-minute default. Wall time excludes model load. CPU tests overlapped cross-service. Peak MLX allocation was 8.768 GiB under the 11 GiB limit. Local instrumentation recorded synthetic completions by seed for diagnosis. In a separate unscored check, `--s0-path runs/sprint-03/s0.safetensors` streamed 57 text deltas to the mesh viewer (`--debug-port=8789`).
