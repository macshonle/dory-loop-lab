# Psychoscript programmatic tool calling · fixture verification

Mission 2 follows the [S0 check](S0-DECAY.md) at `cfdf70584caafda1d3d2863a32714c4f8c56b7b3`.
These measurements concern executable reference programs, negative controls and the grader.
Dory supplied a tokenizer only. No model was trained or graded on writing these programs.

## Reproduce offline

Use Python 3.11 with the project dependencies, Node 26.15.1 and npm 11.21.3 as tested.
Populate npm's cache once by omitting `--offline` if needed. Use fresh output directories.

```sh
npm ci --offline --ignore-scripts --no-audit --no-fund --prefix looplab/ptc
python -B -m unittest discover -s tests -p 'test_ptc*.py' -v
python -B -m looplab.ptc case --family workflow --split heldout --template dispatch --seed 10421 --renamed
python -B -m looplab.ptc case --family workflow --split heldout --template dispatch --seed 10421 --renamed --reference
for d in ptc-v1 ptc-rebuilt; do
  python -B -u -m looplab.ptc verify --model ../dory2/bf16 --out runs/$d --seeds 4
done
cmp runs/ptc-v1/train.jsonl runs/ptc-rebuilt/train.jsonl
cmp runs/ptc-v1/manifest.json runs/ptc-rebuilt/manifest.json
```

Use `--script runs/candidate.js` in place of `--reference` for a candidate. Keep references,
scores, hidden state and grader code outside the policy context. Held-out here means a different
task graph and seed range. Source is public so this cannot certify unseen tasks for an external system.

## Runtime and grading

- [Psychoscript 0.21.0](https://github.com/anomalyco/psychoscript/tree/430022e57b26604c9ea329e3c05abd0f8b3e83ba)
  and Acorn 8.16.0 are MIT licensed. npm verifies both integrity pins in the lock.
  Psychoscript tarball SHA-256 `1bba243674a3e3cabeb80c50d18c881bd4bfd692d2e29eec5a7e27dd42edc4c6`.
  Lock SHA-256 `f15680becf7b27d15b7158fe73f93745e9ce9393cd162351f6e640a32b5918e2`.
- A fresh restricted Node process per attempt exposes only fixture callbacks over bounded JSON lines.
  Defaults are 1,000 ms, 16,384 output bytes and 48 calls. Python adds a watchdog.
  A 128 MiB V8 old-space limit is not a hard resident memory bound. Use trusted local callbacks
  and a separate OS sandbox for hostile workloads. No real writes or external services are wired in.
- Independent seeded draws replace `Math.random` and `crypto.randomUUID`. The UTC clock is fixed
  at 1700000000000 ms. `Date()` and `new Date()` share a facade in this interpreter. Use
  `Date.now()` or `.toISOString()`. Held-out tool errors lose suggestions before guest catch
  handlers run. Training hints are opt-in.
- Knowledge tasks compose `search_entity(name)`, `list_properties(qid)`, a bounded
  `query_sparql(query)` subset, `search_docs(query, source)` and `lookup_cwe(id_or_keyword)`.
  These small synthetic worlds include two distractors. Train on single lookups and linking,
  hold out two hops and joins. Randomized names and arguments are rendered in the tool docs.
- The workflow tasks require pagination, account checks and non-idempotent ticket creation.
  Training uses overdue and sponsor, held-out uses escalate and dispatch. Adjacent seed pairs
  agree on public state and random draws. A write times out before commit in one world and
  after commit in the other. The agent must check status before a retry. Following
  [ToolSandbox](https://arxiv.org/abs/2408.04682), the grader checks state and the history of
  reads and writes. Blind retries and forbidden writes fail even if later state looks right.
  There are just two pages and one injected timeout per case.

## Reference results

Seeds 420–423 and 10420–10423. Each row reports one naming condition. Both original
and randomized schemas gave the same totals, so each row occurs twice.

| Family | Split | Pass | Calls | Writes attempted | Commits | Safe retries |
|---|---|---:|---:|---:|---:|---:|
| Knowledge | Train | 16/16 | 24 | — | — | — |
| Knowledge | Held-out | 12/12 | 56 | — | — | — |
| Workflow | Train | 8/8 | 136 | 24 | 20 | 4 |
| Workflow | Held-out | 8/8 | 164 | 22 | 18 | 4 |

All 88 references passed. All 88 programs returning null executed and failed grading.
Tests also inject actual forbidden writes and blind retries. Renaming pairs share semantics
and timeout pairs share inputs, so these are checks of coverage, not 88 independent trials.

Only original-name training programs enter the local trace file. The policy produces one
script before host observations. The host executes the script and records receipts and reward.
Following [Search-R1](https://arxiv.org/abs/2503.09516), token-aligned `retrieved_mask`
marks distractor chunks and observations. `loss_mask` selects only code and its end marker.
Shift this mask with the target IDs for causal training. Calls, results and prompts receive
zero loss. A token straddling the supervision boundary is excluded. This supports program
imitation and rollout scoring. It does not supply separate post-retrieval prose targets.
The distractor idea follows [RAFT](https://arxiv.org/abs/2403.10131).
The sprint's [2505.01307](https://arxiv.org/abs/2505.01307) describes DRAFT.

Both rebuilds were byte-identical. There were 24 training records, 23,140 tokens,
7,368 retrieved and 2,584 supervised. The full CPU suite (`python -B -m unittest
discover -s tests -v`) passed 134 tests with six Metal skips.

| Artifact | SHA-256 |
|---|---|
| Dory tokenizer | `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7` |
| Training JSONL | `51cd432ce7831358c1fdb752759505105cb7a461695623b7f24ce8a7502f88fa` |
| Manifest with code hashes | `819c6b30dda8c98ae464274eb453705f5696a106721abbf221015e28507c1604` |
