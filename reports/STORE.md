# Mission 3 · Local evidence and controlled edits

This is a small, versioned lookup study for frozen Dory 2.0 4B. The [Psychoscript
harness](PTC.md) landed at `56446dea5bc8c0faed7bb96c24a28da1a025686c`.
The [longer S0 experiment](S0-DECAY.md) used a different task. We hold the model
fixed here to isolate what a changing local record can do.

## Evidence following

**Dory made all 20 correct switches.** In 11 of those cases, the model also
picked the original answer without a record. Changing only the supplied value
was sufficient to change those 11 answers. Every referenced record was present,
and its value appeared verbatim among the options. This is a deliberately easy
test of following evidence once supplied. It leaves model-written tool selection,
entity disambiguation, synthesis and resistance to misleading sources unmeasured.

| Five-choice task | Closed book | Original record | Wins / losses | Correct before and after edit |
|---|---:|---:|---:|---:|
| PopQA-derived tail | 6/20 | 20/20 | 14 / 0 | — |
| Post-checkpoint USGS observations | 4/24 | 24/24 | 20 / 0 | — |
| Separate tail cases reserved for edits | 11/20 | 20/20 | 9 / 0 | 20/20 |

These are small diagnostic panels. A pilot used the same scoring rule with a
colon immediately before the letter, where bare A and C can merge with the
colon in the tokenizer. A label audit also found one answer containing the
subject name. We added a newline and made the substring exclusion symmetric.
This changed one subject and some foil sets and answer orders. The pilot's
closed-book scores in table order were 8/20, 10/24 and 10/20, with all 64
original records and 20 switches correct. The pilot overlaps on 63 subjects.
Treat it as sensitivity evidence only. The differences cannot be attributed
to any one change. Neither run establishes that Dory knew a future fact.

The final 148 first-token decisions passed score completeness, winner and
question-pair checks. The local predictions SHA-256 is
`2a658c3e3322feb8d147721494516efffef3631a42d193d86f6d0293e3e8ca5f`.
The inference script SHA-256 is
`213933fd2659aac76f62bfcaa572f079e8484388190764fd116f8b6a35d063b5`.

## Reproduction

Run from the repository root. The builder uses only the Python 3.11 standard
library and SQLite with FTS5. The isolated environment has no ML dependencies.
Only `fetch` needs the network. It refuses changed bytes, including an unexpected
HTTP range. Use a fresh output directory for each build and refresh.

```sh
store() { uv run --no-project --isolated --python 3.11 python -B -m looplab.store "$@"; }
store fetch --inputs data/store-refetch
store build
store check
store build --inputs data/store-refetch --out data/store-rebuilt
cmp data/store-v1/store.sqlite data/store-rebuilt/store.sqlite
cmp data/store-v1/edited.sqlite data/store-rebuilt/edited.sqlite
cmp data/store-v1/manifest.json data/store-rebuilt/manifest.json
store refresh --base data/store-v1 --source cwe --out data/store-refresh
store check --out data/store-refresh
```

The first build used the initial verified cache in `data/store-inputs`. For a new
machine run `store fetch` with the default path first. For incremental updates,
review the new Python or CWE release and license, change its URL, digest and
version-specific parser checks in [manuals.py](../looplab/store/manuals.py), and
fetch into a new cache. Pass that directory to `refresh --inputs`. Refresh
copies the original database, removes missing IDs, upserts changed records for
one source, updates FTS within the transaction and rebuilds the edited copy.
It refuses other changed pins. Use a full build for graph or schema changes.
No weights or embedding cache need updating.

The following separate checks use the [pinned runtime](PTC.md) and the existing
Mac MLX environment respectively. Keep individual traces and predictions local.

```sh
python -B -m looplab.store.tools --verify
python -B -m looplab.store.tools
python -B -m unittest discover -s tests -v
../ouro/.venv/bin/python -B -u -m looplab.store.probe --model ../dory2/bf16 --store data/store-v1 --lock ../atlas/.metal.lock --out runs/store-probe-v1
```

The tools command without options prints the schemas. To run a local program,
use `--script runs/query.js` with an optional `--edited` for the alternate world.
Each invocation gets only the five read-only tools, no SQL or file access.
The SPARQL subset supports a bounded one-edge read. Python callers can also use
`Store.search_property`. FTS queries quote each word and use conjunctive search.
Exact Python titles and CWE identifiers bypass lexical ranking.

## Contents and licenses

- The [CC0 English Wikidata triples](https://huggingface.co/datasets/RJZ/wikidata_triple_en/tree/26c2e2d9e4597f81ad0d83c4a48284ab124a418e)
  are a convenience slice, subject to file-order bias and snapshot staleness. The
  first 16 MiB of shard 00 contain 114,622 complete records. Drop the partial
  final record and 177 property-valued edges to retain 114,445 item-to-item facts.
  [Structured Wikidata terms](https://www.wikidata.org/wiki/Wikidata:Licensing)
  apply. The prefix SHA-256 is
  `553edf75e9e3bc04dda2e25ccf7b34234ec5079e19fce2e0cc17ece2e173f29f`.
- [PopQA provenance and MIT notice](STORE-TAIL.md) cover 1,043 filtered facts
  with subject popularity from 1 through 99. Labels and edges from this snapshot
  take precedence on collisions. The selected questions probe access to known
  indexed facts. There is no independent retrieval-recall estimate over missing
  facts or claim of comparability to published open-answer PopQA scores.
- [USGS source and time audit](STORE-RECENT.md) covers 24 versioned, public-domain
  preliminary epicenter estimates. Local identifiers distinguish these from
  Wikidata assertions. The earthquakes occurred after the checkpoint existed.
  This is stronger temporal evidence than a recently edited old fact. A model
  can still guess or use information correlated with its inputs.
- [Python and MITRE notices](STORE-LICENSES.md) cover 9,158 chunks of selected
  Python 3.13.5 standard library API documentation and 984 CWE 5.0 weakness
  records. The [Python](https://docs.python.org/3.13/license.html) and
  [MITRE](https://cwe.mitre.org/about/termsofuse.html) terms are distinct.
  The taxonomy keeps 28 deprecated records with status and parent metadata.
  The parser omits attack examples. Retain the notices bundled with the index.

## Audit and latency

All 29 independent inputs verified. The original and edited indexes each occupy
22,138,880 bytes, with 72,370 entities, 803 properties and 115,512 edges.
All 64 cases resolve uniquely by display name and property label. The second build
from the fresh downloads reproduced the databases and manifest byte for byte.
The same-release CWE refresh changed zero documents and retained the logical
digest. SQLite file bytes can change on refresh or on a different SQLite version.
The builder checks foreign keys, FTS content, database consistency and equality
of every logical row outside the 20 intervention edges. Synthetic unit tests
also exercise changes, deletions, failed transactions, retries and stale edits.

| SHA-256 scope | Digest |
|---|---|
| Manifest with all input and module digests | `8f14c85e7ad0f7e1ffb263252efac8828013d9bf31d71563309a5b2b2591f195` |
| Original SQLite | `cc286e49fff2da52795cc32ad7a13825f7b75eefd244d15770410cde73995e52` |
| Edited SQLite | `dbac5563863ed7ca30e275b2370391c1988e9a89767a77bb99df22d3e6c69da7` |
| Original logical rows ordered by key | `7d6d20597b975b38f19a6c0527fde7430e7d4b124d1a29f95f4feb87cd7e2aaf` |
| Bundled notices | `2b4fe9b615a94253ee2835f9dec6c1925a2045c5ee43ac4d76a0e6701e8ded2c` |

On this Mac with CPython 3.11.18 and SQLite 3.55.0, warm local query times
in microseconds were as follows. These include Python result conversion and
exclude interpreter startup, the Psychoscript worker and model inference.

| Operation | Median µs | p95 µs |
|---|---:|---:|
| Name search → properties → triple | 164.9 | 495.1 |
| Python exact title | 11.4 | 12.1 |
| Python BM25 search | 176.3 | 184.7 |
| CWE exact ID | 7.5 | 8.0 |

<details>
<summary>Reproduce the 640 warm calls per operation</summary>

```sh
uv run --no-project --isolated --python 3.11 python -B - <<'PY'
from contextlib import closing
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns
from looplab.store import index, panel
root=Path("data/store-v1")
with closing(index.connect(root/"store.sqlite")) as db, closing(index.connect(root/"edited.sqlite")) as other:
    store=index.Store(db)
    cases=list(panel.examples(db,other))
    for name,fn in (
        ("graph",lambda x:panel.read_edge(store,x["name"],x["relation"])),
        ("symbol",lambda x:store.search_docs("json.dumps","python")),
        ("lexical",lambda x:store.search_docs("context manager","python")),
        ("CWE",lambda x:store.lookup_cwe("CWE-20"))):
        times=[]
        for row in cases*10:
            start=perf_counter_ns()
            fn(row)
            times.append((perf_counter_ns()-start)/1000)
        print(name,round(median(times),1),round(quantiles(times,n=20)[18],1))
PY
```

</details>

## Paired evidence protocol

Seed 421. Each subject appears once, with four foils from the same source and
relation. Skip ambiguous lookups, repeats, relations without four distinct
alternatives and cases where the subject or answer occurs inside the other.
The 20 PopQA-tail questions span eight properties. A separate 20 subjects from
the tail provide nine properties for the paired edits. Each letter occurs four
times as gold on each of those splits. The edits cover all 20 ordered changes
between different letters once each. The 24 time questions use the same
property and four or five correct answers per letter.

1. Two SQLite files share the same schema, entity names, properties and options.
   A transaction changes 20 edges in the second file. The original snapshot
   stays intact. All 44 other queries must return identical values.
2. A hand-written Psychoscript reference sees only a subject and property label.
   It searches entities, checks the subject's properties and reads the triple.
   It passed 64/64 in each world, or 384 graph calls. A separate two-call Python
   and CWE reference also passed. Neither the evaluation table nor arbitrary
   SQL is exposed to programs.
3. For the model test, the host executes the same lookup sequence and puts
   only the value into the prompt. The closed condition substitutes a missing
   record marker. All prompts request the current catalog answer when available.
   Five choices appear in identical order across conditions. Frozen BF16 Dory,
   K4, no S0 or training. Score each letter by summing probability mass of its
   bare and space-prefixed forms at the first answer token. Verify all ten token
   boundaries after a newline. Keep all scores in ignored local files.
4. A correct switch requires **both** the original answer before and the altered
   answer after the intervention. Also count changes away from a correct
   closed-book answer. No free-generation, open-web or script-generation score
   is implied by these checks.
