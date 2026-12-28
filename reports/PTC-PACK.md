# Sprint 04 · Verified Psychoscript training pack

**64,059 training targets and 7,068 validation targets.** All 781 target programs passed in Psychoscript 0.21.0. Two independent CPU builds with different Python hash seeds produced byte-identical training and validation files, source notices and manifest. The exported records had zero registered evaluation matches and zero train/validation overlap in seeds, subjects, source IDs, exact prompts and exact program targets.

## Pack size

| Split | Rows | Full tokens | Supervised | Retrieved | Target calls | VM runs | Max through stop | Max transcript |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 703 | 660,915 | 64,059 | 218,650 | 2,682 | 894 | 933 | 2,379 |
| valid | 78 | 74,626 | 7,068 | 24,869 | 300 | 100 | 929 | 2,383 |

Token totals exclude BOS and padding. Calls count target-turn events. VM runs include the blocked first programs and the second order for each join. Each complete build used the same checks.

| Family | Train rows | Train targets | Valid rows | Valid targets |
|---|---:|---:|---:|---:|
| entity | 64 | 8,493 | 7 | 903 |
| docs | 64 | 3,566 | 7 | 380 |
| cwe | 64 | 2,967 | 7 | 319 |
| workflow | 64 | 17,043 | 7 | 1,801 |
| reach | 128 | 6,528 | 14 | 728 |
| join | 128 | 6,912 | 14 | 770 |
| planner | 64 | 6,336 | 7 | 693 |
| pipeline | 64 | 3,748 | 7 | 411 |
| partial | 63 | 8,466 | 8 | 1,063 |

### Coverage by split

Original and renamed counts refer to API spelling. Pre and post describe
commit timing on a timeout, a second breakdown of the same workflows.
Partial stages 0, 1 and 2 start the recovery with the project, source
and manifest respectively. Their 71 recovery scripts made 214 successful
`whyBlocked` calls. The 142 owner joins passed both orders. All 8,956
declared source IDs were distinct across the two files. This count covers
world identities, graph nodes and lookup sources including distractors.
Individual transient account numbers are local to a batch.

| Condition | Train | Valid |
|---|---:|---:|
| cwe-original | 32 | 4 |
| cwe-renamed | 32 | 3 |
| docs-original | 32 | 4 |
| docs-renamed | 32 | 3 |
| entity-original | 32 | 4 |
| entity-renamed | 32 | 3 |
| join-2 | 25 | 3 |
| join-3 | 26 | 2 |
| join-4 | 26 | 3 |
| join-5 | 25 | 3 |
| join-6 | 26 | 3 |
| overdue-original | 16 | 2 |
| overdue-post | 16 | 2 |
| overdue-pre | 16 | 2 |
| overdue-renamed | 16 | 2 |
| partial-0 | 21 | 3 |
| partial-1 | 21 | 3 |
| partial-2 | 21 | 2 |
| reach-2 | 26 | 3 |
| reach-3 | 25 | 3 |
| reach-4 | 25 | 3 |
| reach-5 | 26 | 2 |
| reach-6 | 26 | 3 |
| sponsor-original | 16 | 2 |
| sponsor-post | 16 | 1 |
| sponsor-pre | 16 | 2 |
| sponsor-renamed | 16 | 1 |

### Exact token budgets

| Active targets | Last row (one-based) | Targets before that row | Targets used from that row |
|---|---:|---:|---:|
| 16,000 | 176 | 15,918 | 82 |
| 64,000 | 703 | 63,898 | 102 |

For an exact budget, retain the prefix of active positions in the last row and mask its later targets. For whole-program comparisons use the preceding complete-row totals and report the actual budget.

## How to use a row

Each JSONL row holds a full transcript, its character spans, Dory `input_ids`,
binary `loss_mask` and `retrieved_mask`, public event records and final grade.
Only the successful assistant program and its one `<|im_end|>` token (ID 11)
are supervised. A failed partial-workspace script is masked history. A retrieved
token touches a Page listing, distractor, tool observation or host result.
Tool arguments are logged as host records with zero loss. The logic question
contains supplied facts as part of the user prompt. The injected namespace
and choice bindings are host code and never become prediction targets.

Each mask element refers to the token at the same position. For teacher forcing,
prepend ID 1 and a zero mask for BOS, then use the shifted target mask. A consumer
can discard everything after the final supervised token in each example. Reset
recurrent state at every example. Preserve earlier masked context, including
blocked requests. Sum loss on active targets only. Compare arms on the same
ordered prefixes, seed, schedule and token counts. The existing fixed-window
language modeling recipe needs a mask-aware reader before training on these
records. No adapter was fitted or model quality measured in this mission.

The [encoder](../looplab/ptc/pack_masks.py) uses one tokenization of the full
string, rejects tokens crossing the supervision boundary and checks that the
selected IDs decode to exactly the program plus stop marker. Validation
reconstructs spans and both masks from each serialized row. The separate
`--check` pass checks hashes, coverage, split separation and tokenization on
disk. Full regeneration re-executes the programs.

A 1,024-token context fits every prompt through its supervised stop including
one added BOS. Some full transcripts exceed 2,048 tokens because the event log
follows the program. Cutting away those trailing receipts preserves all targets.

## Tasks and limits

Every complete round shuffles 11 entries deterministically by SHA-256.
It contains one each of the three lookup types, one workflow, two reach
tasks, two joins, one booking, one publication and one recovery. Graph tasks
appear twice because their programs are short. Stop on the first complete
row reaching 64,000 supervised tokens in training or 7,000 in validation.
Rows and token counts are reported separately because programs vary in length.

* [Lookups](../looplab/ptc/pack_store.py) use the pinned [store](STORE.md).
  A task gets an isolated SQLite view of the target and two related distractors.
  Groups share a Wikidata property, Python module or CWE parent with abstraction
  as a fallback. Every eighth complete bundle goes to validation after hash
  ordering. The original and renamed schemas use the same backend. The grader
  requires the observed entity, property and query chain, or the exact docs or
  CWE lookup, plus a correct return. One property is indexed per subject.
  This tests procedural grounding under distraction. It does not measure
  full-index ambiguity or open-world search.
* [Workflows](../looplab/ptc/pack_tasks.py) paginate invoices, check accounts,
  select the buyer or sponsor, read ticket state and handle one timeout. The
  verifier requires a fresh status read and exactly one retry after a
  pre-commit timeout, zero retries after a post-commit timeout and the exact
  final state. Both schemas appear in each split.
* The [graph generator](../looplab/ptc/pack_tasks.py) uses five disjoint paths
  with fresh identifiers at depths 2–6. Reach programs start at the specified
  root. Every join passes both result orders in fresh VMs with the
  [root evidence check](LOGIC-INVARIANT.md). A direct root rule need not fetch
  a reach list, so the two executions can have identical observations.
* [Page programs](../looplab/ptc/pack_pages.py) book newly named rooms,
  publish once or recover after a real blocked first attempt. The last task
  checks the second program's chain of `whyBlocked` calls against the returned
  producers, followed by their actions in dependency order and one commit.
  The host exposes the current page and outcome. There is no loss on the
  deliberate error. Its purpose is to teach recovery given a failure.

These are deterministic reference demonstrations. The validation examples
use fresh worlds drawn from the same templates. Hold the separate research
panels back for transfer tests. Template diversity, argument variation and
unseen phrasing still matter even with zero ID overlap.

## Exclusion audit

The [auditor](../looplab/ptc/pack_audit.py) checks the pinned store, builds
exclusion sets from the evaluation definitions and scans candidates and final
records. It checks Unicode-normalized identifiers, labels, escaped text,
segments, complete transcript strings, nested metadata and host observations.
It interprets seeds as fields and named markers. Coincidental token IDs and
unrelated integers do not identify a seed.

* Only `overdue` and `sponsor` are allowed. Reject `escalate`, `dispatch`,
  held-out rule text, prior fixture aliases, batch IDs and original PTC seeds.
* Exclude all 64 panel subjects and all answer option IDs and labels, including
  original and edited values, plus tail and recent-event IDs and USGS metadata.
  The edited database is consulted by the exclusion audit only.
* Reserve the full 900–933 interval and 1200–1208, with original slot and
  workspace references. Graph exclusions cover all 80 worlds, 2,400 symbols,
  ten panel seed values and demonstration vocabulary.
* Train seeds start at 200000 and validation seeds at 500000. The builder
  verifies the entire schedule and rejects cross-split shared seeds, subjects,
  source IDs, full prompts or program targets. Negative tests inject excluded
  records into multiple fields, inject mask errors and check boundary handling.

These checks establish zero matches for the registered identities and text.
They cannot detect every semantic paraphrase or unlisted alias.

## Reproduction

The [Mission 3 checkpoint](MAC-SPRINT-04.md) follows
`df8f4208196fa0476e70ad933e97d15ae987379a`. Use the original store-v1
build, Node 26.15.1, the locked Psychoscript 0.21.0 installation, CPython
3.11.18 and tokenizers 0.21.4. Only the Dory tokenizer file is needed from
the model folder. The commands below assume a populated offline cache and
fresh destination directories. For first-time setup, see [store build
instructions](STORE.md) and [the PTC environment](PTC.md). Keep the included
license notices with any copies. The inputs include Wikidata structured data,
Python 3.13.5 documentation and MITRE CWE extracts, with source terms in
[the notices](STORE-LICENSES.md).

```sh
npm ci --offline --ignore-scripts --no-audit --no-fund --prefix looplab/ptc
ptc_pack() {
  uv run --offline --no-project --isolated --python 3.11 --with tokenizers==0.21.4 python -B -u -m looplab.ptc.pack --model ../dory2/bf16 "$@"
}
PYTHONHASHSEED=37 ptc_pack --out data/ptc-train-v1
PYTHONHASHSEED=991 ptc_pack --out data/ptc-rebuilt-v1
for name in LICENSES.md manifest.json train.jsonl valid.jsonl; do
  cmp "data/ptc-train-v1/$name" "data/ptc-rebuilt-v1/$name"
done
ptc_pack --out data/ptc-train-v1 --check
python -B -m unittest discover -s tests -v
```

All 253 CPU tests passed with six optional Metal skips. An independent token check re-encoded each isolated program plus stop marker, compared it to the active ID slice and confirmed zero loss on every retrieved token.

## File hashes

| File | SHA-256 |
|---|---|
| `LICENSES.md` | `5edc3e10648da6661001bcbf5f8cd206e192cb89d2cb1df865d9e5aa1d1803f8` |
| `manifest.json` | `c13ecded56c6843e314a9f8c06bceac88e1463611d692c96d21acf26384b649d` |
| `train.jsonl` | `7c0c2cf8f93e29df98d55d3eb9bcc9cf637d1582aaec028f8c43187544707445` |
| `valid.jsonl` | `fe610ebc8403615b0c11202c4204286413d37c5e9346d5d61324617515b6c6f4` |

<details>
<summary>Complete aggregate manifest</summary>

The on-disk manifest uses UTF-8, sorted keys, compact separators and one trailing LF. The same values are expanded here for review.

```json
{
  "excluded": {
    "hateoas_seeds": {
      "count": 43,
      "sha256": "aba01c50a2403df1838cb63cbcdbae7dcdd1563688e8ffaf4dfece004474ef1f"
    },
    "logic_demo": {
      "count": 4,
      "sha256": "7a40cfa37274fae208aa3fb3c1b5679e05b70c153e9c3626ac8a6622ff2a51c9"
    },
    "logic_seeds": {
      "count": 10,
      "sha256": "47538d1023947674faffb92a905429bc9deaa0890f0549d4c1bed1d1a33f9026"
    },
    "logic_words": {
      "count": 2400,
      "sha256": "999f4a044c8dc1200b4fb6413e6d6f1885c02ad3e91dc0598caf3c38d62e25b8"
    },
    "logic_worlds": {
      "count": 80,
      "sha256": "e17149788893e16536c93267a15df07656202b5945688bae8b2a3997a0ed7d33"
    },
    "lookup_worlds": {
      "count": 336,
      "sha256": "2ed35ef6f8dd8b639241275674effca7e67e8f7adf448bea17dc3e90b8b16174"
    },
    "option_labels": {
      "count": 188,
      "sha256": "7ebf081c5889b87ad5caaef066b251613b2dbf8b505ef65863039748d7fce1b1"
    },
    "options": {
      "count": 188,
      "sha256": "f933ebb155534c270352d316f414c9edb03b4132acb186158808788ee481bace"
    },
    "pipeline_refs": {
      "count": 258,
      "sha256": "8a107e035e2b0e08083b97b54720d7fc0efa7481dd2306b7b33c6c6b0804cc4e"
    },
    "planner_slots": {
      "count": 612,
      "sha256": "69601af99eb06bccfe7c8bbe0c3005a35c7d3e6bcab00d88509dcdd6f5648009"
    },
    "ptc_aliases": {
      "count": 112,
      "sha256": "e099402835d4ee5aae5ebc27b77c24f176415b1d2222dcd1c192634ab6900a87"
    },
    "ptc_seeds": {
      "count": 8,
      "sha256": "424d0c4b597c58c5f73d471af15d2f941ee3f34519a4c7ac5761e2afa8639aee"
    },
    "reserved_qids": {
      "count": 1652,
      "sha256": "b07f9b22583f1597f546958cf96bb898af51c9dc73f6a49420ce8aa346ac8c00"
    },
    "subject_labels": {
      "count": 64,
      "sha256": "d86a0c25d0c3b4af2ac4040156403161f977f79fd6561b67a29a5110e1c16f7f"
    },
    "subjects": {
      "count": 64,
      "sha256": "a6e0633d45941b52ac4d264845cff4683eccf1f929fa8bb9db922cd4241bcef5"
    },
    "templates": {
      "count": 5,
      "sha256": "a90f90d8c17007569f7277d1dc4a2c7e1e59b71bcdb299f4be7b9a8eaa037316"
    },
    "usgs": {
      "count": 145,
      "sha256": "58a75f7339c58044139a46a3be4bb582d8c9d05bebaa6d54a6f9b10193a6d971"
    },
    "workflow_batches": {
      "count": 4,
      "sha256": "dcd637da4380ea29afec241d1206157c9248e9a5e1563e65d85dfca4622776a0"
    },
    "workflow_rules": {
      "count": 5,
      "sha256": "a5967136ffd3c7caaccef374ad3cce53add6b35db7123738a54d679d3274c0eb"
    },
    "workflow_vm_seeds": {
      "count": 4,
      "sha256": "720732ce8552ec165b50b2c9d056dd90a12e3c56ba22bd022c60fd5aabc582eb"
    }
  },
  "licenses_sha256": "5edc3e10648da6661001bcbf5f8cd206e192cb89d2cb1df865d9e5aa1d1803f8",
  "overlap": {
    "prompts": 0,
    "seeds": 0,
    "sources": 0,
    "subjects": 0,
    "targets": 0
  },
  "psychoscript": "0.21.0",
  "schema": "ptc-train-v1",
  "source_sha256": "10bd995638fea8919f9ff83ddbf54aa67a4af8afe954ca96037822dff7bac6ea",
  "splits": {
    "train": {
      "breakdown": {
        "cwe-original": 32,
        "cwe-renamed": 32,
        "docs-original": 32,
        "docs-renamed": 32,
        "entity-original": 32,
        "entity-renamed": 32,
        "join-2": 25,
        "join-3": 26,
        "join-4": 26,
        "join-5": 25,
        "join-6": 26,
        "overdue-original": 16,
        "overdue-post": 16,
        "overdue-pre": 16,
        "overdue-renamed": 16,
        "partial-0": 21,
        "partial-1": 21,
        "partial-2": 21,
        "reach-2": 26,
        "reach-3": 25,
        "reach-4": 25,
        "reach-5": 26,
        "reach-6": 26,
        "sponsor-original": 16,
        "sponsor-post": 16,
        "sponsor-pre": 16,
        "sponsor-renamed": 16
      },
      "calls": 2682,
      "families": {
        "cwe": {
          "calls": 64,
          "retrieved": 11782,
          "rows": 64,
          "supervised": 2967,
          "tokens": 44732,
          "vm_runs": 64
        },
        "docs": {
          "calls": 64,
          "retrieved": 20737,
          "rows": 64,
          "supervised": 3566,
          "tokens": 54753,
          "vm_runs": 64
        },
        "entity": {
          "calls": 192,
          "retrieved": 10146,
          "rows": 64,
          "supervised": 8493,
          "tokens": 53543,
          "vm_runs": 64
        },
        "join": {
          "calls": 128,
          "retrieved": 3456,
          "rows": 128,
          "supervised": 6912,
          "tokens": 94544,
          "vm_runs": 256
        },
        "partial": {
          "calls": 378,
          "retrieved": 52239,
          "rows": 63,
          "supervised": 8466,
          "tokens": 79780,
          "vm_runs": 126
        },
        "pipeline": {
          "calls": 256,
          "retrieved": 21361,
          "rows": 64,
          "supervised": 3748,
          "tokens": 38356,
          "vm_runs": 64
        },
        "planner": {
          "calls": 384,
          "retrieved": 55996,
          "rows": 64,
          "supervised": 6336,
          "tokens": 93674,
          "vm_runs": 64
        },
        "reach": {
          "calls": 128,
          "retrieved": 6536,
          "rows": 128,
          "supervised": 6528,
          "tokens": 85080,
          "vm_runs": 128
        },
        "workflow": {
          "calls": 1088,
          "retrieved": 36397,
          "rows": 64,
          "supervised": 17043,
          "tokens": 116453,
          "vm_runs": 64
        }
      },
      "max_length": 2379,
      "max_target_end": 933,
      "prefixes": {
        "16000": {
          "complete_rows_tokens": 15918,
          "row": 176,
          "targets_in_last": 82
        },
        "64000": {
          "complete_rows_tokens": 63898,
          "row": 703,
          "targets_in_last": 102
        }
      },
      "retrieved": 218650,
      "rows": 703,
      "sha256": "7c0c2cf8f93e29df98d55d3eb9bcc9cf637d1582aaec028f8c43187544707445",
      "supervised": 64059,
      "tokens": 660915,
      "unique": {
        "prompts": 703,
        "seeds": 703,
        "sources": 8073,
        "subjects": 703,
        "targets": 703
      },
      "vm_runs": 894
    },
    "valid": {
      "breakdown": {
        "cwe-original": 4,
        "cwe-renamed": 3,
        "docs-original": 4,
        "docs-renamed": 3,
        "entity-original": 4,
        "entity-renamed": 3,
        "join-2": 3,
        "join-3": 2,
        "join-4": 3,
        "join-5": 3,
        "join-6": 3,
        "overdue-original": 2,
        "overdue-post": 2,
        "overdue-pre": 2,
        "overdue-renamed": 2,
        "partial-0": 3,
        "partial-1": 3,
        "partial-2": 2,
        "reach-2": 3,
        "reach-3": 3,
        "reach-4": 3,
        "reach-5": 2,
        "reach-6": 3,
        "sponsor-original": 2,
        "sponsor-post": 1,
        "sponsor-pre": 2,
        "sponsor-renamed": 1
      },
      "calls": 300,
      "families": {
        "cwe": {
          "calls": 7,
          "retrieved": 1234,
          "rows": 7,
          "supervised": 319,
          "tokens": 4771,
          "vm_runs": 7
        },
        "docs": {
          "calls": 7,
          "retrieved": 2379,
          "rows": 7,
          "supervised": 380,
          "tokens": 5990,
          "vm_runs": 7
        },
        "entity": {
          "calls": 21,
          "retrieved": 1077,
          "rows": 7,
          "supervised": 903,
          "tokens": 5708,
          "vm_runs": 7
        },
        "join": {
          "calls": 14,
          "retrieved": 392,
          "rows": 14,
          "supervised": 770,
          "tokens": 11248,
          "vm_runs": 28
        },
        "partial": {
          "calls": 50,
          "retrieved": 6628,
          "rows": 8,
          "supervised": 1063,
          "tokens": 10143,
          "vm_runs": 16
        },
        "pipeline": {
          "calls": 28,
          "retrieved": 2338,
          "rows": 7,
          "supervised": 411,
          "tokens": 4198,
          "vm_runs": 7
        },
        "planner": {
          "calls": 42,
          "retrieved": 6158,
          "rows": 7,
          "supervised": 693,
          "tokens": 10313,
          "vm_runs": 7
        },
        "reach": {
          "calls": 14,
          "retrieved": 761,
          "rows": 14,
          "supervised": 728,
          "tokens": 9925,
          "vm_runs": 14
        },
        "workflow": {
          "calls": 117,
          "retrieved": 3902,
          "rows": 7,
          "supervised": 1801,
          "tokens": 12330,
          "vm_runs": 7
        }
      },
      "max_length": 2383,
      "max_target_end": 929,
      "prefixes": {},
      "retrieved": 24869,
      "rows": 78,
      "sha256": "fe610ebc8403615b0c11202c4204286413d37c5e9346d5d61324617515b6c6f4",
      "supervised": 7068,
      "tokens": 74626,
      "unique": {
        "prompts": 78,
        "seeds": 78,
        "sources": 883,
        "subjects": 78,
        "targets": 78
      },
      "vm_runs": 100
    }
  },
  "store_manifest_sha256": "8f14c85e7ad0f7e1ffb263252efac8828013d9bf31d71563309a5b2b2591f195",
  "tokenizer_sha256": "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
  "tokenizers": "0.21.4"
}
```

</details>
