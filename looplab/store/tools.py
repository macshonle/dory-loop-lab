"""Bridge the read-only SQLite index to a fresh Psychoscript attempt."""

import argparse
from collections import Counter
from contextlib import closing
from pathlib import Path

from ..ptc.sandbox import compact, execute
from .build import FILES, read_manifest
from .index import TOOLS, Store, connect
from .panel import examples


def attempt(db, code):
    return execute(code, TOOLS, Store(db).call, seed=421, split="heldout")


def reference(name, relation):
    # Only public labels enter the program. No options, QIDs, PIDs or hidden answer.
    return (
        """
const subject = """
        + compact(name)
        + """;
const property = """
        + compact(relation)
        + """;
const nodes = (await search_entity({name: subject})).filter(n => n.label === subject);
if (nodes.length !== 1) return null;
const qid = nodes[0].qid;
const properties = (await list_properties({qid})).filter(p => p.label === property);
if (properties.length !== 1) return null;
const query = "SELECT ?value WHERE { wd:" + qid + " wdt:" + properties[0].pid + " ?value . } LIMIT 2";
const hits = await query_sparql({query});
return hits.length === 1 ? hits[0].label : null;
"""
    )


def verify(db, alternate):
    counts = Counter()
    for case in examples(db, alternate):
        code = reference(case["name"], case["relation"])
        for mode, conn in (("original", db), ("edited", alternate)):
            result = attempt(conn, code)
            if (
                not result["ok"]
                or result["value"] != case[mode + "_text"]
                or len(result["events"]) != 3
            ):
                raise ValueError("Lookup reference failed")
            counts[case["split"] + "/" + mode] += 1
    result = attempt(
        db,
        """
const docs = await search_docs({source:"python",query:"json.dumps"});
const rules = await lookup_cwe({id_or_keyword:"CWE-20"});
return [docs[0].title, rules[0].id];
""",
    )
    if not result["ok"] or result["value"] != ["json.dumps", "CWE-20"]:
        raise ValueError("Manual reference failed")
    counts["manual"] = 1
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=Path("data/store-v1"))
    parser.add_argument("--edited", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--script", type=Path)
    args = parser.parse_args()
    if not (args.script or args.verify):
        print(compact(TOOLS))
        return
    read_manifest(args.store)
    with (
        closing(connect(args.store / FILES[0])) as original,
        closing(connect(args.store / FILES[1])) as edited,
    ):
        if args.verify:
            print(compact(verify(original, edited)))
        else:
            print(
                compact(
                    attempt(
                        edited if args.edited else original,
                        args.script.read_text(encoding="utf8"),
                    )
                )
            )


if __name__ == "__main__":
    main()
