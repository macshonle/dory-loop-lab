"""Fetch content-pinned inputs and publish atomic, offline SQLite bundles."""

import hashlib
import json
import os
import platform
import shutil
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import Request, urlopen

from ..fetch import digest
from ..ptc.sandbox import compact
from . import graph, manuals, panel, recent, tail
from .index import INDEXES, Store, connect, initialize, insert_graph, sync_docs

PINS = {**graph.PINS, **manuals.PINS, **recent.PINS, **tail.PINS}
LICENSES = Path(__file__).resolve().parents[2] / "reports" / "STORE-LICENSES.md"
FILES = ("store.sqlite", "edited.sqlite", "LICENSES.md")
DOC_KEYS = {"python": manuals.PYTHON, "cwe": manuals.CWE}


def sources(root, download=False):
    if download:
        root.mkdir(parents=True, exist_ok=True)
    for key, (url, expected, _) in PINS.items():
        target = root / key
        if download and not target.exists():
            partial = key == graph.SOURCE
            headers = {"User-Agent": "DoryLoopLab/1.0 (local research)"}
            if partial:
                headers["Range"] = f"bytes=0-{graph.PREFIX - 1}"
            with NamedTemporaryFile(dir=root, delete=False) as tmp:
                pending = Path(tmp.name)
            try:
                with (
                    urlopen(Request(url, headers=headers), timeout=90) as r,
                    pending.open("wb") as out,
                ):
                    if partial and (
                        r.status != 206
                        or not r.headers.get("Content-Range", "").startswith(
                            f"bytes 0-{graph.PREFIX - 1}/"
                        )
                    ):
                        raise ValueError("Expected pinned HTTP range")
                    shutil.copyfileobj(r, out)
                if digest(pending) != expected:
                    raise ValueError(f"Unexpected SHA-256 for {key}")
                os.replace(pending, target)
            finally:
                pending.unlink(missing_ok=True)
        if digest(target) != expected:
            raise ValueError(f"Unexpected SHA-256 for {key}")


def read_manifest(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for name in FILES:
        if digest(folder / name) != manifest["sha256"][name]:
            raise ValueError(f"Changed artifact {name}")
    return manifest


def audit(db, edited):
    for conn in (db, edited):
        if (
            conn.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
            or conn.execute("PRAGMA foreign_key_check").fetchall()
        ):
            raise ValueError("Corrupt database or missing entity")
    counts = Counter(x["split"] for x in panel.examples(db, edited))
    if counts != {"popqa_tail": 20, "post_cutoff": 24, "counterfactual": 20}:
        raise ValueError("Unexpected panel")
    tools = Store(db)
    checks = [
        tools.search_property("country"),
        tools.search_docs("json.dumps", "python"),
        tools.search_docs("context manager", "python"),
        tools.lookup_cwe("CWE-20"),
        tools.lookup_cwe("input validation"),
    ]
    if not all(checks) or checks[1][0]["title"] != "json.dumps":
        raise ValueError("Lookup regression")
    return {
        "panels": dict(counts),
        "edges": dict(db.execute("SELECT origin,count(*) FROM edge GROUP BY origin")),
        "docs": dict(
            db.execute("SELECT source,count(*) FROM document GROUP BY source")
        ),
        "entities": db.execute("SELECT count(*) FROM entity").fetchone()[0],
        "properties": db.execute("SELECT count(*) FROM property").fetchone()[0],
    }


def distill(db, *, controls_only=False):
    """Canonical published logical rows, excluding SQLite page order and FTS internals."""
    result = hashlib.sha256()
    for table, order in (
        ("entity", "qid"),
        ("property", "pid"),
        ("edge", "qid,pid,object"),
        ("document", "id"),
        ("panel", "qid,pid"),
        ("version", "source"),
    ):
        result.update(table.encode())
        where = ""
        if controls_only and table == "edge":
            where = " WHERE (qid,pid) NOT IN (SELECT qid,pid FROM panel WHERE split='counterfactual')"
        for row in db.execute(f"SELECT * FROM {table}{where} ORDER BY {order}"):
            result.update((compact(row) + "\n").encode())
    return result.hexdigest()


def check(folder):
    info = read_manifest(folder)
    if info["sources"] != json.loads(compact(PINS)):
        raise ValueError("Source pins differ")
    with (
        closing(connect(folder / FILES[0])) as db,
        closing(connect(folder / FILES[1])) as edited,
    ):
        if (
            audit(db, edited) != info["summary"]
            or distill(db) != info["logical_sha256"]
            or distill(db, controls_only=True) != distill(edited, controls_only=True)
        ):
            raise ValueError("Manifest mismatch")
    return info


def populate(db, root, refresh=None):
    if refresh is None:
        initialize(db)
        with db:
            for source, mod in (
                ("popqa_tail", tail),
                ("post_cutoff", recent),
                ("wikidata", graph),
            ):
                insert_graph(db, mod.facts(root), source)
                db.execute(
                    "INSERT INTO version VALUES(?,?)", (source, compact(mod.PINS))
                )
    docs = list(manuals.documents(root))
    changes = {}
    with db:
        for source, key in DOC_KEYS.items():
            if refresh is None or source == refresh:
                changes[source] = sync_docs(
                    db, (r for r in docs if r[1] == source), source, {key: PINS[key]}
                )
        if refresh is None:
            panel.select(db)
        for table in INDEXES:
            db.execute(
                f"INSERT INTO {table}_fts({table}_fts,rank) VALUES('integrity-check',1)"
            )
    return changes


def build(root, out, *, base=None, refresh=None):
    if out.exists():
        raise FileExistsError(out)
    if (base is None) != (refresh is None):
        raise ValueError("Refresh needs both base and source")
    sources(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as stage:
        folder = Path(stage) / "store"
        folder.mkdir()
        if base:
            old = read_manifest(base)

            def same(pins):
                return {key: v for key, v in pins.items() if key != DOC_KEYS[refresh]}

            if same(old["sources"]) != same(json.loads(compact(PINS))):
                raise ValueError("Full rebuild required for other changed sources")
            shutil.copyfile(base / FILES[0], folder / FILES[0])
        (folder / FILES[2]).write_bytes(
            LICENSES.read_bytes() + b"\n\n" + (root / "PopQA-LICENSE.txt").read_bytes()
        )
        with closing(sqlite3.connect(folder / FILES[0])) as db:
            db.execute("PRAGMA foreign_keys=ON")
            changes = populate(db, root, refresh)
            with closing(sqlite3.connect(folder / FILES[1])) as edited:
                db.backup(edited)
                edited.execute("PRAGMA foreign_keys=ON")
                with edited:
                    panel.edit(edited)
                summary = audit(db, edited)
                if distill(db, controls_only=True) != distill(
                    edited, controls_only=True
                ):
                    raise ValueError(
                        "Unexpected change outside the counterfactual split"
                    )
            logical = distill(db)
        meta = {
            "schema": "store-v1",
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "sources": PINS,
            "summary": summary,
            "logical_sha256": logical,
            "sha256": {f: digest(folder / f) for f in FILES},
            "code": {
                p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
            },
            "changes": changes,
        }
        if base:
            meta["parent"] = digest(base / "manifest.json")
        (folder / "manifest.json").write_bytes((compact(meta) + "\n").encode())
        folder.rename(out)
    return meta
