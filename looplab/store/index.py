"""SQLite storage, FTS5 and an allowlisted read-only Psychoscript interface."""

import json
import re
import sqlite3

from ..ptc.lookups import SPECS, parse_select
from ..ptc.sandbox import compact
from ..ptc.workflows import interface

SCHEMA = """
CREATE TABLE entity(qid TEXT PRIMARY KEY,label TEXT NOT NULL,origin TEXT NOT NULL);
CREATE TABLE property(pid TEXT PRIMARY KEY,label TEXT NOT NULL);
CREATE TABLE edge(
    qid TEXT REFERENCES entity, pid TEXT REFERENCES property,
    object TEXT REFERENCES entity, origin TEXT NOT NULL, meta TEXT NOT NULL,
    PRIMARY KEY(qid,pid,object)
) WITHOUT ROWID;
CREATE TABLE document(
    id TEXT PRIMARY KEY, source TEXT NOT NULL, title TEXT NOT NULL,
    body TEXT NOT NULL, meta TEXT NOT NULL
);
CREATE INDEX by_title ON document(source,title COLLATE NOCASE);
CREATE TABLE version(source TEXT PRIMARY KEY, provenance TEXT NOT NULL);
CREATE TABLE panel(
    split TEXT, qid TEXT REFERENCES entity, pid TEXT REFERENCES property,
    options TEXT NOT NULL, gold TEXT NOT NULL, edited TEXT,
    PRIMARY KEY(qid,pid)
) WITHOUT ROWID;
"""
# Each index uses external content. Keep edits and FTS changes in the same transaction.
INDEXES = {"entity": "label", "property": "label", "document": "title,body"}
STORE_SPECS = {
    **SPECS,
    "search_docs": (
        ["query", "source"],
        "Search Python signatures and text ('python') or defensive taxonomy ('cwe') by {query} and {source}. Returns id, source, title, text and metadata.",
        True,
    ),
    "lookup_cwe": (
        ["id_or_keyword"],
        "Find a CWE catalog entry by {id_or_keyword}, returning id, name and description.",
        True,
    ),
    "query_sparql": (
        ["query"],
        SPECS["query_sparql"][1] + " Each value is an entity ID, also with its label.",
        True,
    ),
}
TOOLS = interface(STORE_SPECS, 0, False)[0]


def connect(path, *, writable=False):
    uri = path.resolve().as_uri() + ("?mode=rw" if writable else "?mode=ro")
    db = sqlite3.connect(uri, uri=True)
    db.execute("PRAGMA foreign_keys=ON")
    if not writable:
        db.execute("PRAGMA query_only=ON")
    return db


def initialize(db):
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    for table, fields in INDEXES.items():
        vals = ",".join("new." + v for v in fields.split(","))
        old = vals.replace("new.", "old.")
        add = f"INSERT INTO {table}_fts(rowid,{fields}) VALUES(new.rowid,{vals});"
        delete = f"INSERT INTO {table}_fts({table}_fts,rowid,{fields}) VALUES('delete',old.rowid,{old});"
        db.executescript(f"""
        CREATE VIRTUAL TABLE {table}_fts USING fts5({fields}, content='{table}',tokenize='unicode61 remove_diacritics 2');
        CREATE TRIGGER {table}_ai AFTER INSERT ON {table} BEGIN {add} END;
        CREATE TRIGGER {table}_ad AFTER DELETE ON {table} BEGIN {delete} END;
        CREATE TRIGGER {table}_au AFTER UPDATE ON {table} BEGIN {delete} {add} END;
        """)


def check_id(code, kind):
    if not isinstance(code, str) or not re.fullmatch(kind + r"[1-9][0-9]{0,11}", code):
        raise ValueError("Invalid identifier")
    return code


def insert_graph(db, rows, origin):
    nodes, relations, triples = {}, {}, {}
    for q, s, p, r, o, t, meta in rows:
        check_id(q, "Q")
        check_id(p, "P")
        check_id(o, "Q")
        if not all(isinstance(v, str) and v.strip() for v in (s, r, t)):
            raise ValueError("Missing label")
        nodes.setdefault(q, s)
        nodes.setdefault(o, t)
        relations.setdefault(p, r)
        triples.setdefault((q, p, o), compact(meta))
    db.executemany(
        "INSERT OR IGNORE INTO entity VALUES(?,?,?)",
        ((q, s, origin) for q, s in nodes.items()),
    )
    db.executemany("INSERT OR IGNORE INTO property VALUES(?,?)", relations.items())
    db.executemany(
        "INSERT OR IGNORE INTO edge VALUES(?,?,?,?,?)",
        ((*key, origin, meta) for key, meta in triples.items()),
    )


def sync_docs(db, rows, source, provenance):
    """Apply a complete source snapshot, updating only changed rows. Caller owns transaction."""
    if source not in ("python", "cwe"):
        raise ValueError("Unknown source")
    # Python sqlite3 starts an implicit transaction for DML but not for DDL.
    # Include the temp table in rollback even if the first row fails validation.
    if not db.in_transaction:
        db.execute("BEGIN")
    db.execute(
        "CREATE TEMP TABLE incoming(id TEXT PRIMARY KEY,source TEXT,title TEXT,body TEXT,meta TEXT)"
    )

    def unpack():
        for key, kind, title, body, meta in rows:
            if kind != source or not all((key, title, body)):
                raise ValueError("Wrong or incomplete document")
            yield key, kind, title, body, compact(meta)

    db.executemany("INSERT INTO incoming VALUES(?,?,?,?,?)", unpack())
    if (
        not db.execute("SELECT 1 FROM incoming").fetchone()
        or db.execute(
            "SELECT 1 FROM incoming JOIN document USING(id) WHERE document.source<>?",
            (source,),
        ).fetchone()
    ):
        raise ValueError("Empty snapshot or ID collision across sources")
    removed = db.execute(
        "DELETE FROM document WHERE source=? AND id NOT IN (SELECT id FROM incoming)",
        (source,),
    ).rowcount
    updated = db.execute("""
    INSERT INTO document SELECT * FROM incoming WHERE true
    ON CONFLICT(id) DO UPDATE SET title=excluded.title,body=excluded.body,meta=excluded.meta
    WHERE (title,body,meta) IS NOT (excluded.title,excluded.body,excluded.meta)
    """).rowcount
    db.execute("DROP TABLE incoming")
    db.execute(
        "INSERT OR REPLACE INTO version VALUES(?,?)", (source, compact(provenance))
    )
    return {"removed": removed, "upserted": updated}


def term(text):
    if not isinstance(text, str) or not 0 < len(text) <= 256 or not text.strip():
        raise ValueError("Expected nonempty query of at most 256 characters")
    return text.strip()


def match(text):
    tokens = re.findall(r"[^\W_]+", term(text))
    if not tokens or len(tokens) > 24:
        raise ValueError("Expected 1–24 search words")
    return " AND ".join(f'"{t}"' for t in tokens)


class Store:
    tools = TOOLS

    def __init__(self, db):
        self.db = db

    def call(self, name, kwargs):
        if name not in STORE_SPECS or set(kwargs) != set(STORE_SPECS[name][0]):
            raise ValueError("Unknown tool or arguments")
        return getattr(self, name)(**kwargs)

    def search_entity(self, name):
        hits = self.db.execute(
            """SELECT qid,e.label,origin FROM entity_fts f JOIN entity e ON e.rowid=f.rowid
            WHERE entity_fts MATCH ? ORDER BY e.label=? COLLATE NOCASE DESC,rank,qid LIMIT 8""",
            (match(name), term(name)),
        )
        return [{"qid": q, "label": s, "description": origin} for q, s, origin in hits]

    def search_property(self, name):
        hits = self.db.execute(
            """SELECT pid,p.label FROM property_fts f JOIN property p ON p.rowid=f.rowid
            WHERE property_fts MATCH ? ORDER BY p.label=? COLLATE NOCASE DESC,rank,pid LIMIT 8""",
            (match(name), term(name)),
        )
        return [{"pid": p, "label": s} for p, s in hits]

    def list_properties(self, qid):
        return [
            {"pid": p, "label": s}
            for p, s in self.db.execute(
                """SELECT DISTINCT pid,label FROM edge JOIN property USING(pid)
               WHERE qid=? ORDER BY pid""",
                (check_id(qid, "Q"),),
            )
        ]

    def query_sparql(self, query):
        q, p, limit = parse_select(query)
        rows = self.db.execute(
            """SELECT object,label FROM edge JOIN entity ON object=entity.qid
            WHERE edge.qid=? AND pid=? ORDER BY object LIMIT ?""",
            (q, p, limit),
        )
        return [{"value": o, "label": t} for o, t in rows]

    def search_docs(self, query, source):
        if source not in ("python", "cwe"):
            raise ValueError("Expected python or cwe")
        query = term(query)
        exact = list(
            self.db.execute(
                """SELECT id,title,body,meta FROM document
            WHERE source=? AND title=? COLLATE NOCASE ORDER BY id LIMIT 5""",
                (source, query),
            )
        )
        hits = exact or self.db.execute(
            """SELECT id,d.title,d.body,meta FROM document_fts f
            JOIN document d ON d.rowid=f.rowid WHERE document_fts MATCH ? AND source=?
            ORDER BY bm25(document_fts,8,1),id LIMIT 5""",
            (match(query), source),
        )
        return [
            {
                "id": key,
                "source": source,
                "title": title,
                "text": body,
                "metadata": json.loads(meta),
            }
            for key, title, body, meta in hits
        ]

    def lookup_cwe(self, id_or_keyword):
        name = term(id_or_keyword)
        number = re.fullmatch(r"(?:CWE[- ]?)?([0-9]+)", name, re.IGNORECASE)
        if number:
            return [
                {"id": i, "name": title, "description": body}
                for i, title, body in self.db.execute(
                    "SELECT id,title,body FROM document WHERE source='cwe' AND id=?",
                    ("CWE-" + str(int(number[1])),),
                )
            ]
        return [
            {"id": r["id"], "name": r["title"], "description": r["text"]}
            for r in self.search_docs(name, "cwe")
        ]
