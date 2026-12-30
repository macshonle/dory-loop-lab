"""Real Wikidata edges from the PopQA release. See reports/STORE-TAIL.md."""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

SOURCE = "popQA.tsv"
NOTICE = "PopQA-LICENSE.txt"
PINS = {
    SOURCE: (
        "https://huggingface.co/datasets/akariasai/PopQA/resolve/098765c79ea10a2cb19c828324e33281b8336ec0/test.tsv",
        "9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b",
        "MIT AND CC0-1.0",
    ),
    NOTICE: (
        "https://raw.githubusercontent.com/AlexTMallen/adaptive-retrieval/8172ab04794a1651488207c230286b0b3786d736/LICENSE",
        "92a1c4bb54806bcd80795775b9c7e1ce888b90a7205e7a54dc8a10a7cec8cb4c",
        "MIT",
    ),
}

# PopQA's *_id fields index a local database. Use the two entity URIs and
# match the 16 published relation labels to Wikidata properties instead.
PROPERTIES = {
    "occupation": "P106",
    "place of birth": "P19",
    "genre": "P136",
    "father": "P22",
    "country": "P17",
    "producer": "P162",
    "director": "P57",
    "capital of": "P1376",
    "screenwriter": "P58",
    "composer": "P86",
    "color": "P462",
    "religion": "P140",
    "sport": "P641",
    "author": "P50",
    "mother": "P25",
    "capital": "P36",
}


def _qid(uri):
    match = re.fullmatch(r"https?://www\.wikidata\.org/entity/(Q[1-9][0-9]{0,11})", uri)
    if not match:
        raise ValueError(f"Expected a Wikidata item URI, got {uri!r}")
    return match[1]


def _key(label):
    return " ".join(label.casefold().split())


def _aliases(text):
    items = json.loads(text)
    if not isinstance(items, list) or not all(isinstance(s, str) for s in items):
        raise ValueError("Expected a JSON array of strings")
    return {_key(s) for s in items}


def facts(root: Path):
    """Yield single-object (subject, property) lookups at 0 < s_pop < 100."""
    entities = defaultdict(set)
    objects = defaultdict(set)
    candidates = []
    with (root / SOURCE).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            q, o = _qid(row["s_uri"]), _qid(row["o_uri"])
            s, t = row["subj"].strip(), row["obj"].strip()
            relation = row["prop"]
            if relation not in PROPERTIES:
                raise ValueError(f"Unknown PopQA relation {relation!r}")
            p = PROPERTIES[relation]
            # Detect collisions across the whole release, including popular
            # entities and items found only on the object side of a triple.
            entities[_key(s)].add(q)
            entities[_key(t)].add(o)
            objects[q, p].add(o)
            pop = int(row["s_pop"])
            if not (s and t and 0 < pop < 100):
                continue
            if _aliases(row["possible_answers"]) != {_key(t)} | _aliases(
                row["o_aliases"]
            ):
                continue
            meta = {"split": "popqa_tail", "s_pop": pop, "popqa_id": int(row["id"])}
            candidates.append((q, s, p, relation, o, t, meta))

    seen = set()
    for fact in candidates:
        q, s, p, _, _, t, _ = fact
        if (q, p) in seen or len(objects[q, p]) != 1:
            continue
        if len(entities[_key(s)]) == len(entities[_key(t)]) == 1:
            seen.add((q, p))
            yield fact
