"""Grade a fresh autonomous attempt on one prevalidated store.panel example."""

from ..ptc.lookups import parse_select
from .index import Store


def prompt(name, relation):
    return f"What is the {relation} of {name}? Return only the exact label."


class StoreTask:
    """Use only observed results to link IDs. Never give grader feedback to the VM.

    The caller supplies an unambiguous panel row and its label in the current
    store. The trace shows which evidence the program received. It cannot
    establish how the program computed its return value.
    """

    tools = Store.tools

    def __init__(self, db, name, relation, expected_label):
        self.prompt = prompt(name, relation)
        self._store = Store(db)
        self._name = name
        self._relation = relation
        self._expected = expected_label
        self._entities = {}
        self._properties = {}
        self._lookup = False
        self._violations = set()

    def _linked(self, code, observed, target, field):
        if code not in observed:
            self._violations.add("unseen_" + field)
        elif observed[code] != target:
            self._violations.add("wrong_" + field)
        else:
            return True
        return False

    def call(self, name, kwargs):
        try:
            rows = self._store.call(name, kwargs)
        except (KeyError, ValueError, TypeError):
            self._violations.add("invalid_request")
            raise

        if name == "search_entity":
            self._entities.update((r["qid"], r["label"]) for r in rows)
        elif name == "list_properties":
            if self._linked(kwargs["qid"], self._entities, self._name, "qid"):
                self._properties.update((r["pid"], r["label"]) for r in rows)
        elif name == "query_sparql":
            qid, pid, _ = parse_select(kwargs["query"])
            subject = self._linked(qid, self._entities, self._name, "qid")
            relation = self._linked(pid, self._properties, self._relation, "pid")
            if (
                subject
                and relation
                and len(rows) == 1
                and rows[0]["label"] == self._expected
            ):
                self._lookup = True
        return rows

    def score(self, value):
        answer = isinstance(value, str) and value == self._expected
        milestones = {
            "entity": self._name in self._entities.values(),
            "property": self._relation in self._properties.values(),
            "lookup": self._lookup,
            "answer": answer,
        }
        grounded = self._lookup and not self._violations
        return {
            "passed": grounded and answer,
            "milestones": milestones,
            "minefields": sorted(self._violations),
            "grounded": grounded,
            "answer_correct": answer,
        }

    grade = score
