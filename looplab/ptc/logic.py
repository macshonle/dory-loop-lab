"""Bounded positive rules over inert strings. No rule text is interpreted.

For a supplied start S the fixed rules are

    reach(Y) :- dep(S,Y)
    reach(Y) :- reach(X), dep(X,Y)
    answer(Y) :- reach(X), relation(X,Y)    # binary relation
    answer(X) :- reach(X), relation(X)      # unary filter

Only nonempty paths witness reachability, including a path back to S.
"""

import re
from collections import deque


class LogicLimit(ValueError):
    """A hard work or space limit. Hosts can latch this across caught guest errors."""


def _predicate(name):
    if type(name) is not str or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,31}", name):
        raise ValueError("Expected a short predicate name")


def _atom(value):
    if (
        type(value) is not str
        or not 1 <= len(value) <= 128
        or not value.isprintable()
        or value != value.strip()
    ):
        raise ValueError("Expected a nonempty printable name of at most 128 characters")


class Logic:
    """One in-memory fact set and cumulative work budget per script.

    rows counts distinct stored facts. peak_rows includes reached nodes and
    all matched join pairs before projection, even if many share an answer.
    steps counts calls, asserted rows (duplicates too), index probes, scanned
    edges, joined pairs and returned names. Failures leave all counters and
    facts unchanged. The host limits the number of calls independently.
    """

    def __init__(self, max_rows=1024, max_steps=8192):
        if any(type(n) is not int or n <= 0 for n in (max_rows, max_steps)):
            raise ValueError("Expected positive integer limits")
        self.max_rows = max_rows
        self.max_steps = max_steps
        self.rows = self.steps = self.peak_rows = 0
        self._relations = {}

    def _check(self, rows, steps):
        if rows > self.max_rows:
            raise LogicLimit("Row limit exceeded")
        if steps > self.max_steps:
            raise LogicLimit("Step limit exceeded")

    def assert_facts(self, relation, rows):
        """Atomically insert a batch. Return the number of new distinct facts."""
        _predicate(relation)
        if type(rows) is not list or not rows:
            raise ValueError("Expected a nonempty list of rows")
        steps = self.steps + 1 + len(rows)
        self._check(len(rows), steps)
        arity, facts = self._relations.get(
            relation, (2 if relation == "dep" else None, {})
        )
        staged = {}
        added = 0
        for row in rows:
            if type(row) is not list or len(row) not in (1, 2):
                raise ValueError("Expected unary or binary rows")
            if arity is None:
                arity = len(row)
            if len(row) != arity:
                raise ValueError("Wrong predicate arity")
            for name in row:
                _atom(name)
            # Index a unary fact X as X -> X so both joins can use one lookup.
            x, y = row[0], row[-1]
            if y in facts.get(x, ()) or y in staged.get(x, ()):
                continue
            self._check(self.rows + added + 1, steps)
            staged.setdefault(x, {})[y] = None
            added += 1
        for x, targets in staged.items():
            facts.setdefault(x, {}).update(targets)
        self._relations[relation] = arity, facts
        self.rows += added
        self.peak_rows = max(self.peak_rows, self.rows)
        self.steps = steps
        return added

    def query_reach(self, start):
        """Sorted distinct nodes at positive distance, with no implicit self edge."""
        return self._solve(start, None)

    def run_rules(self, start, relation):
        """Join reachable nodes to a binary predicate, or filter by a unary one."""
        _predicate(relation)
        return self._solve(start, relation)

    def _solve(self, start, relation):
        _atom(start)
        dep = self._relations.get("dep", (2, {}))[1]
        live, steps = self.rows, self.steps + 1
        # Expand only fresh facts. S is expanded once as the initial seed,
        # but enters the result only if reached along an actual path.
        pending = deque([start])
        reached = {}
        while pending:
            targets = dep.get(pending.popleft(), ())
            steps += 1 + len(targets)
            self._check(live, steps)
            for y in targets:
                if y not in reached:
                    live += 1
                    self._check(live, steps)
                    reached[y] = None
                    if y != start:
                        pending.append(y)
        if relation is None:
            answers = reached
        else:
            index = self._relations.get(relation, (None, {}))[1]
            answers = set()
            for x in reached:
                matches = index.get(x, ())
                live += len(matches)
                steps += 1 + len(matches)
                self._check(live, steps)
                answers.update(matches)
        steps += len(answers)
        self._check(live, steps)
        result = sorted(answers)
        self.steps = steps
        self.peak_rows = max(self.peak_rows, live)
        return result
