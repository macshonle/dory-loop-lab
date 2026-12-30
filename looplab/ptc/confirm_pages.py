"""A3 fixed templates, balanced fresh worlds and producer-channel ablation."""

from collections import Counter

from . import hateoas_v2 as v2
from .partial import Partial
from .pipeline import RULES, Pipeline, signature
from .planner import Planner

ARMS = ("flat", "page_no_hints", "page_with_index")


class Bare:
    """Retain page state and operation signatures. Remove advice at the host."""

    def __init__(self, seed):
        super().__init__(seed, "page")
        self.tools = [t for t in self.tools if t["name"] != "whyBlocked"]

    def _actions(self):
        return [x for x in super()._actions() if not x.startswith("whyBlocked(")]

    def call(self, name, kwargs):
        if name == "whyBlocked":
            self.illegal += 1
            raise ValueError("Invalid tool request")
        result = super().call(name, kwargs)
        if result.get("blocked"):
            return {"blocked": True}
        return result

    def page(self):
        return "\n".join(
            line
            for line in super().page().splitlines()
            if not line.startswith(("whyBlocked(", "A blocked call"))
        )


class Workspace:
    """Same neutral signatures for inactive actions on both pages."""

    def page(self):
        public = super().page().split("\nPending actions")[0]
        later = [
            signature(a)
            for a, (required, _, _) in RULES.items()
            if required not in self._refs
        ]
        return "\n".join([public, "Pending signatures", *later]) if later else public


class Fresh(Workspace, Pipeline):
    pass


class Recovery(Workspace, Partial):
    pass


class BarePlanner(Bare, Planner):
    pass


class BarePipeline(Bare, Fresh):
    pass


class BareRecovery(Bare, Recovery):
    pass


TYPES = {
    "planner": (Planner, BarePlanner),
    "pipeline": (Fresh, BarePipeline),
    "partial": (Recovery, BareRecovery),
}


def task(family, seed, arm):
    standard, bare = TYPES[family]
    if arm == ARMS[1]:
        return bare(seed)
    if arm not in ARMS:
        raise ValueError("Unknown interface")
    return standard(seed, "flat" if arm == ARMS[0] else "page")


def render(world, arm, prior=None):
    return v2.prompt(world, "flat" if arm == ARMS[0] else "page", prior)


def seeds():
    # First two of each public goal, then the earliest two remaining seeds
    # with distinct goals. No model outputs or execution results enter selection.
    hits = Counter()
    planner, extra = [], []
    for seed in range(81000, 82000):
        prompt = Planner(seed, "flat").prompt
        hits[prompt] += 1
        if hits[prompt] <= 2:
            planner.append(seed)
        elif hits[prompt] == 3 and len(extra) < 2:
            extra.append(seed)
    if len(planner) != 18 or len(extra) != 2:
        raise ValueError("Missing planner goals")
    return {
        "planner": sorted(planner + extra),
        "pipeline": list(range(82000, 82020)),
        "partial": list(range(83001, 83021)),
    }


def worlds():
    return {
        (f, s, a): task(f, s, a)
        for f, values in seeds().items()
        for s in values
        for a in ARMS
    }
