"""A fixed synthetic graph panel shared by direct and offloaded evaluations."""

from itertools import pairwise, product
from random import Random

LETTERS = "ABCDE"
# Opaque triples omit choice letters, vowels and Y. Draw without replacement
# across the whole panel so every package and team belongs to just one world.
ALPHABET = "FGHJKLMNPQRSTVWXZ"


def _rows(edges):
    pairs = [f"{a}→{b}" for a, b in edges]
    return ["  ".join(pairs[i : i + 5]) for i in range(0, len(pairs), 5)]


def _question(start, hop, dep, owner, options):
    prefix = f"From {start} follow {hop} dependency edges"
    goal = (
        " and then one ownership edge. Which team do you reach?"
        if owner
        else ". Which package do you reach?"
    )
    lines = [prefix + goal, "Dependencies (package → dependency)", *_rows(dep)]
    if owner:
        lines.extend(["Ownership (package → team)", *_rows(owner)])
    lines.append("  ".join(f"{letter}. {name}" for letter, name in options.items()))
    return "\n".join(lines)


def oracle(case):
    """Validate the forest by walking back from all choices. Ignore gold and row order."""
    family, h, options = case["family"], case["hop"], case["options"]
    if (
        family not in ("reach", "join")
        or h not in range(3, 7)
        or set(options) != set(LETTERS)
    ):
        raise ValueError("Unexpected task")
    dep, owner = case["dep"], case["owner"]
    parents = {t: s for s, t in dep}
    packages = {t: s for s, t in owner}
    if len(dep) != 5 * h or len(owner) != (5 if family == "join" else 0):
        raise ValueError("Wrong edge counts")
    seen = set()
    answers = []
    for letter, target in options.items():
        if family == "join":
            seen.add(target)
            target = packages.get(target)
        for _ in range(h):
            seen.add(target)
            target = parents.get(target)
        seen.add(target)
        if target == case["start"]:
            answers.append(letter)
    # Five full paths must use every edge and have no shared node. This rules
    # out shorter paths to another option, branching, cycles and team aliases.
    if None in seen or len(seen) != len(dep) + len(owner) + 5 or len(answers) != 1:
        raise ValueError("Expected five disjoint complete paths and one matching root")
    return answers[0]


def _case(family, hop, seed, names, gold):
    key = f"{family}-h{hop}-{seed:02d}"
    rng = Random("logic-panel-v1/edges/" + key)
    paths = [[names.pop() for _ in range(hop + 1)] for _ in LETTERS]
    dep = [[s, t] for path in paths for s, t in pairwise(path)]
    rng.shuffle(dep)
    endpoints = [path[-1] for path in paths]
    owner = []
    if family == "join":
        teams = [names.pop() for _ in LETTERS]
        rng.shuffle(teams)
        owner = [[s, t] for s, t in zip(endpoints, teams, strict=True)]
        rng.shuffle(owner)
        endpoints = teams

    # The start and row order are drawn independently of the balanced answer
    # position. Shuffle all other endpoints before placing the intended one.
    pick = Random("logic-panel-v1/start/" + key).randrange(5)
    start = paths[pick][0]
    answer = endpoints.pop(pick)
    Random("logic-panel-v1/options/" + key).shuffle(endpoints)
    options = {k: answer if k == gold else endpoints.pop() for k in LETTERS}
    case = {
        "id": key,
        "family": family,
        "hop": hop,
        "start": start,
        "dep": dep,
        "owner": owner,
        "options": options,
        "gold": gold,
        "question": _question(start, hop, dep, owner, options),
    }
    if oracle(case) != gold:
        raise ValueError("Incorrect answer key")
    return case


def cases():
    """Return 10 independent worlds per family and dependency depth, two per letter."""
    names = ["".join(t) for t in product(ALPHABET, repeat=3)]
    Random("logic-panel-v1/names").shuffle(names)
    panel = []
    for family in ("reach", "join"):
        for hop in range(3, 7):
            keys = list(LETTERS * 2)
            Random(f"logic-panel-v1/letters/{family}/{hop}").shuffle(keys)
            for seed, gold in enumerate(keys):
                panel.append(_case(family, hop, seed, names, gold))
    return panel
