"""Fresh training worlds for ticket procedures, dependency search and owner joins."""

from itertools import pairwise
from random import Random

from . import logic_panel, workflows

FIRST_SEED = 200_000
PREFIXES = "FGHIJKLMNORSTUVWXYZ"  # no A–E choice labels or Wikidata P/Q IDs


def _validate(index, seed):
    if type(index) is not int or index < 0:
        raise ValueError("Expected a nonnegative example index")
    if type(seed) is not int or not FIRST_SEED <= seed < 2**32:
        raise ValueError("Expected a fresh training seed")


def _code(number):
    # A permutation within each block (multiplier coprime to 19,000,000).
    # Keep the block number in the high digits. Codes cannot contain any
    # three-letter evaluation name, even as a substring.
    size = len(PREFIXES) * 1_000_000
    block, slot = divmod(number, size)
    prefix, digits = divmod((slot * 7_654_323 + 1_234_567) % size, 1_000_000)
    return f"{PREFIXES[prefix]}{block * 1_000_000 + digits:06d}"


def workflow(index, seed):
    """Use training dependencies only. The host and VM receive the same seed."""
    _validate(index, seed)
    template = ("overdue", "sponsor")[index // 2 % 2]
    task = workflows.generate(seed, "train", template, renamed=bool(index // 4 % 2))
    # The historical comparison deliberately paired adjacent seed values.
    # Here even adjacent seeds require different batch refs at execution time.
    old = task.batch
    task.seed = seed
    task.subject = task.batch = "W" + _code(seed)
    task.prompt = task.prompt.replace(old, task.batch)
    task.reference = task.reference.replace(old, task.batch)
    # No backup or load selection in a training workflow.
    for record in task.accounts.values():
        del record["backup"], record["load"]
    read = next(t for t in task.tools if t["name"] == task.names["read_account"])
    read["description"] = (
        f"Look up buyer or contact ID {task.args['account']}. Returns id, "
        "inScope (boolean), subject (ticket key) and sponsor (contact ID or null)."
    )
    return task


def graph(family, index, seed):
    """Five disjoint paths, with one option per terminal node or terminal owner."""
    _validate(index, seed)
    if family not in ("reach", "join"):
        raise ValueError("Expected reach or join")
    letters = logic_panel.LETTERS
    # Pack seed ranges differ by split. Each group of five balances both
    # margins, and each group of 25 covers every hop and letter combination.
    grid = Random(f"ptc-grid/{family}/{seed // 100_000}/{index // 25}")
    block, position = divmod(index, 5)
    hop = grid.sample(range(2, 7), 5)[position]
    gold = grid.sample(letters, 5)[(position + block) % 5]
    rng = Random(f"ptc-graph/{family}/{seed}")
    # Reserve all 5 * (1 root + 6 edges + 1 owner) slots per family and seed.
    # Shuffle before assigning paths so label order reveals no endpoint.
    base = 40 * (2 * (seed - FIRST_SEED) + int(family == "join"))
    names = [_code(base + i) for i in range(40)]
    rng.shuffle(names)
    paths = [[names.pop() for _ in range(hop + 1)] for _ in letters]
    dep = [[a, b] for path in paths for a, b in pairwise(path)]
    rng.shuffle(dep)
    endpoints = [path[-1] for path in paths]
    owner = []
    if family == "join":
        owner = [[endpoint, names.pop()] for endpoint in endpoints]
        endpoints = [team for _, team in owner]
        rng.shuffle(owner)
    chosen = rng.randrange(len(paths))
    start = paths[chosen][0]
    answer = endpoints.pop(chosen)
    rng.shuffle(endpoints)
    options = {c: answer if c == gold else endpoints.pop() for c in letters}
    return {
        "id": f"pack-{family}-{seed}",
        "family": family,
        "seed": seed,
        "hop": hop,
        "start": start,
        "dep": dep,
        "owner": owner,
        "options": options,
        "gold": gold,
        "question": logic_panel._question(start, hop, dep, owner, options),
    }
