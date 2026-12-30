"""Aggregate A2 tables from checked local receipts, without loading an MLX model."""

from itertools import product
from operator import itemgetter

from ..fetch import digest
from . import aim_audit as audit
from . import aim_graph as g
from . import confirm, logic_v2
from .logic_v2_scores import COT, ORDERS

NATIVE = ("K2", "K4")
LABEL = {
    "base": "Original",
    "doc": "Doc",
    "example": "Example",
    "both": "Doc + example",
    "archived": "Archive",
}
PANELS = (*g.ORDERS_IN, "both")
CELLS = tuple(product(g.ARMS, (False, True)))


def row(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def header(*fields):
    return row(*fields) + "\n|---|" + "---:|" * (len(fields) - 1)


def endpoint(case, attempt, written=False, repaired=False):
    primary = attempt["normal"]
    left = primary["bucket"] == "pass"
    right = left if written else attempt["reversed"]["bucket"] == "pass"
    original = left and right
    owner = array = False
    strict = original
    if not written and case["family"] == "join":
        calls = [audit.inspect_join(case, attempt[side]) for side in ORDERS]
        owner = all(u["owner"] for u in calls)
        array = any(u["array"] for u in calls)
        strict = all(u["strict"] for u in calls)
        if strict != (original and owner):
            raise ValueError("Strict evidence drift")
    cap = primary["stop"] == "cap"
    if cap and original:
        raise ValueError("Cap rescued")
    return {
        "family": case["family"],
        "hop": case["hop"],
        "original": original,
        "strict": strict,
        "owner": owner,
        "array": array,
        "repair": repaired,
        "order_flip": left != right,
        "cap": cap,
    }


def _index(cases, trials, arm, retry=False):
    if [c["id"] for c in cases] != [r["id"] for r in trials] or len(
        {c["id"] for c in cases}
    ) != 40:
        raise ValueError("Unexpected graph panel")
    out = {}
    for c, t in zip(cases, trials, strict=True):
        if (c["family"], c["hop"]) != (t["family"], t["hop"]):
            raise ValueError("Wrong graph stratum")
        repaired = retry and "retry" in t
        out[c["id"]] = endpoint(
            c, t["retry" if repaired else "first"], arm == "written", repaired
        )
    return out


def combine(a, b):
    """Order-robust score requires success in each prompt presentation."""
    if a.keys() != b.keys():
        raise ValueError("Different graph sets")
    return {
        i: {
            **r,
            **{k: r[k] and b[i][k] for k in ("strict", "original", "owner")},
            **{k: r[k] or b[i][k] for k in ("cap", "array", "repair", "order_flip")},
        }
        for i, r in a.items()
    }


def read():
    g.freeze()
    base = g.ROOT
    checks = g.load(base / "done.json")
    data = {}
    worlds = logic_v2.cases()
    for key, pin in checks.items():
        variant, order, cell = key.split("/")
        arm, family = cell.split("-")
        cases = [r for r in worlds if r["family"] == family]
        f = base / key / "trials.json"
        if digest(f) != pin:
            raise ValueError("Changed trial")
        trials = g.load(f)
        for retry in (False, True):
            data[variant, order, arm, family, retry] = _index(cases, trials, arm, retry)
    if len(checks) != 38:
        raise ValueError("Incomplete graph arms")
    for v, o, a, f, t in list(data):
        if o == "flipped":
            data[v, "both", a, f, t] = combine(
                data[v, "original", a, f, t], data[v, o, a, f, t]
            )
    for name in NATIVE:
        _, trials = audit.archive(audit.ARCHIVE, name)
        for family in ("reach", "join"):
            cases = [c for c in worlds if c["family"] == family]
            for arm in ("base", "written"):
                items = [
                    {**r, "first": {"normal": r[COT]} if arm == "written" else r}
                    for r in trials
                    if r["family"] == family
                ]
                data[name, "archive", arm, family, False] = _index(cases, items, arm)
        if (
            data[name, "archive", "base", "join", False]
            != data[name, "original", "archived", "join", False]
        ):
            raise ValueError("Inconsistent archived joins")
    return data


def count(panel, key="strict"):
    return sum(r[key] for r in panel.values())


def contrast(a, b, left="strict", right="strict"):
    if not a or a.keys() != b.keys():
        raise ValueError("Nonpaired data")
    rows = []
    for k, r in a.items():
        s = b[k]
        if (r["family"], r["hop"]) != (s["family"], s["hop"]):
            raise ValueError("Wrong strata")
        rows.append(
            {"family": s["family"], "hop": s["hop"], "a": r[left], "b": s[right]}
        )
    return tuple(
        confirm.paired(rows, "a", "b", key)
        for key in (None, itemgetter("family", "hop"), itemgetter("family"))
    )


def cell(test):
    _, w, l, p = test
    return f"{w}/{l}, {p:.9g}"


def diff(a, b, *args):
    return tuple(cell(v) for v in contrast(a, b, *args))


def label(arm, retry):
    return LABEL[arm] + (" + retry" if retry else "")


def totals(data):
    yield "## Join interventions"
    yield ""
    yield "Each row has 40 joins. The same first attempt supports the no-retry and one-retry policies. We retry only a runtime or tool exception with an actual message in the normal execution. No feedback follows a wrong letter, null return, generation cap, syntax error, timeout or worker failure. The corrected script runs in two new worlds. When there is no retry, the first response stands. Feedback contains no label or correctness bit."
    yield ""
    yield "The first two tables change the displayed fact order. **Original** keeps the Sprint 07 presentation and **flipped** reverses each displayed edge table, leaving choices and the execution fixture unchanged. Every program must pass with ordinary and reversed tool result arrays. **Both** requires success on the same graph under both presentations, for four successful executions. It remains a 40-graph analysis. The extra archive rows start from the actual batch-ten Sprint 07 generation. The other rows use fresh batches of up to five."
    yield ""
    yield "Owner counts require a successful owner call at the specified root in both executions. Array counts a rejected array argument in either execution. Flip counts pass-status disagreements between tool result orders. In the both-presentation panel, retry, array, flip and cap count a graph affected under either presentation. The remaining counts refer to the final answer under the named policy."
    for order in PANELS:
        yield ""
        yield f"### {order.title()} presentation" + ("s" if order == "both" else "")
        yield ""
        yield header(
            "Visits",
            "Prompt",
            "Retry used",
            "Owner",
            "Array",
            "Flip",
            "Cap",
            "Original grade",
            "Strict",
            "Strict vs original W/L, p",
            "By depth",
        )
        for v in NATIVE:
            cells = CELLS + (
                (("archived", False), ("archived", True)) if order == "original" else ()
            )
            for a, t in cells:
                p = data[v, order, a, "join", t]
                yield row(
                    v,
                    label(a, t),
                    *(
                        count(p, k)
                        for k in (
                            "repair",
                            "owner",
                            "array",
                            "order_flip",
                            "cap",
                            "original",
                            "strict",
                        )
                    ),
                    *diff(p, p, "original", "strict")[:2],
                )
    yield ""
    yield "### K4 relative to K2 on the same questions"
    yield ""
    yield header(
        "Presentation",
        "Policy",
        "Original K2→K4",
        "Item W/L, p",
        "By depth",
        "Strict K2→K4",
        "Item W/L, p",
        "By depth",
    )
    for o in PANELS:
        for a, t in CELLS + (
            (("archived", False), ("archived", True)) if o == "original" else ()
        ):
            x, y = [data[v, o, a, "join", t] for v in NATIVE]
            fields = []
            for key in ("original", "strict"):
                fields.extend(
                    (f"{count(x, key)} → {count(y, key)}", *diff(x, y, key, key)[:2])
                )
            yield row(o, label(a, t), *fields)
    yield ""
    yield "<details><summary>Factor-by-factor paired comparisons at fixed depth</summary>"
    yield ""
    yield "Each pair changes one switch. The exact item and depth-sign tests favor the second setting. These exploratory contrasts share items and are unadjusted."
    yield ""
    yield header(
        "Presentation",
        "K",
        "Switch",
        "Original W/L, p",
        "By depth",
        "Strict W/L, p",
        "By depth",
    )
    for o, v in product(PANELS, NATIVE):
        edges = [
            ((a, t), (b, t))
            for a, b in (
                ("base", "doc"),
                ("base", "example"),
                ("doc", "both"),
                ("example", "both"),
            )
            for t in (False, True)
        ]
        edges.extend(
            ((a, False), (a, True))
            for a in (*g.ARMS, *(("archived",) if o == "original" else ()))
        )
        for (a, t), (b, u) in edges:
            x, y = data[v, o, a, "join", t], data[v, o, b, "join", u]
            yield row(
                o,
                v,
                f"{label(a, t)} → {label(b, u)}",
                *diff(x, y, "original", "original")[:2],
                *diff(x, y)[:2],
            )
    yield ""
    yield "</details>"
    yield ""
    yield "<details><summary>Strict joins by hop count and sensitivity to displayed order</summary>"
    yield ""
    yield header(
        "K",
        "Policy",
        "Original 3/4/5/6",
        "Flipped 3/4/5/6",
        "Flipped vs original W/L, p",
        "By depth",
        "Both 3/4/5/6",
    )
    for v, (a, t) in product(NATIVE, CELLS):
        x, y, z = [data[v, o, a, "join", t] for o in PANELS]

        def depth(r):
            return " / ".join(
                str(sum(it["strict"] for it in r.values() if it["hop"] == h))
                for h in range(3, 7)
            )

        yield row(v, label(a, t), depth(x), depth(y), *diff(x, y)[:2], depth(z))
    yield ""
    yield "</details>"


def clarification(data):
    yield "### What did the one-line clarification change?"
    yield ""
    yield "Paired first attempts isolate the clarification with the reach example held fixed. A root owner call can succeed even when the script later fails. A strict pass also requires the correct answer. The clarification eliminates the array error on this panel, but many scripts still fail after calling the owner tool."
    yield ""
    yield header(
        "Presentation",
        "K",
        "Root calls before → after",
        "Item W/L, p",
        "By depth",
        "Strict before → after",
        "Item W/L, p",
        "By depth",
    )
    for o, v in product(PANELS, NATIVE):
        x, y = [data[v, o, a, "join", False] for a in ("base", "doc")]
        cells = []
        for key in ("owner", "strict"):
            cells.extend(
                (f"{count(x, key)} → {count(y, key)}", *diff(x, y, key, key)[:2])
            )
        yield row(o, v, *cells)


def graph(data, v, o, mode, family):
    if family == "all":
        return graph(data, v, o, mode, "reach") | graph(data, v, o, mode, "join")
    return data[v, o, "written" if mode == "Written" else "base", family, False]


def budgets(data):
    yield "## Four visits with the K2 budget signal"
    yield ""
    yield "B2 runs four physical visits. Progress stays at ¼, ½, ¾ and 1. Only the budget coordinate changes from 1 to ½ for every recurrent and seam vector and the conditioned output layers. Native K2 has two visits at progress ½ and 1 with the same ½ budget. Thus B2 vs K4 isolates budget within the four-visit schedule. B2 vs K2 changes the number and spacing of visits. Both start from new independent caches."
    yield ""
    yield "Each family has 40 graphs. All totals use 80 graphs. Strict applies the owner requirement to joins only. Written scoring uses the last line of one response per presentation. Cap counts on the joint panel denote at least one cap. No capped answer receives credit."
    yield ""
    yield header(
        "Presentation",
        "Schedule",
        "Written reach",
        "Written joins",
        "Written /80",
        "Caps",
        "Program reach",
        "Program joins",
        "Strict joins",
        "Program /80",
        "Strict /80",
        "Caps",
    )
    for o in ("archive", *PANELS):
        for v in NATIVE if o == "archive" else g.VARIANTS:
            wr, wj = [graph(data, v, o, "Written", f) for f in ("reach", "join")]
            pr, pj = [graph(data, v, o, "Program", f) for f in ("reach", "join")]
            w, p = wr | wj, pr | pj
            yield row(
                o,
                v,
                count(wr),
                count(wj),
                count(w),
                count(w, "cap"),
                count(pr),
                count(pj, "original"),
                count(pj),
                count(p, "original"),
                count(p),
                count(p, "cap"),
            )
    yield ""
    yield "### Paired schedule contrasts"
    yield ""
    yield "The archive rows compare B2 on the original presentation directly to the archived native scores. Use the fresh rows to compare under common batch shapes. Each W/L pair favors B2. Family signs are shown only for the pooled 80 graphs. Depth groups on pooled rows are family × hop."
    yield ""
    yield header(
        "Reference",
        "K",
        "Task",
        "Subset",
        "Reference → B2",
        "Item W/L, p",
        "By depth",
        "By family",
    )
    for o in ("archive", *PANELS):
        for v, mode, f in product(
            NATIVE, ("Written", "Program", "Strict"), ("all", "reach", "join")
        ):
            if mode == "Strict" and f == "reach":
                continue
            key = "original" if mode == "Program" else "strict"
            x = graph(data, v, o, mode, f)
            y = graph(data, "B2", "original" if o == "archive" else o, mode, f)
            matches = diff(x, y, key, key)
            yield row(
                o,
                v,
                mode,
                f,
                f"{count(x, key)} → {count(y, key)}",
                *matches[:2],
                matches[2] if f == "all" else "—",
            )
    yield ""
    yield "### Native replication and presentation sensitivity"
    yield ""
    yield "Identical text can give different BF16 greedy outputs with different batch sizes, padding and prefix sharing. The first comparison changes from the archived layout to the smaller batches. The second changes only the displayed edge order within our current schedule."
    yield ""
    yield header(
        "Schedule",
        "Task",
        "Subset",
        "Archive → fresh original W/L, p",
        "By depth",
        "Original → flipped W/L, p",
        "By depth",
    )
    for v, mode, f in product(
        g.VARIANTS, ("Written", "Program", "Strict"), ("all", "reach", "join")
    ):
        if mode == "Strict" and f == "reach":
            continue
        key = "original" if mode == "Program" else "strict"
        x = graph(data, v, "original", mode, f)
        y = graph(data, v, "flipped", mode, f)
        archive = (
            diff(graph(data, v, "archive", mode, f), x, key, key)[:2]
            if v != "B2"
            else ("—", "—")
        )
        yield row(v, mode, f, *archive, *diff(x, y, key, key)[:2])


def constant_cap(r):
    """A single repeated ID for the full generation, including the first token."""
    if (
        r["stop"] == "cap"
        and r["emitted"] == len(r["tokens"]) == g.LIMIT
        and len(set(r["tokens"])) == 1
    ):
        return r["tokens"][0]
    return None


def costs():
    yield "## A2 inference cost"
    yield ""
    yield "Wall time sums batch prefill and decoding. Counts include emitted EOS and exclude padding. Join first attempts are shared by the factorial and budget analyses. Archive retries are separate generations after earlier first attempts. No archived decoding time is included."
    yield ""
    yield header(
        "Schedule",
        "Condition",
        "Batches",
        "Responses",
        "Inputs",
        "Outputs",
        "At cap",
        "Single-ID caps",
        "Wall s",
        "Peak MLX GiB",
    )
    groups = {}
    for f in sorted(g.ROOT.glob("*/*/*/*/batch-*.json")):
        variant, _, arm, attempt, _ = f.relative_to(g.ROOT).parts
        name = (
            "Archive retries"
            if arm.startswith("archived")
            else ("Join retries" if attempt == "retry" else arm)
        )
        block = g.load(f)
        if block.pop("hash") != g.greedy.fingerprint(block):
            raise ValueError("Changed generation")
        for key in [(variant, name), ("All", "All")]:
            groups.setdefault(key, []).append(block)
    repeated = set()
    for (v, a), blocks in sorted(
        groups.items(), key=lambda kv: (kv[0][0] == "All", kv[0])
    ):
        rows = [r for batch in blocks for r in batch["rows"]]
        same = [token for r in rows if (token := constant_cap(r)) is not None]
        if v == "B2":
            repeated.update(same)
        yield row(
            v,
            a,
            len(blocks),
            len(rows),
            sum(r["n_in"] for r in rows),
            sum(r["emitted"] for r in rows),
            sum(r["stop"] == "cap" for r in rows),
            len(same),
            f"{sum(b['timing']['wall_s'] for b in blocks):.2f}",
            f"{max(b['timing']['peak_bytes'] for b in blocks) / 2**30:.3f}",
        )
    yield ""
    yield (
        "Single-ID caps repeat exactly one token ID from the first token to the 1,024th. The set of such IDs across B2 responses was "
        + ", ".join(f"`{i}`" for i in sorted(repeated))
        + "."
    )


def design():
    yield "## Intervention text and scoring conventions"
    yield ""
    yield "We crossed the clarification, the owner demonstration and the option of one retry. Including the example alone and retries in both example conditions completes the 2 × 2 × 2 design. All first attempts keep the original reachability example. The clarification adds exactly this line in the system message before the examples."
    yield ""
    yield "\x60\x60\x60text\n" + g.DOC + "\n\x60\x60\x60"
    yield ""
    yield "The worked example appends the following to the system message. It demonstrates both the owner request and unordered set matching. A change after this example cannot separate those two skills."
    yield ""
    yield "\x60\x60\x60text\n" + g.DEMO + "\n\x60\x60\x60"
    yield ""
    yield "On an eligible failure the full first answer remains in the assistant turn. The next user message uses this template. The placeholder stands for the unedited VM error message, including line positions. The second assistant opening is again \x60<think></think>\x60. Each attempt has its own 1,024-token cap."
    yield ""
    yield "\x60\x60\x60text\n" + g.RETRY.format("{exact message}") + "\n\x60\x60\x60"
    yield ""
    yield "The host intentionally hides argument details. Its generic error for the array rejection is shown below. It does not name the expected argument type."
    _, trials = audit.archive(audit.ARCHIVE, "K2")
    message = next(
        t["normal"]["trial"]["error"]["message"]
        for t in trials
        if t["family"] == "join" and t["normal"]["bucket"] == "schema_or_grounding"
    )
    yield ""
    yield "\x60\x60\x60text\n" + message + "\n\x60\x60\x60"


def render():
    data = read()
    return (
        "\n\n".join(
            "\n".join(section).strip()
            for section in (
                design(),
                totals(data),
                clarification(data),
                budgets(data),
                costs(),
            )
        )
        + "\n"
    )


if __name__ == "__main__":
    print(render(), end="")
