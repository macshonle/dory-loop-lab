"""Export local A2 evidence and render only aggregate counts for the public report."""

from collections import Counter
from operator import itemgetter
from time import perf_counter

from ..fetch import digest
from . import aim_audit as audit
from . import confirm, decode_panel, logic_v2, sandbox
from .aim_audit import (
    BUCKETS,
    QUERY,
    RULES,
    TAIL,
    VARIANTS,
    _require,
    arguments,
    inspect_join,
)
from .logic_v2_scores import COT, ORDERS, PROGRAM


def joined(cases, trials):
    """Build an independent execution-level view and reconcile it with archived milestones."""
    results = []
    for case, row in zip(cases, trials, strict=True):
        if case["family"] != "join":
            continue
        pair = {"id": case["id"], "hop": case["hop"]}
        for order in ORDERS:
            raw = row[order]
            trial = raw["trial"]
            trace = inspect_join(case, raw)
            score = trial.get("score", {})
            _require(
                score.get("join_call", False) == trace["owner"],
                "Owner evidence disagrees with the host",
            )
            _require(
                score.get("passed", False) == trace["pass"],
                "Grader disagrees with milestone",
            )
            events = trial["events"]
            trace["reach_only"] = bool(
                trace["reach"] and all(e["name"] == QUERY for e in events)
            )
            trace["null"] = trace["returned"] and trial.get("value") is None
            trace["cap"] = raw["stop"] == "cap"
            if trace["array"]:
                _require(whole_array(case, trial), "Different array failure")
            if trace["bucket"] == "other":
                _require(
                    trace["null"] and trace["reach_only"],
                    "Unexpected normal completion",
                )
            pair[order] = trace
        _require(
            pair["normal"] == pair["reversed"], "Execution-order diagnosis changed"
        )
        results.append(pair)
    _require(len(results) == 40, "Expected forty owner-set questions")
    return results


def whole_array(case, trial):
    """Check membership and order against the actual returned array in this execution."""
    events = trial["events"]
    if len(events) != 2:
        return False
    a, b = events
    return (
        not trial["ok"]
        and trial.get("error", {}).get("kind") == "ToolError"
        and a["name"] == QUERY
        and a["response"]["ok"]
        and arguments(a) == {"start": case["start"]}
        and isinstance(a["response"]["value"], list)
        and len(a["response"]["value"]) == case["hop"]
        and b["name"] == RULES
        and not b["response"]["ok"]
        and arguments(b) == {"start": a["response"]["value"], "relation": "owner"}
    )


def paired_gains(cases, jobs):
    gains = []
    for c, a, b in zip(cases, jobs["K2"], jobs["K4"], strict=True):
        if c["family"] != "join" or both(a) or not both(b):
            continue
        item = {
            "id": c["id"],
            "hop": c["hop"],
            "start": c["start"],
            "k2_written": a[COT]["bucket"] == "pass",
            "k4_written": b[COT]["bucket"] == "pass",
        }
        for o in ORDERS:
            early = a[o]["trial"]
            late = b[o]["trial"]
            array = whole_array(c, early)
            parse = (
                not early["events"]
                and early.get("error", {}).get("kind") == "ParseError"
            )
            _require(array != parse, "Unresolved K2 gain diagnosis")
            first, next_call = late["events"]
            _require(
                first["name"] == QUERY
                and first["response"]["ok"]
                and arguments(first) == {"start": c["start"]}
                and next_call["name"] == RULES
                and inspect_join(c, b[o])["strict"],
                "K4 owner sequence changed",
            )
            item[o] = {"whole_array": array, "parse": parse, "K2": early, "K4": late}
        _require(
            item["normal"]["whole_array"] == item["reversed"]["whole_array"],
            "Failure type changed",
        )
        gains.append(item)
    return gains


def both(row):
    return all(row[o]["bucket"] == "pass" for o in ORDERS)


def reach_rescore(cases, trials, outputs):
    """Reproduce the original rejected call before allowing any extra argument."""
    changes = []
    rows = []
    for c, trial in zip(cases, trials, strict=True):
        ok = both(trial)
        adjusted = ok
        if c["family"] == "reach" and not ok:
            gen = outputs[PROGRAM, logic_v2.prompt(c, PROGRAM)]
            change = {"id": c["id"], "hop": c["hop"]}
            for order in ORDERS:
                reverse = order == "reversed"
                bucket, execution = logic_v2.evaluate(c, PROGRAM, gen, reverse=reverse)
                _require(
                    {"bucket": bucket, "trial": execution, "stop": gen["stop"]}
                    == trial[order],
                    "Original replay disagrees with archive",
                )
                change[order] = audit.relaxed(c, gen, trial[order], reverse=reverse)
            _require(
                change["normal"]["ignored"] == change["reversed"]["ignored"],
                "Unmatched keys",
            )
            changes.append(change)
            adjusted = both(change)
        rows.append(
            {
                "family": c["family"],
                "hop": c["hop"],
                "written": trial[COT]["bucket"] == "pass",
                "original": ok,
                "five": adjusted if c["hop"] == 5 else ok,
                "all": adjusted,
            }
        )
    return changes, rows


def test_text(rows, a, b, key=None):
    _, w, l, p = confirm.paired(rows, a, b, key)
    return f"{w}/{l}, {p:.12g}"


def table(*names):
    return "| " + " | ".join(names) + " |\n|---|" + "---:|" * (len(names) - 1)


def tr(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def name(v):
    return "Tail" if v == TAIL else v


def prompt_text(case):
    wrapper = logic_v2.prompt(case, PROGRAM)
    system = wrapper.split("<|im_end|>", 1)[0].removeprefix("<|im_start|>system\n")
    marker = decode_panel.thinking(wrapper).removeprefix(
        wrapper.removesuffix(decode_panel.END)
    )
    _require(
        marker.startswith("\n\n{reasoning effort: efficient}")
        and marker.endswith("<think>\n"),
        "Changed Dory reasoning-effort marker",
    )
    yield "### Exact tool documentation and thinking marker"
    yield ""
    yield "The following is the verbatim A2 program system message from `logic_v2.prompt`, including the only worked example. Dory and Qwen saw the same message content. The old `logic_ptc_192` key identifies the template. The archived token budget was 1,024."
    yield ""
    yield "```text"
    yield system
    yield "```"
    yield ""
    yield "For A4 thinking, `decode_panel.thinking` appended two newlines and the literal marker `{reasoning effort: efficient}` **inside Dory’s final user message**, then closed that message and opened the assistant’s thinking span. The exact suffix after the question, with newlines escaped, was"
    yield ""
    yield "```text"
    yield marker.replace("\n", "\\n")
    yield "```"
    yield ""
    yield "A2 programs used thinking off. Qwen’s native A4 thinking opening did not include the Dory marker."


def join_tables(join):
    yield "### Strict owner evidence in the archived A2 panel"
    yield ""
    yield "One program per graph was executed twice, with the ordinary and reversed result lists. The two orders are executions of the same generated script. Each of the 240 model–graph pairs had identical diagnoses in both orders. Count each graph once. Tail denotes `K2-as-K4-tail`."
    yield ""
    yield "The original grader accepts the right letter after either a grounded reach query or a successful root owner call. The strict grader additionally requires an accepted host event for `run_rules` with the exact string root, relation `owner` and a nonempty result, in both executions. Rejected calls and off-root calls give no credit. This verifies invocation, without proving that the script used the returned values."
    yield ""
    yield table(
        "Model",
        "Returns /40",
        "Root owner /40",
        "Original",
        "Strict",
        "Pass via reach alone",
        "Pass with neither",
        "Strict vs original W/L, p",
    )
    for v, rr in join.items():
        x = [r["normal"] for r in rr]
        strict = sum(r["strict"] for r in x)
        original = sum(r["pass"] for r in x)
        only = sum(r["pass"] and r["reach_only"] for r in x)
        yield tr(
            name(v),
            sum(r["returned"] for r in x),
            sum(r["owner"] for r in x),
            original,
            strict,
            only,
            original - strict - only,
            test_text(x, "pass", "strict"),
        )
    yield ""
    yield "All **34/34 Qwen passes** included a successful owner call from the root. All six other Qwen joins also queried owners and returned null. There were no archived passes lost under the stricter rule. The grouped exact sign tests therefore also give 0/0, p = 1 at every schedule."
    yield ""
    yield "### All forty joins per model"
    yield ""
    yield "The following exhaustive buckets count the same items in each order. Owner right and owner wrong require a successful owner call and a normal return. Wrong includes null. Array includes a rejected array argument. Syntax covers extraction or parse errors. Non-return/cap covers remaining failures to complete. Other consists entirely of normal reach-only null results. The VM records both explicit null and undefined fall-through as null."
    yield ""
    yield table(
        "Model",
        "Owner right",
        "Owner wrong",
        "Array",
        "Syntax",
        "Non-return/cap",
        "Other",
        "Total",
    )
    for v, rr in join.items():
        cnt = Counter(r["normal"]["bucket"] for r in rr)
        yield tr(name(v), *(cnt[k] for k in BUCKETS), sum(cnt.values()))
    yield ""
    yield "K4’s 26 non-returns comprise 25 rejected arrays and one parse error. Its 14 normal returns all called the root owner rule, with 11 right answers, two wrong letters and one null. Tail had 12 rejected arrays and 28 normal returns, all 28 from reach alone and all null. No program in this audit hit the cap."
    yield ""
    yield "<details><summary>Complete classification by depth, ten worlds per row in each order</summary>"
    yield ""
    yield table(
        "Model",
        "Hops",
        "Owner right",
        "Owner wrong",
        "Array",
        "Syntax",
        "Non-return/cap",
        "Other",
    )
    for v, rr in join.items():
        for h in range(3, 7):
            cnt = Counter(r["normal"]["bucket"] for r in rr if r["hop"] == h)
            _require(sum(cnt.values()) == 10, "Missing depth cell")
            yield tr(name(v), h, *(cnt[k] for k in BUCKETS))
    yield ""
    yield "</details>"


def gain_table(gains, jobs):
    yield "### Which K4 gains were already correct in K2 writing?"
    yield ""
    yield "On the 11 K4 program gains over K2, **K2 writing was correct on exactly 10/11**. Separately, K2 passed the full reachability array as `start` on 10/11. These overlap on **9/11**. K2’s one parse error coincided with a correct written answer. Its one written miss coincided with an array failure."
    yield ""
    yield "The event check required equality with the actual preceding reach result, including its order and every element, followed by a host rejection. The remaining script failed parsing before any call. Each K4 replacement first queried reachability at the root and then successfully called the owner rule at that same string root in both orders. K4 writing was correct on all 11."
    yield ""
    yield table(
        "Depth",
        "K4 gains",
        "K2 arrays",
        "K2 parse",
        "K2 writing right",
        "Array and writing right",
    )
    for h in (3, 4, 5, 6, None):
        group = [r for r in gains if not h or r["hop"] == h]
        yield tr(
            h or "All",
            len(group),
            sum(r["normal"]["whole_array"] for r in group),
            sum(r["normal"]["parse"] for r in group),
            sum(r["k2_written"] for r in group),
            sum(r["normal"]["whole_array"] and r["k2_written"] for r in group),
        )
    pairs = [
        {"hop": a["hop"], "K2": both(a), "K4": both(b)}
        for a, b in zip(jobs["K2"], jobs["K4"], strict=True)
        if a["family"] == "join"
    ]
    yield ""
    yield f"Across 40 joins, K4 vs K2 was {test_text(pairs, 'K2', 'K4')} by world and {test_text(pairs, 'K2', 'K4', itemgetter('hop'))} by depth (W/L, two-sided exact p). The four depth groups limit resolution."


def extra_table(changes, rows):
    yield "### Qwen reachability with unsupported fields ignored"
    yield ""
    yield "CPU replay reproduced the archived failures before relaxing the schema. Only the observed extra fields on the original `query_reach` request were accepted and then discarded. Start, code, graph, grader, seed and result-order tests stayed fixed. Replayed successes still require both orders. None of the extra fields acquired traversal semantics."
    yield ""
    yield table("Hops", "Rejected fields", "Scripts", "Correct after relaxation")
    for h in range(3, 7):
        by_hop = [r for r in changes if r["hop"] == h]
        for extras in sorted({tuple(r["normal"]["ignored"]) for r in by_hop}):
            cell = [r for r in by_hop if tuple(r["normal"]["ignored"]) == extras]
            yield tr(
                h, ", ".join(f"`{k}`" for k in extras), len(cell), sum(map(both, cell))
            )
    yield ""
    yield "All seven five-hop misses became successes, taking that stratum from 3 to 10 of 10. The primary sensitivity changes only those seven. The last row separately applies the same rule to one three-hop miss and one four-hop miss. All 80 written answers remain unchanged. Wins favor writing. The family and family × depth columns sign each group’s net difference and omit ties."
    yield ""
    yield table(
        "Schema",
        "Reach /40",
        "Joins /40",
        "Programs /80",
        "Written /80",
        "Items W/L, p",
        "Families W/L, p",
        "Family × depth W/L, p",
    )
    for k, title in (
        ("original", "Original"),
        ("five", "Five-hop only"),
        ("all", "All nine"),
    ):
        yield tr(
            title,
            *(sum(r[k] for r in rows if r["family"] == f) for f in ("reach", "join")),
            sum(r[k] for r in rows),
            sum(r["written"] for r in rows),
            *(
                test_text(rows, k, "written", group)
                for group in (None, itemgetter("family"), itemgetter("family", "hop"))
            ),
        )
    yield ""
    yield "The five-hop correction alone changes the item-level result from p = 0.00418 to p = 0.17969. The contrast is sensitive to schema enforcement. This post-hoc alternative leaves the original benchmark scores intact."


def validate(join, gains, jobs, changes, rows):
    # The prose below belongs specifically to the verified Sprint 07 archive.
    expected = {
        "K1": (0, 0, 0, 2, 0, 38),
        "K2": (0, 0, 38, 2, 0, 0),
        "K3": (4, 2, 34, 0, 0, 0),
        "K4": (11, 3, 25, 1, 0, 0),
        TAIL: (0, 0, 12, 0, 0, 28),
        "Qwen": (34, 6, 0, 0, 0, 0),
    }
    for v, rr in join.items():
        counts = Counter(r["normal"]["bucket"] for r in rr)
        _require(
            tuple(counts[k] for k in BUCKETS) == expected[v], "Wrong archived diagnosis"
        )
        _require(
            all(
                not r["normal"]["cap"] and r["normal"]["pass"] == r["normal"]["strict"]
                for r in rr
            ),
            "Unexpected cap or lost pass",
        )
        _require(
            sum(r["normal"]["null"] for r in rr)
            == {"K1": 38, "K2": 0, "K3": 2, "K4": 1, TAIL: 28, "Qwen": 6}[v],
            "Changed null count",
        )
        _require(
            all(
                r["normal"]["trial"].get("value") == r["reversed"]["trial"].get("value")
                for r in jobs[v]
                if r["family"] == "join"
            ),
            "Return mismatch",
        )
    _require(
        len(gains) == 11
        and all(g["k4_written"] for g in gains)
        and Counter((g["normal"]["whole_array"], g["k2_written"]) for g in gains)
        == {(True, True): 9, (True, False): 1, (False, True): 1},
        "Paired evidence changed",
    )
    _require(
        Counter(r["hop"] for r in changes) == {3: 1, 4: 1, 5: 7}
        and all(map(both, changes)),
        "Unexpected reach replay",
    )
    _require(
        [sum(r[k] for r in rows) for k in ("original", "five", "all", "written")]
        == [65, 72, 74, 77],
        "Contrast changed",
    )


def run(root, out):
    start = perf_counter()
    _require(
        not out.resolve().is_relative_to(root.resolve()), "Overlapping output directory"
    )
    jobs = {}
    join = {}
    cases = logic_v2.cases()
    for variant in VARIANTS:
        outputs, trials = audit.archive(root, variant)
        jobs[variant] = trials
        join[variant] = joined(cases, trials)
        if variant == "Qwen":
            changes, rows = reach_rescore(cases, trials, outputs)
    gains = paired_gains(cases, jobs)
    validate(join, gains, jobs, changes, rows)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for file, data in (
        (
            "joins.jsonl",
            ({"model": name(v), **r} for v, entries in join.items() for r in entries),
        ),
        ("gains.jsonl", gains),
        ("extras.jsonl", changes),
    ):
        path = out / file
        _require(not path.is_symlink(), "Refusing linked target")
        path.write_text("".join(sandbox.compact(r) + "\n" for r in data))
        files[file] = digest(path)
    chunks = [
        [
            "## Archived A2 audit",
            "",
            "This CPU-only analysis verifies the original prompt plan, rendered batch requests, the source hashes frozen by Sprint 07 and both replay receipts against the [published journal and trial digests](LIFTED-CAPS-V1.md#dual-replay-audit). The `freeze.json` SHA-256 is `"
            + audit.SEAL
            + "`. The original data remain read-only.",
        ],
        prompt_text(cases[-1]),
        join_tables(join),
        gain_table(gains, jobs),
        extra_table(changes, rows),
        [
            "### Reproducible local evidence",
            "",
            "Run `python -B -m looplab.ptc.aim_audit` with the archived journal in the sibling checkout and the locked Psychoscript runtime installed. The following deterministic local exports under ignored `runs/aim1-audit/audit/` contain 240 paired join classifications, the 11 exact K2/K4 gain traces and nine schema replays respectively.",
            "",
            table("Local evidence", "SHA-256"),
            *(tr(f"`{f}`", f"`{sha}`") for f, sha in files.items()),
        ],
    ]
    section = out / "section.md"
    _require(not section.is_symlink(), "Refusing linked target")
    section.write_text("\n\n".join("\n".join(chunk) for chunk in chunks) + "\n")
    print(
        sandbox.compact(
            {
                "evidence": files,
                "section": digest(section),
                "seconds": perf_counter() - start,
            }
        )
    )
