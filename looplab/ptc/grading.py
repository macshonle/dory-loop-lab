"""A single primary diagnosis per attempt. Preserve the trial for secondary counts."""

import json
import os
import re
import subprocess

from .sandbox import ROOT, runtime

BUCKETS = (
    "extract_or_syntax",
    "runtime_or_budget",
    "schema_or_grounding",
    "state_or_minefield",
    "wrong_answer",
    "pass",
)
STATE_FAILURES = {
    "blind_retry",
    "duplicate_write",
    "forbidden_write",
    "unresolved_timeout",
    "unverified_write",
    "missed_pagination",
}
UNKNOWN = re.compile(
    r"^ReferenceError: Unknown identifier '([^'\n]+)'\."
    r"\n\s+at [^\n]*?<program>:(\d+):(\d+)"
)


def _missing_api(result, error):
    """A missing callable is an API error. An undefined local is a VM error."""
    if error.get("kind") != "ExecutionFailure":
        return False
    match = UNKNOWN.match(error.get("message", ""))
    if not match:
        return False
    if "code" not in result:
        # Older trial records have no source. The VM cannot distinguish the two.
        return True
    name, line, column = match.groups()
    request = {
        "code": result["code"],
        "name": name,
        "line": int(line),
        "column": int(column),
    }
    # Run only on unknown-name exceptions. No guest execution or network here.
    child = subprocess.run(
        [
            runtime(),
            "--permission",
            f"--allow-fs-read={ROOT}",
            "--max-old-space-size=128",
            "--no-warnings",
            str(ROOT / "callee.mjs"),
        ],
        input=json.dumps(request).encode(),
        cwd=ROOT,
        env={"SystemRoot": os.environ["SystemRoot"]} if os.name == "nt" else {},
        capture_output=True,
        timeout=3,
        check=True,
    )
    if child.stdout not in (b"0", b"1"):
        raise RuntimeError("Invalid Acorn diagnostic")
    return child.stdout == b"1"


def classify(result, *, syntax=False, schema=False, family="knowledge"):
    """Classify a sandbox.trial record, optionally enriched with its extracted code.

    Set syntax for failed extraction. Psychoscript's own Acorn parse failures
    have kind ParseError. A script throwing a SyntaxError is still a runtime
    failure. Set schema for an independent evidence check on a completed run.
    """
    if syntax:
        return "extract_or_syntax"
    error = result.get("error") or {}
    kind = error.get("kind", "")
    if kind == "ParseError":
        return "extract_or_syntax"

    events = result.get("events", [])
    score = result.get("score", {})
    hazards = set(score.get("minefields", []))
    rejected = [e for e in events if e.get("response", {}).get("ok") is False]
    # A later exception or caught error cannot erase an attempted unsafe write.
    if hazards & STATE_FAILURES or any(e.get("idempotent") is False for e in rejected):
        return "state_or_minefield"
    if kind.endswith("LimitExceeded") or kind in ("TimeoutExceeded", "WallTimeout"):
        return "runtime_or_budget"
    if rejected or hazards or kind == "ToolError" or _missing_api(result, error):
        return "schema_or_grounding"
    if not result["ok"]:
        return "runtime_or_budget"
    if schema or score.get("grounded") is False:
        return "schema_or_grounding"

    milestones = score.get("milestones", {})
    if any(not done for k, done in milestones.items() if k != "answer"):
        # A null workflow exhibits no evidence of a pagination or state mistake.
        if family == "workflow" and events:
            return "state_or_minefield"
        return "schema_or_grounding"
    if not score.get("passed") or not milestones.get("answer", True):
        return "wrong_answer"
    return "pass"
