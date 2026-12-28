"""One Psychoscript VM per attempt, with host-controlled schemas and a bounded RPC pipe."""

import hashlib
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRAME = 1024 * 1024
LOCK = "f15680becf7b27d15b7158fe73f93745e9ce9393cd162351f6e640a32b5918e2"


def compact(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def runtime():
    node = shutil.which("node")
    if not node or not (ROOT / "node_modules/psychoscript/package.json").is_file():
        raise RuntimeError(
            "Need Node >=24 and npm ci --ignore-scripts --prefix looplab/ptc"
        )
    if hashlib.sha256((ROOT / "package-lock.json").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Unreviewed npm lockfile")
    for name, version in (("psychoscript", "0.21.0"), ("acorn", "8.16.0")):
        info = json.loads((ROOT / "node_modules" / name / "package.json").read_bytes())
        if info["version"] != version:
            raise ValueError(f"Wrong {name} version")
    return node


def normalize(schema, args):
    """Object arguments are preferred. Resolve positional arguments in documented order."""
    params = schema["params"]
    if len(args) == 1 and isinstance(args[0], dict):
        kwargs = args[0]
        if set(params) != set(kwargs):
            raise ValueError("Argument names do not match the declared schema")
        return kwargs
    if len(args) != len(params):
        raise ValueError("Wrong number of arguments")
    return dict(zip(params, args, strict=True))


def execute(
    code,
    tools,
    call,
    *,
    seed,
    split,
    timeout_ms=1000,
    max_output=16384,
    max_calls=48,
    train_hints=False,
):
    """Run a program with explicit, synchronous, fixture-only host callbacks.

    The VM has its own time/output budgets. An independent watchdog kills a
    stalled interpreter. The Python callbacks are bounded trusted local code.
    """
    if split not in ("train", "heldout"):
        raise ValueError("Unknown split")
    for n, limit in (
        (seed, 2**32 - 1),
        (timeout_ms, 5000),
        (max_output, 65536),
        (max_calls, 128),
    ):
        if type(n) is not int or n < 0 or n > limit:
            raise ValueError("Invalid seed or limit")
    if (
        not min(timeout_ms, max_output, max_calls)
        or not isinstance(code, str)
        or len(code.encode()) > 65536
    ):
        raise ValueError("Invalid program or zero resource budget")
    specs = {t["name"]: t for t in tools}
    if len(specs) != len(tools):
        raise ValueError("Tool names must be unique")
    req = {
        "code": code,
        "seed": seed,
        "split": split,
        "timeoutMs": timeout_ms,
        "maxOutputBytes": max_output,
        "maxCalls": max_calls,
        "tools": [{"name": s["name"], "idempotent": s["idempotent"]} for s in tools],
    }
    events = []
    expired = threading.Event()

    def fail(kind):
        return {
            "ok": False,
            "error": {"kind": kind, "message": "Program did not complete"},
            "events": events,
        }

    def send(payload):
        buf = compact(payload).encode() + b"\n"
        if len(buf) > FRAME:
            raise ValueError("Exceeded host message size")
        proc.stdin.write(buf)
        proc.stdin.flush()

    def stop():
        expired.set()
        proc.kill()

    cmd = [
        runtime(),
        "--permission",
        f"--allow-fs-read={ROOT}",
        "--max-old-space-size=128",
        "--no-warnings",
        str(ROOT / "runtime.mjs"),
    ]
    env = {"TZ": "UTC", "LANG": "C", "LC_ALL": "C"}
    if os.name == "nt":
        env["SystemRoot"] = os.environ["SystemRoot"]
    with subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as proc:
        timer = threading.Timer(2 + timeout_ms / 1000, stop)
        timer.start()
        try:
            send(req)
            while True:
                line = proc.stdout.readline(FRAME + 1)
                if not line or len(line) > FRAME or not line.endswith(b"\n"):
                    return fail("WallTimeout" if expired.is_set() else "WorkerFailure")
                frame = json.loads(line)
                if frame["type"] == "result":
                    if (
                        frame["ok"]
                        and len(compact(frame.get("value")).encode()) > max_output
                    ):
                        return fail("OutputLimitExceeded")
                    if not frame["ok"] and not (split == "train" and train_hints):
                        frame["error"].pop("suggestions", None)
                    frame.pop("type")
                    return {**frame, "events": events}
                if frame["type"] != "call" or frame["name"] not in specs:
                    return fail("ProtocolError")
                if len(events) >= max_calls:
                    return fail("CallLimitExceeded")
                name = frame["name"]
                schema = specs[name]
                if len(line) > 65536:
                    return fail("RequestLimitExceeded")
                payload = frame["args"]
                try:
                    kwargs = normalize(schema, payload)
                    answer = call(name, kwargs)
                    response = {"ok": True, "value": answer}
                except (ValueError, TypeError, KeyError):
                    # Suppress hidden fixture content even in caught exceptions.
                    response = {"ok": False, "message": "Invalid tool request"}
                    if split == "train" and train_hints:
                        response["suggestions"] = [schema["description"]]
                if len(compact(response).encode()) > 65536:
                    return fail("ObservationLimitExceeded")
                events.append(
                    {
                        "name": name,
                        "args": payload,
                        "idempotent": schema["idempotent"],
                        "response": response,
                    }
                )
                send(response)
        except BrokenPipeError:
            return fail("WallTimeout" if expired.is_set() else "WorkerFailure")
        finally:
            timer.cancel()
            timer.join()
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def trial(task, code, *, seed, split, **options):
    """Each task instance contains its own fresh world and independent event log."""
    outcome = execute(code, task.tools, task.call, seed=seed, split=split, **options)
    score = task.score(outcome.get("value"))
    # Malformed argument lists can fail before the workflow sees the call.
    # Catching such a failure cannot erase an attempted invalid write.
    if any(
        not ev["idempotent"] and not ev["response"]["ok"] for ev in outcome["events"]
    ):
        score["minefields"] = sorted(set(score["minefields"]) | {"forbidden_write"})
    passed = bool(
        outcome["ok"]
        and score["passed"]
        and not score["minefields"]
        and all(score["milestones"].values())
    )
    return {**outcome, "score": {**score, "passed": passed}}
