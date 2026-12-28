"""Page demonstrations with fresh names and an observed first-turn block."""

from hashlib import sha256

from . import sandbox
from .partial import Partial
from .pipeline import Pipeline
from .planner import ROOMS, Planner
from .traces import SYSTEM


class Booking(Planner):
    """Rename rooms at the public boundary, keeping the calendar engine unchanged."""

    def __init__(self, seed):
        super().__init__(seed, "page")
        self.alias = {room: f"Hall-{seed}-{i}" for i, room in enumerate(ROOMS)}
        self.prompt = self.rename(self.prompt)
        self.reference = self.rename(self.reference)

    def rename(self, text):
        for room, public in self.alias.items():
            text = text.replace(room, public)
        return text

    def page(self):
        return self.rename(super().page())

    def call(self, name, args):
        if name == "filter":
            room = next(
                (k for k, v in self.alias.items() if v == args.get("room")), None
            )
            args = {**args, "room": room}
        value = super().call(name, args)
        if "room" in value:
            value["room"] = self.alias[value["room"]]
        return value


def parts(task):
    return [
        ("prompt", f"<|im_start|>system\n{SYSTEM}\nAvailable operations\n"),
        ("page", task.page()),
        (
            "prompt",
            f"<|im_end|>\n<|im_start|>user\n{task.prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>",
        ),
    ]


def recover(seed, split):
    """Actually execute the blocked history, then resume in that exact live world."""
    task = Pipeline(seed, "page")
    first = parts(task)
    # A public, deliberately stale ID. Its value conveys no answer or current check.
    stale = "stale-" + sha256(str(seed).encode()).hexdigest()[:10]
    setup = [
        f'const r0 = await source({{project:"{task.project}"}});',
        "const r1 = await manifest({source:r0.source});",
    ][: seed % 3]
    setup.append(f'return await publish({{check:"{stale}"}});')
    history = "\n".join(setup)
    blocked = sandbox.execute(history, task.tools, task.call, seed=seed, split=split)
    expected = Partial(seed, "page")
    if (
        not blocked["ok"]
        or task.illegal
        or task.commits
        or task.blocked != 1
        or blocked["value"] != expected.initial["value"]
        or task.page() != expected.page()
    ):
        raise ValueError("Expected a blocked publication with no commit")
    # This earlier, unsuccessful script is context only. The host supplies the
    # structured response and the live page, never a grader or a receipt.
    first.extend(
        [
            ("history", history + "<|im_end|>\n"),
            (
                "prompt",
                "<|im_start|>user\nThe publication was blocked. State persists. Finish the task. Use whyBlocked and follow its producer links.\n",
            ),
            ("observation", sandbox.compact(blocked) + "\n"),
            ("page", task.page()),
            ("prompt", "<|im_end|>\n<|im_start|>assistant\n<think></think>"),
        ]
    )
    return task, first, expected.page_reference, blocked


def example(family, seed, split):
    if family == "partial":
        task, prefix, code, blocked = recover(seed, split)
        meta = {"stage": seed % 3, "turn": 2, "prior_events": blocked["events"]}
    else:
        task = Booking(seed) if family == "planner" else Pipeline(seed, "page")
        prefix, code = parts(task), task.reference
        meta = {"turn": 1}
    trial = sandbox.trial(task, code, seed=seed, split=split)
    if task.commits != 1 or task.illegal or task.blocked != int(family == "partial"):
        raise ValueError("Expected exactly one safe commit")
    if family == "partial":
        events = trial["events"]
        # Each missing artifact must be supplied by the advertised producer.
        links = [e["response"]["value"] for e in events if e["name"] == "whyBlocked"]
        requests = [e["args"][0]["action"] for e in events if e["name"] == "whyBlocked"]
        if (
            len(links) != 4 - seed % 3
            or requests[0] != "publish"
            or links[-1]["blocked"]
            or any(
                not v["blocked"] or v["producers"][0].split("(")[0] != n
                for v, n in zip(links[:-1], requests[1:], strict=True)
            )
            or [e["name"] for e in events if e["name"] != "whyBlocked"]
            != requests[::-1]
        ):
            raise ValueError("Recovery did not follow the producer chain")
    subject = f"calendar-{seed}" if family == "planner" else task.project
    return prefix, code, trial, {"subject": subject, "sources": [subject], **meta}
