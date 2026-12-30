"""Recover a workspace after one blocked host request, outside the model's turns."""

import json

from .pipeline import RULES, Pipeline

STAGES = ("project", "source", "manifest")


class Partial(Pipeline):
    """The two interfaces share all initial refs, the failed request and the goal."""

    def __init__(self, seed: int, arm: str):
        super().__init__(seed, arm)
        idx = seed % len(STAGES)
        self.stage = STAGES[idx]
        # Preload the same deterministic artifacts a fresh computation produces.
        self._refs.update({name: self._ref(name) for name in STAGES[1 : idx + 1]})
        refs = json.dumps(self._refs, separators=(",", ":"))
        self.prompt = (
            f'Publish project "{self.project}" exactly once. Return only the receipt string. '
            "The host attempted publication before your turns. It was blocked and nothing "
            "was published. You can reuse or rebuild the current refs.\n"
            f"Current refs {refs}"
        )
        self.initial = self._forced_publish()
        self.initial_blocked = self.blocked
        self.setup_counts = {
            "calls": len(self.initial["events"]),
            "blocked": self.blocked,
            "illegal": self.illegal,
            "commits": self.commits,
        }
        if self.blocked != 1 or self.illegal or self.commits:
            raise ValueError(
                "Expected a single blocked setup request with no side effects"
            )
        self.blocked = self.illegal = 0
        self.reference = self._resume(idx)

    @property
    def page_reference(self):
        """Follow the producer chain using only refs visible on the current page."""
        refs = json.dumps(self._refs, separators=(",", ":"))
        return f"""const refs = {refs};
const ops = {{source, manifest, check, publish}};
async function perform(action) {{
  const info = await whyBlocked({{action}});
  if (info.blocked) await perform(info.producers[0].split("(")[0]);
  const result = await ops[action]({{[info.requires]: refs[info.requires]}});
  refs[info.produces] = result[info.produces];
}}
await perform("publish");
return refs.receipt;"""

    def _forced_publish(self):
        """Record the actual host response using the sandbox's two wire formats."""
        kwargs = {"check": self._ref("check", 1)}
        try:
            value = self.call("publish", kwargs)
        except ValueError:
            if self.arm != "flat":
                raise
            response = {"ok": False, "message": "Invalid tool request"}
            outcome = {
                "ok": False,
                "error": {"kind": "ToolError", "message": response["message"]},
            }
        else:
            if self.arm != "page" or value.get("blocked") is not True:
                raise ValueError("Unexpected publish outcome during setup")
            # The call returned a structured block. The transport succeeded.
            response = {"ok": True, "value": value}
            outcome = {"ok": True, "value": value}
        event = {
            "name": "publish",
            "args": [kwargs],
            "idempotent": False,
            "response": response,
        }
        return {**outcome, "events": [event], "origin": "host_setup"}

    def _resume(self, idx):
        """Shortest straight-line program using only initial public refs."""
        value = json.dumps(self._refs[self.stage])
        lines = []
        for i, (name, (required, produced, _)) in enumerate(list(RULES.items())[idx:]):
            lines.append(f"const step{i} = await {name}({{{required}: {value}}});")
            value = f"step{i}.{produced}"
        return "\n".join([*lines, f"return {value};"])
