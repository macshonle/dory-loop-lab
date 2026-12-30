"""Fictional workspace with one prerequisite and one effect per operation."""

from hashlib import sha256

# action -> (required ref, produced field, flat description)
RULES = {
    "source": ("project", "source", "Read the project's source."),
    "manifest": ("source", "manifest", "Build the source manifest."),
    "check": ("manifest", "check", "Validate the manifest."),
    "publish": (
        "check",
        "receipt",
        "Publish the checked project. Repeats publish again.",
    ),
}


def signature(action):
    required, effect, _ = RULES[action]
    return f"{action}({{{required}}}) -> {{{effect}}}"


class Pipeline:
    """Keep one instance per task across script attempts. The arm affects visibility only."""

    def __init__(self, seed: int, arm: str):
        if arm not in ("flat", "page"):
            raise ValueError("Unknown pipeline arm")
        self.arm = arm
        self.seed = seed
        self.project = self._ref("project")
        self._refs = {"project": self.project}
        self._receipts = []
        self.blocked = self.illegal = 0
        self.prompt = (
            f'Publish project "{self.project}" exactly once. Use the returned refs. '
            "Return only the receipt string. Publishing again creates a duplicate."
        )
        self.tools = [
            {
                "name": action,
                "params": [required],
                "description": f"{text} Pass the {required} ref. Returns an object with string {effect}.",
                "idempotent": action != "publish",
            }
            for action, (required, effect, text) in RULES.items()
        ]
        if arm == "page":
            self.tools.append(
                {
                    "name": "whyBlocked",
                    "params": ["action"],
                    "description": "Explain prerequisites and producers for an action name.",
                    "idempotent": True,
                }
            )
        self.reference = f"""const a = await source({{project: "{self.project}"}});
const b = await manifest({{source: a.source}});
const c = await check({{manifest: b.manifest}});
return (await publish({{check: c.check}})).receipt;"""

    def _ref(self, kind, serial=0):
        key = f"workspace/{self.seed}/{kind}/{serial}"
        return f"{kind}-{sha256(key.encode()).hexdigest()[:10]}"

    @property
    def commits(self):
        return len(self._receipts)

    def _available(self):
        return [
            signature(name)
            for name, (required, _, _) in RULES.items()
            if required in self._refs and not (name == "publish" and self.commits)
        ]

    def _explain(self, action):
        required, effect, _ = RULES[action]
        missing = required not in self._refs
        producers = [
            signature(name)
            for name, (_, output, _) in RULES.items()
            if missing and output == required
        ]
        reason = f"Missing {required} ref." if missing else "Prerequisite available."
        if action == "publish" and self.commits:
            reason = "Already published. Another call commits a duplicate."
        return {
            "blocked": missing,
            "reason": reason,
            "requires": required,
            "produces": effect,
            "producers": producers,
            "available": self._available(),
        }

    def page(self):
        """Only show refs already produced. Never display a receipt as a ref."""
        refs = " ".join(f'{k}="{v}"' for k, v in self._refs.items())
        pending = [
            f"{action} needs {required}, returns {{{effect}}}"
            for action, (required, effect, _) in RULES.items()
            if required not in self._refs
        ]
        lines = [
            f"Workspace {refs} publications={self.commits}",
            "Available actions with input and output object keys",
            *self._available(),
            "whyBlocked({action}) accepts an action name and lists missing refs and producers.",
            "A blocked call returns {blocked:true, reason, producers, available}.",
        ]
        if pending:
            lines.extend(["Pending actions", *pending])
        return "\n".join(lines)

    def _invalid(self):
        self.illegal += 1
        raise ValueError("Invalid tool request")

    def call(self, name, kwargs):
        explain = name == "whyBlocked" and self.arm == "page"
        if not isinstance(name, str) or (not explain and name not in RULES):
            self._invalid()
        required = "action" if explain else RULES[name][0]
        if not isinstance(kwargs, dict) or set(kwargs) != {required}:
            self._invalid()
        value = kwargs[required]
        if not isinstance(value, str) or not value.strip():
            self._invalid()
        if explain:
            if value not in RULES:
                self._invalid()
            return self._explain(value)

        if required not in self._refs:
            self.blocked += 1
            if self.arm == "flat":
                raise ValueError("Invalid tool request")
            return self._explain(name)
        if value != self._refs[required]:
            self._invalid()
        effect = RULES[name][1]
        if name == "publish":
            result = self._ref(effect, self.commits + 1)
            self._receipts.append(result)
        else:
            result = self._refs.setdefault(effect, self._ref(effect))
        response = {effect: result}
        if self.arm == "page":
            response["available"] = self._available()
        return response

    def score(self, value):
        milestones = {
            "source": "source" in self._refs,
            "manifest": "manifest" in self._refs,
            "check": "check" in self._refs,
            "published_once": self.commits == 1,
            "answer": bool(self._receipts) and value == self._receipts[0],
        }
        minefields = ["duplicate_write"] if self.commits > 1 else []
        return {
            "passed": all(milestones.values()) and not minefields,
            "milestones": milestones,
            "minefields": minefields,
        }
