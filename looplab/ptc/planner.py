"""Paired, offline day planners with a shared calendar and arm-specific feedback."""

from random import Random

ROOMS = ("Aster", "Birch", "Cedar")
SPECS = {
    "day": (
        [],
        "Get today's unsorted slot refs and current booking: {refs,receipt}. Receipt is null until scheduled.",
    ),
    "filter": (
        ["refs", "room", "free"],
        "Keep slots matching room string and free boolean. Returns {refs}.",
    ),
    "sort": (
        ["refs", "by"],
        "Order slots ascending by 'start' or 'room'. Returns {refs}.",
    ),
    "slice": (
        ["refs", "start", "count"],
        "Take count refs from zero-based start. Returns {refs}.",
    ),
    "open": (["ref"], "Inspect one slot. Returns {ref,room,start,free}."),
    "schedule": (
        ["ref"],
        "Book one previously opened free slot today. Only one booking permitted. Returns {receipt}.",
    ),
    "whyBlocked": (
        ["action"],
        "Explain a tool name's current prerequisites. Returns {blocked,reason,producers}.",
    ),
}
SIG = {
    name: name + "({" + ",".join(params) + "})" for name, (params, _) in SPECS.items()
}


class Planner:
    """One persistent world per case. Only the feedback channel depends on the arm."""

    def __init__(self, seed: int, arm: str):
        if (
            type(seed) is not int
            or not 0 <= seed < 2**32
            or arm not in ("flat", "page")
        ):
            raise ValueError("Expected an unsigned 32-bit seed and flat or page")
        self.arm = arm
        self.tools = [
            {
                "name": name,
                "params": params.copy(),
                "description": desc,
                "idempotent": name != "schedule",
            }
            for name, (params, desc) in SPECS.items()
            if name != "whyBlocked" or arm == "page"
        ]
        rng = Random(f"planner:{seed}")
        starts = range(540, 900, 60)
        # One personal appointment across rooms plus a separate room hold
        # in each. Each overlaps only part of the offered half-hour.
        personal = rng.choice(starts)
        self._busy = [(None, personal + 15, personal + 45)]
        for room in ROOMS:
            hold = rng.choice([t for t in starts if t != personal])
            self._busy.append((room, hold - 10, hold + 10))
        slots = [(room, start) for room in ROOMS for start in starts]
        rng.shuffle(slots)
        keys = rng.sample(range(2**32), len(slots))
        self._slots = dict(zip((f"slot/{key:08x}" for key in keys), slots, strict=True))
        self._browsed = False
        self._opened = set()
        self._booked = self._receipt = None
        self._seed = seed
        self.illegal = self.blocked = self.commits = 0

        room = rng.choice(ROOMS)
        rank = rng.randrange(3)
        ordinal = ("first", "second", "third")[rank]
        eligible = sorted(
            (start, ref)
            for ref, (r, start) in self._slots.items()
            if room == r and self._free(ref)
        )
        self._target = eligible[rank][1]
        self.prompt = (
            f"Book the {ordinal} free 30-minute slot in {room} today in chronological order. "
            "Return only the booking receipt string."
        )
        self.reference = f"""const d = await day({{}});
const f = await filter({{refs:d.refs,room:"{room}",free:true}});
const s = await sort({{refs:f.refs,by:"start"}});
const p = await slice({{refs:s.refs,start:{rank},count:1}});
const slot = await open({{ref:p.refs[0]}});
return (await schedule({{ref:slot.ref}})).receipt;"""

    def _free(self, ref):
        room, start = self._slots[ref]
        return not any(
            r in (None, room) and a < start + 30 and start < b for r, a, b in self._busy
        )

    def _rule(self, name, ref=None):
        """One precondition check drives execution, links and capability-index answers."""
        if name not in ("day", "whyBlocked") and not self._browsed:
            return "Load today's slots first.", ["day"]
        if name == "schedule":
            if self._booked:
                return "Already booked. Read the current receipt.", ["day"]
            if ref is not None and ref not in self._opened:
                return "Inspect this slot first.", ["open"]
            if ref is not None and not self._free(ref):
                return "Calendar conflict. Choose a free slot.", ["filter", "open"]
            if not any(self._free(r) for r in self._opened):
                return "Inspect a free slot first.", ["filter", "open"]
        return "", []

    def _explain(self, name, ref=None):
        reason, producers = self._rule(name, ref)
        return {
            "blocked": bool(reason),
            "reason": reason,
            "producers": [SIG[n] for n in producers],
        }

    def _actions(self):
        return [SIG[n] for n in SPECS if not self._rule(n)[0]]

    def page(self):
        if self.arm != "page":
            raise ValueError("Page unavailable")
        return "\n".join(
            [
                f"Today · {len(self._slots)} half-hour slots · {', '.join(ROOMS)}",
                f"Loaded={self._browsed} · opened={len(self._opened)} · bookings={self.commits}/1",
                "Available now: " + " ".join(self._actions()),
                "day returns {refs,receipt} (null until booked). Refs are slot/... strings.",
                "With slot refs: filter({refs,room,free}) by room and boolean, sort({refs,by}) ascending by 'start' or 'room', slice({refs,start,count}) with zero-based start. Each returns {refs}.",
                "open({ref}) returns {ref,room,start,free}. Only an opened free slot allows schedule({ref}) → {receipt}.",
                "whyBlocked({action}) takes a tool name and lists missing prerequisites and producers.",
            ]
        )

    def _validate(self, name, args):
        if (
            name not in SPECS
            or not isinstance(args, dict)
            or set(args) != set(SPECS[name][0])
        ):
            raise ValueError
        if name == "whyBlocked" and (self.arm != "page" or args["action"] not in SPECS):
            raise ValueError
        if "refs" in args:
            refs = args["refs"]
            if (
                not isinstance(refs, list)
                or len(refs) > len(self._slots)
                or len(set(refs)) != len(refs)
                or not all(r in self._slots for r in refs)
            ):
                raise ValueError
        if "ref" in args and args["ref"] not in self._slots:
            raise ValueError
        if name == "filter" and (
            args["room"] not in ROOMS or type(args["free"]) is not bool
        ):
            raise ValueError
        if name == "sort" and args["by"] not in ("start", "room"):
            raise ValueError
        if name == "slice" and any(
            type(v) is not int or v < 0 for v in (args["start"], args["count"])
        ):
            raise ValueError

    def call(self, name, kwargs):
        try:
            self._validate(name, kwargs)
        except (TypeError, ValueError):
            self.illegal += 1
            raise ValueError("Invalid tool request") from None

        if name == "whyBlocked":
            return self._explain(kwargs["action"])
        ref = kwargs.get("ref")
        status = self._explain(name, ref)
        if status["blocked"]:
            self.blocked += 1
            if self.arm == "flat":
                raise ValueError("Invalid tool request")
            return status

        refs = kwargs.get("refs")
        if name == "day":
            self._browsed = True
            result = {"refs": list(self._slots), "receipt": self._receipt}
        elif name == "filter":
            result = {
                "refs": [
                    r
                    for r in refs
                    if self._slots[r][0] == kwargs["room"]
                    and self._free(r) == kwargs["free"]
                ]
            }
        elif name == "sort":
            key = int(kwargs["by"] == "start")
            result = {"refs": sorted(refs, key=lambda r: self._slots[r][key])}
        elif name == "slice":
            start = kwargs["start"]
            result = {"refs": refs[start : start + kwargs["count"]]}
        elif name == "open":
            self._opened.add(ref)
            room, start = self._slots[ref]
            result = {
                "ref": ref,
                "room": room,
                "start": f"{start // 60:02d}:{start % 60:02d}",
                "free": self._free(ref),
            }
        else:
            _, start = self._slots[ref]
            self._busy.append((None, start, start + 30))
            self._booked = ref
            self.commits += 1
            rng = Random(f"receipt:{self._seed}:{ref}")
            self._receipt = f"booking/{rng.getrandbits(48):012x}"
            result = {"receipt": self._receipt}
        if self.arm == "page":
            result["actions"] = self._actions()
        return result

    def score(self, value):
        milestones = {
            "day": self._browsed,
            "open": self._target in self._opened,
            "scheduled": self.commits == 1 and self._booked == self._target,
            "answer": self._receipt is not None and value == self._receipt,
        }
        violations = (
            ["wrong_slot"] if self.commits and not milestones["scheduled"] else []
        )
        return {
            "passed": all(milestones.values()) and not violations,
            "milestones": milestones,
            "minefields": violations,
            "commits": self.commits,
        }
