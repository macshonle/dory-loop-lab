"""Local serial runner for the Aim 2 Stage A plans. Never schedules Stage B."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import aim_execution, aim_schedule as plan
from .fetch import digest

CHILD = """
import sys,runpy,torch
torch.cuda.set_per_process_memory_fraction(0.84, 0)
sys.argv=sys.argv[1:]
runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
"""


def run(label, module, args, *, cuda=True):
    """Skip only matching successful invocations on the same source."""
    folder = plan.ROOT / ("timing" if cuda else "cpu")
    folder.mkdir(parents=True, exist_ok=True)
    module_path = Path(__file__).with_name(module + ".py")
    cmd = [sys.executable, "-B", "-u", *(["-c", CHILD] if cuda else ["-m"]),
           "looplab." + module, *[str(x).replace(chr(92), "/") for x in args]]
    identity = dict(args=cmd[cmd.index("looplab." + module):], source=digest(module_path))
    dest = folder / (label + ".json")
    if dest.exists():
        info = plan.read(dest)
        if identity != info["identity"] or info["code"]:
            raise ValueError("Changed command or source " + label)
        return info
    env = dict(os.environ, PYTHONUTF8="1", PYTHONHASHSEED="37", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="0" if cuda else "")
    log = folder / (label + ".log")
    print("START", label, flush=True)
    start = time.monotonic()
    for attempt in range(3):
        with log.open("ab") as output:
            p = subprocess.run(cmd, stdout=output, stderr=subprocess.STDOUT, env=env)
        if p.returncode == 0:
            break
        # A worker infrastructure timeout invalidates a replay. Retry the same
        # immutable journal from scratch. Never retry a scored model failure.
        if cuda or "WallTimeout" not in log.read_text(encoding="utf8")[-1500:]:
            raise RuntimeError(f"Check {log}")
    p.check_returncode()
    info = dict(seconds=time.monotonic()-start, attempts=attempt+1, identity=identity, code=0)
    dest.write_text(json.dumps(info, indent=2), encoding="utf8")
    print("DONE", label, info["seconds"], flush=True)
    return info


def cpu(label, module, args):
    return run(label, module, args, cuda=False)


def controls(gpu):
    """Keep the original B1 Joint control as well as individually tuned components."""
    data = plan.read(plan.ROOT / "a2.json")
    for mode in ("long", "reset"):
        group = data["k4"][mode]
        group["decoupled"] = [
            plan.fit(gpu, "k4", mode, "s0-D", seed, overrides={"d": "1e-3"})
            for seed in plan.SEEDS
        ]
        archive = plan.read(Path("runs/b08/context.json"))[mode]
        for arm in plan.BASE:
            for r in archive[arm]:
                if digest(Path(r["path"]) / "last.pt") != r["checkpoint"]:
                    raise ValueError("Changed Qwen control")
            data["qwen"][mode][arm] = archive[arm]
    plan.save("a2-controls", data)


def extra(gpu):
    data = plan.read(plan.ROOT / "a2-controls.json")
    for system, backbone in (("k4", "dory"), ("qwen", "qwen")):
        args = [backbone]
        for mode in ("long", "reset"):
            for arm, fits in data[system][mode].items():
                for rec in fits:
                    args.extend(["--fit", f"{mode}-{arm}-{rec['seed']}", rec["path"]])
        target = plan.ROOT / "extra" / (backbone + ".json")
        gpu("extra-" + backbone, "aim_extra", [*args, "--out", target])


def stages(names, gpu=run):
    for action in names:
        print("STAGE", action, time.asctime(), flush=True)
        if action == "gate":
            for model in ("dory", "qwen"):
                gpu(model + "-gate", "aim_" + model + "_gate",
                    ["--out", plan.ROOT / (model + "-gate.json")])
            plan.gates()
        elif action in ("a1", "a2"):
            getattr(plan, action)(gpu)
        elif action == "controls":
            controls(gpu)
        elif action == "extra":
            extra(gpu)
        elif action == "a3":
            aim_execution.schedule(gpu, cpu)
        else:
            raise ValueError(action)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actions", nargs="+", choices=("gate", "a1", "a2", "controls", "extra", "a3"))
    stages(parser.parse_args().actions)


if __name__ == "__main__":
    main()
