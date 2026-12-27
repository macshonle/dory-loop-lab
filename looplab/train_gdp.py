"""Opt-in fused GPU trainer. Keep the hashed reference trainer unchanged."""

from contextlib import ExitStack
import json
from pathlib import Path

import torch

from . import train
from .backbone import Dory
from .fetch import digest


def backend():
    return {
        "implementation": "serial-fp32-nvrtc",
        "source": {
            name: digest(Path(__file__).with_name(name))
            for name in ("train_gdp.py", "gdp_cuda.py", "gdp.cu")
        },
    }


def check_args(args):
    if args.tiny or args.device == "cpu" or args.batch != 1 or args.data is None:
        raise ValueError("Use batch-one CUDA data with this trainer")
    if not args.checkpoint or args.mode not in (
        "static", "separate", "pool", "shared", "pass_router", "s0"
    ):
        raise ValueError("Use a supported checkpointed GDP mode")
    if args.resume:
        summary = json.loads((args.out / "summary.json").read_text(encoding="utf8"))
        saved = torch.load(
            args.out / "last.pt", weights_only=True, mmap=True, map_location="cpu"
        )["summary"]
        if saved != summary or summary["hardware"].get("gdp_cuda") != backend():
            raise ValueError("Different or missing GDP backend. Start a fresh comparison.")


def main(argv=None):
    args = train.parse(argv)
    check_args(args)
    if not hasattr(torch.cuda, "_compile_kernel") or torch.version.hip:
        raise RuntimeError("This opt-in path needs a CUDA build with torch.cuda._compile_kernel")
    from .gdp_cuda import fused

    rows, _, _ = train.data_arrays(args.data, args.valid_windows)
    if rows.size(1) != 65:
        raise ValueError("The fused trainer is validated for 64-target windows")
    runtime = backend()
    reference_hardware = train.hardware

    def hardware(device):
        info = reference_hardware(device)
        # The explicit device ordinal also keeps reference-only --resume
        # (which expects 'cuda') from silently accepting a fused checkpoint.
        info.update(device=f"cuda:{torch.cuda.current_device()}", gdp_cuda=runtime)
        return info

    with ExitStack() as stack:
        class CheckedDory:
            @staticmethod
            @torch.no_grad()
            def from_folder(folder, device):
                model = Dory.from_folder(folder, device)
                ids = train.inputs(rows[:1], args.bos).to(device)
                baseline = model(ids)
                stack.enter_context(fused(model))
                actual = model(ids)
                if not torch.equal(baseline.view(torch.uint8), actual.view(torch.uint8)):
                    raise ValueError("Fused GDP changed first-window frozen logits")
                print("Verified bitwise K4 parity against reference", flush=True)
                return model

        # This is a single-process CLI. Scope the two dependencies to this
        # invocation so the original optimizer, data, parity and saves run as is.
        stack.callback(setattr, train, "Dory", train.Dory)
        stack.callback(setattr, train, "hardware", train.hardware)
        train.Dory = CheckedDory
        train.hardware = hardware
        train.run(args)


if __name__ == "__main__":
    main()
