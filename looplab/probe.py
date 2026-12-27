"""Check BF16 hardware, data integrity and last-token Dory outputs."""

import argparse
import json
import time
from pathlib import Path

import torch

from .backbone import Dory
from .fetch import DEFAULT, verify

IDS = [1, 112, 1024, 43, 900, 11]
# MLX BF16, last position. The top two are nearly tied at one pass.
REFERENCE = {
    1: {1010: 15.0, 11: 14.9375, 1124: 12.25},
    4: {1010: 15.8125, 11: 13.75, 1161: 10.3125},
}


def hardware(device):
    info = {
        "device": device,
        "torch": str(torch.__version__),
        "cuda_build": torch.version.cuda,
    }
    if device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "A CUDA-enabled PyTorch build and GPU with BF16 support are required"
            )
        props = torch.cuda.get_device_properties(0)
        info.update(
            name=props.name,
            total_bytes=props.total_memory,
            free_bytes=torch.cuda.mem_get_info()[0],
        )
    return info


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    print(json.dumps(hardware(args.device)), flush=True)
    verify(args.model)
    model = Dory.from_folder(args.model, args.device)
    tokens = torch.tensor([IDS], device=args.device)
    scores = []
    for passes, ref in REFERENCE.items():
        start = time.perf_counter()
        out = model(tokens, passes=passes)[0, -1].float().cpu()
        err = max(abs(out[k].item() - v) for k, v in ref.items())
        vals, ids = out.topk(5)
        ok = (
            bool(torch.isfinite(out).all())
            and err < 1
            and set(ids[:2].tolist()) == {1010, 11}
        )
        scores.append(ok)
        print(
            json.dumps(
                {
                    "passes": passes,
                    "ids": ids.tolist(),
                    "values": vals.tolist(),
                    "max_anchor_error": err,
                    "seconds": time.perf_counter() - start,
                    "smoke_ok": ok,
                }
            ),
            flush=True,
        )
    if not all(scores):
        raise SystemExit(
            "Investigate BF16 differences before training. See reports/MAC.md."
        )


if __name__ == "__main__":
    main()
