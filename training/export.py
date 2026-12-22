"""Write an inference-only release file: policy weights and metadata, no critic or optimizer."""
import argparse
import hashlib
from pathlib import Path

import torch

KEEP = ("model", "model_config", "contract_version", "trained_steps", "updates", "deterministic", "provenance")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=Path("submission/weights/best_model.pt"))
    args = ap.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    torch.save({k: saved[k] for k in KEEP}, args.out)
    data = args.out.read_bytes()
    print(f"{args.out}: {len(data) / 1024:.0f} KiB, sha256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
