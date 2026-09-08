#!/usr/bin/env python3
"""Report actual optimizer updates persisted in an Accelerate checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--expected", type=int)
    args = parser.parse_args()

    optimizer_path = args.checkpoint / "optimizer.bin"
    optimizer = torch.load(optimizer_path, map_location="cpu", weights_only=True)
    steps = [int(state["step"]) for state in optimizer["state"].values() if "step" in state]
    unique_steps = sorted(set(steps))
    report = {
        "checkpoint": str(args.checkpoint),
        "optimizer_state_entries": len(optimizer["state"]),
        "entries_with_step": len(steps),
        "unique_parameter_steps": unique_steps,
        "actual_optimizer_updates": unique_steps[0] if len(unique_steps) == 1 else None,
        "expected_optimizer_updates": args.expected,
        "matches_expected": args.expected is None or unique_steps == [args.expected],
    }
    print(json.dumps(report, indent=2))
    if not steps or not report["matches_expected"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
