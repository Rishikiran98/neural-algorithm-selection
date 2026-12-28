"""Repeat the multi-split training at other widths and training fractions.

Each condition of ``protocols/GENERALITY_PROTOCOL.json`` changes one training
setting. Everything else is the code of ``algoselect.multisplit``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .multisplit import Run, load_protocol, time_run, train_group

DEFAULT_PROTOCOL = Path(__file__).resolve().parents[2] / "protocols" / "GENERALITY_PROTOCOL.json"


def cell_protocol(protocol: dict, condition: str, group: str) -> dict:
    """The protocol as ``multisplit`` expects it, for one group in one condition."""
    changes = {k: v for k, v in protocol["design"]["conditions"][condition].items() if k != "label"}
    unknown = set(changes) - set(protocol["training"])
    if unknown:
        raise ValueError(f"Unknown training settings in {condition}: {sorted(unknown)}")
    training = {**protocol["training"], **changes, "steps": protocol["training"]["steps"][group]}
    return {**protocol, "training": training}


def train_cell(group: str, condition: str, protocol: dict, protocol_sha256: str, out_dir: str | Path,
               device: str = "cpu", steps: int | None = None, verbose: bool = True) -> Path:
    if verbose:
        print(f"== {protocol['design']['conditions'][condition]['label']} ==", flush=True)
    return train_group(group, cell_protocol(protocol, condition, group), protocol_sha256,
                       Path(out_dir) / condition, device, steps, verbose)


def estimate_hours(protocol: dict, protocol_sha256: str, device: str, steps: int = 1000, warmup: int = 100) -> dict:
    """Hours per condition, from timing one full-size run of each."""
    total = sum(protocol["training"]["steps"][g] for g in protocol["design"]["groups"])
    hours = {}
    for c in protocol["design"]["conditions"]:
        run = Run("H27", cell_protocol(protocol, c, "H27"), protocol_sha256, device)
        hours[c] = time_run(run, steps, warmup) * total / 3600
    return hours


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    ap.add_argument("--conditions", nargs="+", help="default: every condition in the protocol")
    ap.add_argument("--groups", nargs="+", help="default: every group in the protocol")
    ap.add_argument("--out-dir", default="results/generality")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--benchmark", action="store_true", help="estimate the full running time and exit")
    args = ap.parse_args()
    protocol, digest = load_protocol(args.protocol)
    if args.benchmark:
        hours = estimate_hours(protocol, digest, args.device)
        for c, h in hours.items():
            print(f"{c}: {h:.1f} hours")
        print(f"total: {sum(hours.values()):.1f} hours")
        return
    for c in args.conditions or protocol["design"]["conditions"]:
        for g in args.groups or protocol["design"]["groups"]:
            print("saved", train_cell(g, c, protocol, digest, args.out_dir, args.device), flush=True)


if __name__ == "__main__":
    main()
