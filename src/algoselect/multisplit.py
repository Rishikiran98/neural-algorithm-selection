"""Train every split x initialization combination of a frozen protocol.

One process trains one group. The model, loss and optimizer are those of
``algoselect.train``; this module adds independent splits, grouping controls
and a run that can stop and resume at any point.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .data import composition_dataset, make_split_masks
from .groups import FiniteGroup, make_group
from .model import EnsembleGroupMLP, per_model_losses

DEFAULT_PROTOCOL = Path(__file__).resolve().parents[2] / "protocols" / "MULTISPLIT_PROTOCOL.json"


def load_protocol(path: str | Path = DEFAULT_PROTOCOL) -> tuple[dict, str]:
    """Return the protocol and its SHA-256, checking the recorded hash if present."""
    path = Path(path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    recorded = path.with_suffix(".sha256")
    if recorded.exists() and recorded.read_text().split()[0] != digest:
        raise ValueError(f"{path.name} does not match the hash in {recorded.name}")
    return json.loads(raw), digest


def order3_subgroups(group: FiniteGroup) -> list[tuple]:
    subgroups = {
        frozenset((group.identity, g, group.mul(g, g)))
        for g in group.elements
        if group.element_order(g) == 3
    }
    return sorted((tuple(sorted(s, key=group.index.get)) for s in subgroups),
                  key=lambda s: [group.index[g] for g in s])


def coset_labels(group: FiniteGroup, subgroup) -> list[int]:
    labels: dict = {}
    for g in group.elements:
        if g not in labels:
            label = len(set(labels.values()))
            for h in subgroup:
                labels[group.mul(g, h)] = label
    return [labels[g] for g in group.elements]


def quotient_partitions(group: FiniteGroup) -> list[list[int]]:
    """The center's cosets, or every order-3 quotient when the group is abelian."""
    center = group.center()
    if len(center) < group.order:
        return [list(group.center_quotient_labels())]
    return [coset_labels(group, s) for s in order3_subgroups(group)]


def random_partitions(order: int, seeds) -> list[list[int]]:
    """Partitions of the elements into random triples."""
    out = []
    for seed in seeds:
        perm = torch.randperm(order, generator=torch.Generator().manual_seed(int(seed)))
        labels = torch.empty(order, dtype=torch.long)
        labels[perm] = torch.arange(order) // 3
        out.append(labels.tolist())
    return out


def grouped_accuracy(pred, targets, mask, partitions):
    """Held-out accuracy after mapping answers to groups: [models, partitions]."""
    correct = partitions[:, pred] == partitions[:, targets].unsqueeze(1)
    return ((correct & mask).sum(-1) / mask.sum(-1)).T.float()


def atomic_save(payload, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class Run:
    def __init__(self, group_name: str, protocol: dict, protocol_sha256: str, device: str):
        t, d = protocol["training"], protocol["design"]
        self.settings = {
            "group": group_name,
            "protocol_sha256": protocol_sha256,
            "training": {k: v for k, v in t.items() if k not in ("steps", "save_every")},
            "split_seeds": d["split_seeds"],
            "init_seeds": d["init_seeds"],
        }
        self.runs = [(s, i) for s in d["split_seeds"] for i in d["init_seeds"]]
        splits, inits = [s for s, _ in self.runs], [i for _, i in self.runs]
        self.group = make_group(group_name)
        self.x, self.y, self.labels = composition_dataset(self.group, device=device)
        n = len(self.runs)
        self.train_mask = make_split_masks(n, len(self.labels), t["train_fraction"], splits, device=device)
        self.test_mask = ~self.train_mask
        self.model = EnsembleGroupMLP(n, self.group.order, t["d_embed"], t["d_hidden"], inits, device=device)
        self.training = t
        self.opt = self.new_optimizer()
        seeds = protocol["measures"]["random_partition_seeds"]
        self.quotients = torch.tensor(quotient_partitions(self.group), device=device)
        self.randoms = torch.tensor(random_partitions(self.group.order, seeds), device=device)
        self.step_count = 0
        self.log: dict[str, list] = {k: [] for k in ("step", "train", "exact", "quotient", "random", "test_loss")}

    def new_optimizer(self):
        t = self.training
        return torch.optim.AdamW(self.model.parameters(), lr=t["lr"],
                                 weight_decay=t["weight_decay"], betas=tuple(t["betas"]))

    def input_tables(self):
        left, right, _ = self.model.effective_tables()
        return left, right

    def logits(self):
        return self.model(self.x, self.y, effective_override=self.input_tables())

    def step(self):
        self.opt.zero_grad(set_to_none=True)
        losses = per_model_losses(self.logits(), self.labels, self.train_mask)
        losses.sum().backward()  # summing keeps each model's own gradient
        self.opt.step()
        self.step_count += 1

    def extra_measures(self) -> dict:
        return {}

    @torch.no_grad()
    def record(self):
        logits = self.logits()
        pred = logits.argmax(-1)
        identity = torch.arange(self.group.order, device=pred.device).unsqueeze(0)
        values = {
            "train": grouped_accuracy(pred, self.labels, self.train_mask, identity)[:, 0],
            "exact": grouped_accuracy(pred, self.labels, self.test_mask, identity)[:, 0],
            "quotient": grouped_accuracy(pred, self.labels, self.test_mask, self.quotients),
            "random": grouped_accuracy(pred, self.labels, self.test_mask, self.randoms),
            "test_loss": per_model_losses(logits, self.labels, self.test_mask),
            **self.extra_measures(),
        }
        if not torch.isfinite(values["test_loss"]).all():
            raise FloatingPointError(f"Non-finite loss at step {self.step_count}")
        self.log["step"].append(self.step_count)
        for k, v in values.items():
            self.log.setdefault(k, []).append(v.cpu().numpy())

    def arrays(self) -> dict:
        return {k: np.array(v) for k, v in self.log.items()}

    def state(self) -> dict:
        return {"settings": self.settings, "step": self.step_count, "log": self.arrays(),
                "model": self.model.state_dict(), "optimizer": self.opt.state_dict()}

    def restore(self, payload: dict):
        if payload["settings"] != self.settings:
            raise ValueError("Saved progress was made with a different protocol or group")
        self.model.load_state_dict(payload["model"])
        self.opt.load_state_dict(payload["optimizer"])
        self.step_count = payload["step"]
        self.log = {k: list(v) for k, v in payload["log"].items()}

    @torch.no_grad()
    def snapshot(self, folder: Path):
        left, right = self.input_tables()
        unembed = self.model.w_u.transpose(1, 2)
        atomic_save({"step": self.step_count, "left": left.cpu().clone(), "right": right.cpu().clone(),
                     "unembedding": unembed.cpu().clone()}, folder / f"step_{self.step_count:07d}.pt")


def train_group(group_name: str, protocol: dict, protocol_sha256: str, out_dir: str | Path,
                device: str = "cpu", steps: int | None = None, verbose: bool = True) -> Path:
    """Train one group to ``steps``, resuming from saved progress. Returns the metrics file."""
    run = Run(group_name, protocol, protocol_sha256, device)
    return train_run(run, Path(out_dir) / group_name, group_name, steps, verbose)


def train_run(run: Run, folder: Path, label: str, steps: int | None = None, verbose: bool = True) -> Path:
    t = run.training
    steps = t["steps"] if steps is None else steps
    snapshots = folder / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    progress = folder / "progress.pt"
    if progress.exists():
        run.restore(torch.load(progress, map_location=run.x.device, weights_only=False))
        if verbose:
            print(f"{label}: resuming at step {run.step_count:,}", flush=True)
    start, start_time = run.step_count, time.time()
    while run.step_count < steps:
        run.step()
        s = run.step_count
        if s % t["log_every"] == 0 or s == steps:
            run.record()
        if s % t["snapshot_every"] == 0 or s == steps:
            run.snapshot(snapshots)
        if s % t["save_every"] == 0 or s == steps:
            atomic_save(run.state(), progress)
            if verbose:
                minutes = (time.time() - start_time) / 60
                left = minutes / (s - start) * (steps - s)
                print(f"{label}: step {s:,}/{steps:,}  exact {run.log['exact'][-1].mean():.3f}  "
                      f"quotient {run.log['quotient'][-1].max(1).mean():.3f}  "
                      f"{minutes:.1f} min, about {left:.0f} min left", flush=True)
    metrics = folder / "metrics.npz"
    tmp = folder / "metrics.tmp.npz"
    np.savez_compressed(tmp, runs=np.array(run.runs), settings=json.dumps(run.settings), **run.arrays())
    os.replace(tmp, metrics)
    return metrics


def benchmark(protocol: dict, protocol_sha256: str, device: str, steps: int = 1500, warmup: int = 200) -> float:
    """Seconds per training step at full size, including logging at the protocol's rate."""
    return time_run(Run("H27", protocol, protocol_sha256, device), steps, warmup)


def time_run(run: Run, steps: int = 1500, warmup: int = 200) -> float:

    def sync():
        if run.x.device.type == "cuda":
            torch.cuda.synchronize()

    for _ in range(warmup):
        run.step()
    sync()
    start = time.time()
    for i in range(1, steps + 1):
        run.step()
        if i % run.training["log_every"] == 0:
            run.record()
    sync()
    return (time.time() - start) / steps


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    ap.add_argument("--groups", nargs="+", help="default: every group in the protocol")
    ap.add_argument("--out-dir", default="results/multisplit")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, help="override the protocol's horizon (extension or smoke test)")
    ap.add_argument("--benchmark", action="store_true", help="time the full-size run and exit")
    args = ap.parse_args()
    protocol, digest = load_protocol(args.protocol)
    groups = args.groups or protocol["design"]["groups"]
    if args.benchmark:
        per_step = benchmark(protocol, digest, args.device)
        hours = per_step * protocol["training"]["steps"] * len(groups) / 3600
        print(f"{per_step * 1000:.2f} ms per step; {len(groups)} groups need about {hours:.1f} hours")
        return
    for group in groups:
        print("saved", train_group(group, protocol, digest, args.out_dir, args.device, args.steps), flush=True)


if __name__ == "__main__":
    main()
