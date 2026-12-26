"""Change how strongly rho3 or linear input features are learned, partway through training.

All arms of a group branch from one shared run at ``change_step``. An arm multiplies a
feature family by a factor in the forward pass and divides the stored embeddings by the
same factor, so the outputs are unchanged at that moment and only later learning differs.
Every arm, including the one with no change, restarts the optimizer there.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .model import per_model_quotient_accuracy
from .multisplit import Run, load_protocol, time_run, train_run
from .representations import real_isotypic_blocks

DEFAULT_PROTOCOL = Path(__file__).resolve().parents[2] / "protocols" / "BALANCE_PROTOCOL.json"


def feature_projectors(group) -> tuple[np.ndarray, np.ndarray]:
    """Projectors onto the rho3 (rank 18) and nontrivial linear (rank 8) input features."""
    rho3 = sum(p for name, p in real_isotypic_blocks(group).items() if name.startswith("rho3"))
    n = group.order
    return rho3, np.eye(n) - np.ones((n, n)) / n - rho3


def scaling(group, rho3: float, linear: float) -> np.ndarray:
    p_rho3, p_linear = feature_projectors(group)
    return np.eye(group.order) + (rho3 - 1) * p_rho3 + (linear - 1) * p_linear


class BalanceRun(Run):
    def __init__(self, group_name: str, arm: str, protocol: dict, protocol_sha256: str, device: str):
        super().__init__(group_name, protocol, protocol_sha256, device)
        self.settings["arm"] = arm
        factors = protocol["design"]["arms"][arm]
        self.change_step = protocol["training"]["change_step"]
        self.changed = False
        self.quotient_labels = self.quotients[0]

        def tensor(a):
            return torch.tensor(a, dtype=torch.float32, device=device)

        self.scale = tensor(scaling(self.group, factors["rho3"], factors["linear"]))
        self.unscale = tensor(scaling(self.group, 1 / factors["rho3"], 1 / factors["linear"]))
        self.p_rho3 = tensor(feature_projectors(self.group)[0])

    def input_tables(self):
        left, right = super().input_tables()
        return (self.scale @ left, self.scale @ right) if self.changed else (left, right)

    @torch.no_grad()
    def apply_change(self):
        self.model.left_embedding.copy_(self.unscale @ self.model.left_embedding)
        self.model.right_embedding.copy_(self.unscale @ self.model.right_embedding)
        self.changed = True
        self.opt = self.new_optimizer()

    def step(self):
        if self.step_count == self.change_step and not self.changed:
            self.apply_change()
        super().step()

    def extra_measures(self) -> dict:
        left, right = self.input_tables()
        without = self.model(self.x, self.y, effective_override=(left - self.p_rho3 @ left, right - self.p_rho3 @ right))
        rho3 = sum(((self.p_rho3 @ t) ** 2).sum((1, 2)) for t in (left, right))
        total = sum(((t - t.mean(1, keepdim=True)) ** 2).sum((1, 2)) for t in (left, right))
        return {
            "quotient_without_rho3": per_model_quotient_accuracy(without, self.labels, self.test_mask, self.quotient_labels),
            "rho3_energy": rho3 / total,
        }

    def restore(self, payload: dict):
        super().restore(payload)
        self.changed = self.step_count > self.change_step

    def branch_from(self, payload: dict):
        """Start this arm from the shared run saved at the change step."""
        shared = {**payload["settings"], "arm": self.settings["arm"]}
        if payload["step"] != self.change_step:
            raise ValueError(f"The shared run is at step {payload['step']}, not {self.change_step}")
        self.restore({**payload, "settings": shared})


def train_arm(group_name: str, arm: str, protocol: dict, protocol_sha256: str, out_dir: str | Path,
              device: str = "cpu", steps: int | None = None, verbose: bool = True) -> Path:
    """Train one arm, first training the group's shared run if it is missing."""
    root = Path(out_dir) / group_name
    change = protocol["training"]["change_step"]
    shared = root / "shared" / "progress.pt"
    run = BalanceRun(group_name, arm, protocol, protocol_sha256, device)
    if not (root / arm / "progress.pt").exists():
        train_run(BalanceRun(group_name, "none", protocol, protocol_sha256, device),
                  root / "shared", f"{group_name} shared", change, verbose)
        run.branch_from(torch.load(shared, map_location=device, weights_only=False))
    return train_run(run, root / arm, f"{group_name} {arm}", steps, verbose)


def benchmark(protocol: dict, protocol_sha256: str, device: str, steps: int = 1500, warmup: int = 200) -> float:
    run = BalanceRun("H27", "rho3_up", protocol, protocol_sha256, device)
    run.apply_change()
    return time_run(run, steps, warmup)


def total_steps(protocol: dict) -> int:
    t, d = protocol["training"], protocol["design"]
    return len(d["groups"]) * (t["change_step"] + len(d["arms"]) * (t["steps"] - t["change_step"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    ap.add_argument("--groups", nargs="+")
    ap.add_argument("--arms", nargs="+")
    ap.add_argument("--out-dir", default="results/balance")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--benchmark", action="store_true", help="time the full-size run and exit")
    args = ap.parse_args()
    protocol, digest = load_protocol(args.protocol)
    if args.benchmark:
        per_step = benchmark(protocol, digest, args.device)
        print(f"{per_step * 1000:.2f} ms per step; about {per_step * total_steps(protocol) / 3600:.1f} hours in all")
        return
    for group in args.groups or protocol["design"]["groups"]:
        for arm in args.arms or protocol["design"]["arms"]:
            print("saved", train_arm(group, arm, protocol, digest, args.out_dir, args.device), flush=True)


if __name__ == "__main__":
    main()
