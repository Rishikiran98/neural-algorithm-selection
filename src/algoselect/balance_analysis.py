"""Frozen analysis for protocols/BALANCE_PROTOCOL.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .balance import DEFAULT_PROTOCOL
from .multisplit import load_protocol
from .multisplit_analysis import holm, sign_flip_p, split_interval


def two_sided_p(diffs) -> float:
    """Exact two-sided sign-flip p-value for a mean difference from zero."""
    diffs = np.asarray(diffs, dtype=float)
    if np.allclose(diffs, 0):
        return 1.0
    return min(1.0, 2 * sign_flip_p(diffs if diffs.sum() > 0 else -diffs))


def run_table(path, protocol: dict, digest: str) -> pd.DataFrame:
    with np.load(path) as f:
        data = {k: f[k] for k in f.files}
    settings = json.loads(str(data["settings"]))
    if settings["protocol_sha256"] != digest:
        raise ValueError(f"{path} was produced under a different protocol")
    steps, horizon = data["step"], protocol["training"]["steps"]
    if len(steps) == 0 or steps[-1] < horizon:
        raise ValueError(f"{path} stops before step {horizon}")
    m = protocol["measures"]
    check = int(np.flatnonzero(steps == m["check_step"])[0])
    hit = data["exact"] >= m["threshold"] - 1e-9
    return pd.DataFrame({
        "group": settings["group"], "arm": settings["arm"],
        "split": data["runs"][:, 0], "init": data["runs"][:, 1],
        "success": hit.any(0).astype(float),
        "success_step": np.where(hit.any(0), steps[hit.argmax(0)], np.nan),
        "exact_at_check": data["exact"][check],
        "quotient_at_check": data["quotient"][check, :, 0],
        "final_exact": data["exact"][-1],
        "final_quotient": data["quotient"][-1, :, 0],
        "final_quotient_without_rho3": data["quotient_without_rho3"][-1],
        "final_rho3_energy": data["rho3_energy"][-1],
    })


def paired_difference(runs, group, arm, column) -> np.ndarray:
    means = runs[runs["group"] == group].groupby(["arm", "split"])[column].mean()
    return (means[arm].sort_index() - means["none"].sort_index()).to_numpy()


def analyze(runs: pd.DataFrame, protocol: dict) -> dict:
    groups, arms = protocol["design"]["groups"], list(protocol["design"]["arms"])
    rules = {p["id"]: p for p in protocol["tests"]}
    present = set(zip(runs["group"], runs["arm"]))
    summary = []
    for g in groups:
        for a in arms:
            if (g, a) not in present:
                continue
            d = runs[(runs["group"] == g) & (runs["arm"] == a)]
            row = {"group": g, "arm": a, "runs": len(d), "successes": int(d["success"].sum()),
                   "final_exact": float(d["final_exact"].mean()), "final_quotient": float(d["final_quotient"].mean())}
            if a != "none" and (g, "none") in present:
                diff = paired_difference(runs, g, a, "success")
                row["success_change"] = float(diff.mean())
                row["low"], row["high"] = split_interval(diff)
            summary.append(row)
    change = {(s["group"], s["arm"]): s.get("success_change") for s in summary}

    main = [(g, a) for g in groups for a in ("rho3_up", "rho3_down")]
    out = {}
    if all((g, a) in present for g, a in main + [(g, "none") for g in groups]):
        adjusted = holm([two_sided_p(paired_difference(runs, g, a, "success")) for g, a in main])
        out["C1"] = {}
        for (g, a), p in zip(main, adjusted):
            found = p < rules["C1"]["alpha"]
            result = ("RAISED" if change[g, a] > 0 else "LOWERED") if found else "NO CHANGE DETECTED"
            out["C1"][f"{g} {a}"] = {"result": result, "holm_p": p}
        check = [sign_flip_p(-paired_difference(runs, g, "rho3_up", "quotient_at_check")) for g in groups]
        out["C2"] = {"result": "PASS" if max(check) < rules["C2"]["alpha"] else "FAIL",
                     "p": dict(zip(groups, check))}
    else:
        out["C1"] = out["C2"] = {"result": "INCOMPLETE"}

    out["C3"] = {}
    for g in groups:
        if not all((g, a) in present for a in arms) or out["C1"].get("result") == "INCOMPLETE":
            out["C3"][g] = "INCOMPLETE"
        elif all(out["C1"][f"{g} {a}"]["result"] == "NO CHANGE DETECTED" for a in ("rho3_up", "rho3_down")):
            out["C3"][g] = "NOT TESTED (no change to explain)"
        else:
            ok = all(change[g, r] * change[g, l] > 0 and abs(change[g, "both_up"]) < abs(change[g, r])
                     for r, l in (("rho3_up", "linear_down"), ("rho3_down", "linear_up"))
                     if out["C1"][f"{g} {r}"]["result"] != "NO CHANGE DETECTED")
            out["C3"][g] = "SUPPORTED" if ok else "NOT SUPPORTED"
    return {"summary": summary, "tests": out}


def report(result: dict, protocol: dict, digest: str) -> str:
    t = result["tests"]
    names = {k: v["label"] for k, v in protocol["design"]["arms"].items()}
    lines = ["# Cause experiment results", "", f"Protocol SHA-256: `{digest}`", "",
             "| Test | Result |", "| --- | --- |"]
    if t["C1"].get("result") == "INCOMPLETE":
        lines += ["| C1 and C2 | **INCOMPLETE** |"]
    else:
        for key, v in t["C1"].items():
            g, a = key.split(" ", 1)
            lines.append(f"| C1. Success share, {g}, {names[a]} against no change | **{v['result']}** (corrected p = {v['holm_p']:.2g}) |")
        lines.append(f"| C2. {names['rho3_up']} lowers quotient accuracy | **{t['C2']['result']}** ("
                     + ", ".join(f"{g}: p = {p:.2g}" for g, p in t["C2"]["p"].items()) + ") |")
    lines += [f"| C3. Balance explains the change, {g} | **{v}** |" for g, v in t["C3"].items()]
    lines += ["", "| Group | Arm | Reached 80% exact | Change in share, points (95% interval) | Final exact | Final quotient |",
              "| --- | --- | --- | --- | --- | --- |"]
    for s in result["summary"]:
        diff = (f"{100 * s['success_change']:+.0f} ({100 * s['low']:+.0f} to {100 * s['high']:+.0f})"
                if "success_change" in s else "reference")
        lines.append(f"| {s['group']} | {names[s['arm']]} | {s['successes']}/{s['runs']} | {diff} "
                     f"| {s['final_exact']:.3f} | {s['final_quotient']:.3f} |")
    return "\n".join(lines) + "\n"


def plot_success(runs: pd.DataFrame, protocol: dict, path: Path):
    """Cumulative share of runs that have reached the exact criterion."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    styles = {"none": ("#222222", "-"), "rho3_up": ("#D55E00", "-"), "linear_down": ("#D55E00", "--"),
              "rho3_down": ("#0072B2", "-"), "linear_up": ("#0072B2", "--"), "both_up": ("#767676", ":")}
    groups = protocol["design"]["groups"]
    horizon = protocol["training"]["steps"]
    fig, axes = plt.subplots(1, len(groups), figsize=(3.6 * len(groups) + 1.4, 3), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], groups):
        for arm, spec in protocol["design"]["arms"].items():
            d = runs[(runs["group"] == g) & (runs["arm"] == arm)]
            if len(d):
                hits = np.sort(d["success_step"].dropna().to_numpy())
                share = np.arange(1, len(hits) + 1) / len(d)
                last = share[-1] if len(hits) else 0
                ax.step(np.r_[0, hits, horizon] / 1000, np.r_[0, share, last], where="post",
                        color=styles[arm][0], ls=styles[arm][1], lw=1.6, label=spec["label"])
        ax.axvline(protocol["training"]["change_step"] / 1000, color="#BBBBBB", lw=0.8)
        ax.set(title=g, xlabel="Training step (thousands)", xlim=(0, horizon / 1000))
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Share of runs at 80% exact")
    axes[0][-1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    ap.add_argument("--results-dir", default="results/balance")
    args = ap.parse_args()
    protocol, digest = load_protocol(args.protocol)
    root = Path(args.results_dir)
    tables = []
    for g in protocol["design"]["groups"]:
        for a in protocol["design"]["arms"]:
            path = root / g / a / "metrics.npz"
            if path.exists():
                try:
                    tables.append(run_table(path, protocol, digest))
                except ValueError as err:
                    print(f"Skipping {g} {a}: {err}")
    if not tables:
        raise SystemExit(f"No finished arms in {root}")
    runs = pd.concat(tables, ignore_index=True)
    result = analyze(runs, protocol)
    runs.to_csv(root / "runs.csv", index=False)
    (root / "analysis.json").write_text(json.dumps(result, indent=2))
    text = report(result, protocol, digest)
    (root / "REPORT.md").write_text(text)
    plot_success(runs, protocol, root / "success.png")
    print(text)


if __name__ == "__main__":
    main()
