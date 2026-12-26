"""Frozen analysis for protocols/MULTISPLIT_PROTOCOL.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .multisplit import DEFAULT_PROTOCOL, load_protocol


def crossing_steps(steps, values, threshold, horizon):
    """First logged step at or above threshold along axis 0, else the horizon."""
    hit = values >= threshold - 1e-9
    return np.where(hit.any(0), steps[hit.argmax(0)], horizon)


def run_table(metrics_path, protocol, digest) -> pd.DataFrame:
    with np.load(metrics_path) as f:
        data = {k: f[k] for k in f.files}
    settings = json.loads(str(data["settings"]))
    if settings["protocol_sha256"] != digest:
        raise ValueError(f"{metrics_path} was produced under a different protocol")
    horizon = protocol["training"]["steps"]
    keep = data["step"] <= horizon
    steps = data["step"][keep]
    if len(steps) == 0 or steps[-1] < horizon:
        raise ValueError(f"{metrics_path} stops before step {horizon}")
    thr = protocol["measures"]["threshold"]
    exact, quotient, random = (data[k][keep] for k in ("exact", "quotient", "random"))
    t_quot = crossing_steps(steps, quotient, thr, horizon).min(1)
    t_rand = crossing_steps(steps, random, thr, horizon).mean(1)
    return pd.DataFrame({
        "group": settings["group"],
        "split": data["runs"][:, 0],
        "init": data["runs"][:, 1],
        "quotient_step": t_quot,
        "random_step": t_rand,
        "exact_step": crossing_steps(steps, exact, thr, horizon),
        "specific_lead": t_rand - t_quot,
        "reached_exact": (exact >= thr - 1e-9).any(0),
        "reached_quotient_90": (quotient >= 0.9 - 1e-9).any(0).any(1),
        "final_exact": exact[-1],
        "final_quotient": quotient[-1].max(1),
    })


def sign_flip_p(diffs) -> float:
    """Exact one-sided p-value for a mean difference above zero."""
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    signs = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
    sums = signs @ diffs
    return float((sums >= diffs.sum() - 1e-6).mean())


def holm(pvalues) -> list[float]:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out.tolist()


def split_interval(values_by_split, n_boot=10_000, seed=0) -> tuple[float, float]:
    """95% interval for a mean, resampling whole splits."""
    v = np.asarray(values_by_split, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))
    return tuple(np.quantile(v[draws].mean(1), [0.025, 0.975]).tolist())


def analyze(runs: pd.DataFrame, protocol: dict) -> dict:
    design = protocol["design"]
    rules = {p["id"]: p for p in protocol["predictions"]}
    present = set(runs["group"])
    lead = {g: d.groupby("split")["specific_lead"].mean().sort_index() for g, d in runs.groupby("group")}
    summary = []
    for g in design["groups"]:
        if g not in present:
            continue
        d = runs[runs["group"] == g]
        within = d.groupby("split")["specific_lead"].std(ddof=1).mean()
        success = d.groupby("split")["reached_exact"].mean()
        low, high = split_interval(success)
        summary.append({
            "group": g, "runs": len(d),
            "median_quotient_step": float(d["quotient_step"].median()),
            "reached_quotient_90": int(d["reached_quotient_90"].sum()),
            "reached_exact": int(d["reached_exact"].sum()),
            "exact_share_low": low, "exact_share_high": high,
            "mean_specific_lead": float(lead[g].mean()),
            "between_split_sd": float(lead[g].std(ddof=1)),
            "within_split_sd": float(within),
        })

    def incomplete(needed):
        missing = [g for g in needed if g not in present]
        return {"verdict": "INCOMPLETE", "missing": missing} if missing else None

    def verdict(ok):
        return "PASS" if ok else "FAIL"

    out = {}
    r1 = rules["R1"]
    counts = {g: int((lead[g] >= r1["min_lead_steps"]).sum()) for g in design["nonabelian"] if g in present}
    out["R1"] = incomplete(design["nonabelian"]) or {
        "verdict": verdict(min(counts.values()) >= r1["min_splits"]), "splits_meeting_criterion": counts}
    r2 = rules["R2"]
    counts = {g: int((lead[g] <= r2["max_lead_steps"]).sum()) for g in design["abelian"] if g in present}
    out["R2"] = incomplete(design["abelian"]) or {
        "verdict": verdict(min(counts.values()) >= r2["min_splits"]), "splits_meeting_criterion": counts}
    out["R3"] = incomplete(design["groups"])
    if out["R3"] is None:
        pairs = [(a, b) for a in design["nonabelian"] for b in design["abelian"]]
        adjusted = holm([sign_flip_p(lead[a] - lead[b]) for a, b in pairs])
        out["R3"] = {"verdict": verdict(max(adjusted) < rules["R3"]["alpha"]),
                     "holm_p": {f"{a} > {b}": p for (a, b), p in zip(pairs, adjusted)}}
    return {"summary": summary, "predictions": out}


def report(result: dict, protocol: dict, digest: str) -> str:
    text = {p["id"]: p for p in protocol["predictions"]}
    lines = ["# Multi-split results", "", f"Protocol SHA-256: `{digest}`", "",
             "| Prediction | Verdict | Detail |", "| --- | --- | --- |"]
    for key, value in result["predictions"].items():
        detail = value.get("splits_meeting_criterion") or value.get("holm_p") or value.get("missing")
        shown = ", ".join(f"{k}: {v:.2g}" if isinstance(v, float) else f"{k}: {v}/16" for k, v in detail.items()) \
            if isinstance(detail, dict) else "not run: " + ", ".join(detail)
        lines.append(f"| {key}. {text[key]['prediction']} | **{value['verdict']}** | {shown} |")
    lines += ["", "| Group | Runs | Median quotient step (80%) | Reached 90% quotient | Reached 80% exact (95% interval) "
              "| Mean specific lead, steps (SD between splits / within) |",
              "| --- | --- | --- | --- | --- | --- |"]
    for s in result["summary"]:
        lines.append(f"| {s['group']} | {s['runs']} | {s['median_quotient_step']:,.0f} | {s['reached_quotient_90']} "
                     f"| {s['reached_exact']} ({s['exact_share_low']:.0%} to {s['exact_share_high']:.0%}) "
                     f"| {s['mean_specific_lead']:,.0f} ({s['between_split_sd']:,.0f} / {s['within_split_sd']:,.0f}) |")
    return "\n".join(lines) + "\n"


def plot_curves(root: Path, protocol: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [g for g in protocol["design"]["groups"] if (root / g / "metrics.npz").exists()]
    fig, axes = plt.subplots(1, len(groups), figsize=(2.6 * len(groups), 2.8), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], groups):
        with np.load(root / g / "metrics.npz") as f:
            keep = f["step"] <= protocol["training"]["steps"]
            step = f["step"][keep]
            curves = [("Quotient", f["quotient"][keep].max(2), "#0072B2", "-"),
                      ("Random grouping", f["random"][keep].mean(2), "#767676", "--"),
                      ("Exact", f["exact"][keep], "#D55E00", "-")]
        for label, values, color, style in curves:
            ax.plot(step, values.mean(1), color=color, ls=style, lw=1.6, label=label)
            by_split = values.reshape(len(step), len(protocol["design"]["split_seeds"]), -1).mean(2)
            ax.fill_between(step, by_split.min(1), by_split.max(1), color=color, alpha=0.15, lw=0)
        ax.set(title=g, xscale="log", ylim=(0, 1.02), xlabel="Training step")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Held-out accuracy")
    axes[0][0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    ap.add_argument("--results-dir", default="results/multisplit")
    args = ap.parse_args()
    protocol, digest = load_protocol(args.protocol)
    root = Path(args.results_dir)
    tables = []
    for g in protocol["design"]["groups"]:
        path = root / g / "metrics.npz"
        if not path.exists():
            continue
        try:
            tables.append(run_table(path, protocol, digest))
        except ValueError as err:
            print(f"Skipping {g}: {err}")
    if not tables:
        raise SystemExit(f"No finished groups in {root}")
    runs = pd.concat(tables, ignore_index=True)
    result = analyze(runs, protocol)
    runs.to_csv(root / "runs.csv", index=False)
    (root / "analysis.json").write_text(json.dumps(result, indent=2))
    text = report(result, protocol, digest)
    (root / "REPORT.md").write_text(text)
    plot_curves(root, protocol, root / "curves.png")
    print(text)


if __name__ == "__main__":
    main()
