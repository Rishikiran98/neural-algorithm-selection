"""Frozen analysis for protocols/GENERALITY_PROTOCOL.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .generality import DEFAULT_PROTOCOL, cell_protocol
from .multisplit import load_protocol
from .multisplit_analysis import run_table, split_interval


def analyze(runs: pd.DataFrame, protocol: dict) -> dict:
    design = protocol["design"]
    g1, g2 = protocol["predictions"]
    lead = runs.groupby(["condition", "group", "split"])["specific_lead"].mean()
    exact = runs.groupby(["condition", "group", "split"])["reached_exact"].mean()
    present = set(zip(runs["condition"], runs["group"]))
    summary, verdicts = [], {}

    def judge(condition, groups, rule, meets):
        missing = [g for g in groups if (condition, g) not in present]
        if missing:
            return {"verdict": "INCOMPLETE", "missing": missing}
        counts = {g: int(meets(lead[condition, g], exact[condition, g]).sum()) for g in groups}
        return {"verdict": "PASS" if min(counts.values()) >= rule["min_splits"] else "FAIL",
                "splits_meeting_criterion": counts}

    for c in design["conditions"]:
        for g in design["groups"]:
            if (c, g) not in present:
                continue
            d = runs[(runs["condition"] == c) & (runs["group"] == g)]
            low, high = split_interval(d.groupby("split")["reached_exact"].mean())
            summary.append({
                "condition": c, "group": g, "runs": len(d),
                "median_quotient_step": float(d["quotient_step"].median()),
                "reached_quotient_90": int(d["reached_quotient_90"].sum()),
                "reached_exact": int(d["reached_exact"].sum()),
                "exact_share_low": low, "exact_share_high": high,
                "mean_specific_lead": float(lead[c, g].mean()),
                "smallest_split_lead": float(lead[c, g].min()),
                "largest_split_lead": float(lead[c, g].max()),
                "final_exact": float(d["final_exact"].mean()),
                "final_quotient": float(d["final_quotient"].mean()),
            })
        first = judge(c, design["nonabelian"], g1, lambda v, _: v >= g1["min_lead_steps"])
        second = judge(c, design["abelian"], g2, lambda v, share: (v <= g2["max_lead_steps"]) & (share >= g2["min_exact_share"]))
        both = {first["verdict"], second["verdict"]}
        holds = "INCOMPLETE" if "INCOMPLETE" in both else "YES" if both == {"PASS"} else "NO"
        verdicts[c] = {"G1": first, "G2": second, "holds": holds}
    return {"summary": summary, "verdicts": verdicts}


def report(result: dict, protocol: dict, digest: str) -> str:
    labels = {c: v["label"] for c, v in protocol["design"]["conditions"].items()}
    n = len(protocol["design"]["split_seeds"])

    def shown(v):
        if v["verdict"] == "INCOMPLETE":
            return "**INCOMPLETE** (not run: " + ", ".join(v["missing"]) + ")"
        return f"**{v['verdict']}** (" + ", ".join(f"{g}: {k}/{n}" for g, k in v["splits_meeting_criterion"].items()) + ")"

    lines = ["# Generality results", "", f"Protocol SHA-256: `{digest}`", ""]
    lines += [f"- {p['id']}. {p['prediction']}" for p in protocol["predictions"]]
    lines += ["", "| Condition | G1 | G2 | Finding holds |", "| --- | --- | --- | --- |"]
    lines += [f"| {labels[c]} | {shown(v['G1'])} | {shown(v['G2'])} | **{v['holds']}** |"
              for c, v in result["verdicts"].items()]
    lines += ["", "| Condition | Group | Median quotient step (80%) | Reached 90% quotient | Reached 80% exact (95% interval) "
              "| Mean specific lead, steps (range over splits) | Final exact | Final quotient |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in result["summary"]:
        lines.append(f"| {labels[s['condition']]} | {s['group']} | {s['median_quotient_step']:,.0f} "
                     f"| {s['reached_quotient_90']}/{s['runs']} "
                     f"| {s['reached_exact']}/{s['runs']} ({s['exact_share_low']:.0%} to {s['exact_share_high']:.0%}) "
                     f"| {s['mean_specific_lead']:,.0f} ({s['smallest_split_lead']:,.0f} to {s['largest_split_lead']:,.0f}) "
                     f"| {s['final_exact']:.3f} | {s['final_quotient']:.3f} |")
    return "\n".join(lines) + "\n"


def plot_curves(root: Path, cells: list[tuple[str, str]], protocol: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conditions, groups = list(protocol["design"]["conditions"]), protocol["design"]["groups"]
    fig, axes = plt.subplots(len(groups), len(conditions), figsize=(2.5 * len(conditions), 2.1 * len(groups)),
                             sharex=True, sharey=True, squeeze=False)
    for i, g in enumerate(groups):
        for j, c in enumerate(conditions):
            ax = axes[i][j]
            ax.set(xscale="log", ylim=(0, 1.02))
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(protocol["design"]["conditions"][c]["label"], fontsize=10)
            if i == len(groups) - 1:
                ax.set_xlabel("Training step")
            if j == 0:
                ax.set_ylabel(f"{g}\nHeld-out accuracy")
            if (c, g) not in cells:
                ax.text(0.5, 0.5, "not finished", transform=ax.transAxes, ha="center", color="#767676")
                continue
            with np.load(root / c / g / "metrics.npz") as f:
                step = f["step"]
                curves = [("Quotient", f["quotient"].max(2), "#0072B2", "-"),
                          ("Random grouping", f["random"].mean(2), "#767676", "--"),
                          ("Exact", f["exact"], "#D55E00", "-")]
            for label, values, color, style in curves:
                ax.plot(step, values.mean(1), color=color, ls=style, lw=1.6, label=label)
                by_split = values.reshape(len(step), len(protocol["design"]["split_seeds"]), -1).mean(2)
                ax.fill_between(step, by_split.min(1), by_split.max(1), color=color, alpha=0.15, lw=0)
    handles = {label: h for ax in axes.flat for h, label in zip(*ax.get_legend_handles_labels())}
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles.values(), handles.keys(), frameon=False, ncol=3, loc="lower center")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    ap.add_argument("--results-dir", default="results/generality")
    args = ap.parse_args()
    protocol, digest = load_protocol(args.protocol)
    root = Path(args.results_dir)
    tables = []
    for c in protocol["design"]["conditions"]:
        for g in protocol["design"]["groups"]:
            path = root / c / g / "metrics.npz"
            if path.exists():
                try:
                    table = run_table(path, cell_protocol(protocol, c, g), digest)
                except ValueError as err:
                    print(f"Skipping {c} {g}: {err}")
                    continue
                table.insert(0, "condition", c)
                tables.append(table)
    if not tables:
        raise SystemExit(f"No finished groups in {root}")
    runs = pd.concat(tables, ignore_index=True)
    result = analyze(runs, protocol)
    runs.to_csv(root / "runs.csv", index=False)
    (root / "analysis.json").write_text(json.dumps(result, indent=2))
    text = report(result, protocol, digest)
    (root / "REPORT.md").write_text(text, encoding="utf-8")
    plot_curves(root, [(s["condition"], s["group"]) for s in result["summary"]], protocol, root / "curves.png")
    print(text)


if __name__ == "__main__":
    main()
