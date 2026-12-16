#!/usr/bin/env python3
"""Summarize paired tournament results for ValueGuidedISMCTSAgent."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _deal_metrics(folder: Path, condition: str) -> dict[int, tuple[float, float]]:
    config = json.loads((folder / "manifest.json").read_text())["config"]
    out = {}
    for seed in range(config["seed"], config["seed"] + config["deals"]):
        cp = json.loads((folder / "raw" / f"{condition}-{seed}.json").read_text())
        pair = cp["data"]
        if not all(g["finished"] for g in pair):
            continue
        pts = [
            0.5 if g["winner"] is None else float(g["winner"] == i)
            for i, g in enumerate(pair)
        ]
        margins = [g["scores"][i] - g["scores"][1 - i] for i, g in enumerate(pair)]
        out[seed] = (float(np.mean(pts)), float(np.mean(margins)))
    return out


def _bootstrap_ci(vals: list[float], seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(len(arr), size=(20000, len(arr)))
    lo, hi = np.quantile(arr[idx].mean(axis=1), [0.025, 0.975])
    return float(lo), float(hi)


def _plot(rows: list[dict], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels_map = {
        "value-vs-greedy": "Value-Guided vs. Greedy",
        "guided-vs-greedy": "Guided vs. Greedy",
        "value-vs-guided": "Value-Guided vs. Guided",
    }
    order = ["guided-vs-greedy", "value-vs-greedy", "value-vs-guided"]
    ordered = [
        next(r for r in rows if r["condition"] == c)
        for c in order
        if any(r["condition"] == c for r in rows)
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.6))
    y = np.arange(len(ordered))
    labels = [labels_map.get(r["condition"], r["condition"]) for r in ordered]
    wins = np.array([r["wins"] for r in ordered])
    draws = np.array([r["draws"] for r in ordered])
    losses = np.array([r["losses"] for r in ordered])

    ax1.barh(y, wins, color="#08796d", label="Wins")
    ax1.barh(y, draws, left=wins, color="#cad6dc", label="Draws")
    ax1.barh(y, losses, left=wins + draws, color="#b75c38", label="Losses")
    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Games (60 per matchup, seeds 9000–9029)")
    ax1.set_title("Value-guided search outcomes")
    ax1.legend(loc="lower right", fontsize=8)

    margins = np.array([r["mean_margin"] for r in ordered])
    err_lo = margins - np.array([r["margin_lo95"] for r in ordered])
    err_hi = np.array([r["margin_hi95"] for r in ordered]) - margins
    ax2.axvline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    ax2.errorbar(
        margins,
        y,
        xerr=[err_lo, err_hi],
        fmt="o",
        color="#1f5a96",
        ecolor="#1f5a96",
        capsize=4,
        linewidth=1.5,
    )
    ax2.set_yticks(y, labels)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean set margin (95% paired bootstrap CI)")
    ax2.set_title("Set margin by matchup")
    ax2.grid(True, axis="x", alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "summary" / "value_comparison.csv",
    )
    p.add_argument(
        "--plot",
        type=Path,
        default=ROOT / "results" / "summary" / "value_comparison.png",
    )
    args = p.parse_args()

    with open(args.run_dir / "matches.csv", newline="") as f:
        matches = list(csv.DictReader(f))
    with open(args.run_dir / "decisions.csv", newline="") as f:
        dec_a = {d["condition"]: d for d in csv.DictReader(f) if d["side"] == "A"}

    rows = []
    per_cond = {}
    for m in matches:
        cond = m["condition"]
        pm = _deal_metrics(args.run_dir, cond)
        per_cond[cond] = pm
        pts = [v[0] for v in pm.values()]
        mar = [v[1] for v in pm.values()]
        pts_lo, pts_hi = _bootstrap_ci(pts)
        mar_lo, mar_hi = _bootstrap_ci(mar)
        d = dec_a[cond]
        rows.append(
            {
                "condition": cond,
                "team": m["team"],
                "opponent": m["opponent"],
                "complete_pairs": int(m["complete_pairs"]),
                "unfinished": int(m["unfinished"]),
                "wins": int(m["wins"]),
                "draws": int(m["draws"]),
                "losses": int(m["losses"]),
                "points": float(np.mean(pts)),
                "points_lo95": pts_lo,
                "points_hi95": pts_hi,
                "mean_margin": float(m["mean_margin"]),
                "margin_lo95": mar_lo,
                "margin_hi95": mar_hi,
                "ask_rate": float(d["ask_rate"]),
                "mean_ms": float(d["mean_ms"]),
                "p95_ms": float(d["p95_ms"]),
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    _plot(rows, args.plot)

    for r in rows:
        print(
            f"{r['condition']:18s} {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L  "
            f"pts={r['points']:.3f} [{r['points_lo95']:.3f}, {r['points_hi95']:.3f}]  "
            f"margin={r['mean_margin']:+.2f} [{r['margin_lo95']:+.2f}, {r['margin_hi95']:+.2f}]  "
            f"mean={r['mean_ms']:.1f}ms"
        )
    if "value-vs-greedy" in per_cond and "guided-vs-greedy" in per_cond:
        seeds = sorted(per_cond["value-vs-greedy"].keys() & per_cond["guided-vs-greedy"].keys())
        d_mar = [
            per_cond["value-vs-greedy"][s][1] - per_cond["guided-vs-greedy"][s][1]
            for s in seeds
        ]
        lo, hi = _bootstrap_ci(d_mar)
        print(
            f"Paired diff (value-vs-greedy minus guided-vs-greedy): "
            f"margin={np.mean(d_mar):+.2f} [{lo:+.2f}, {hi:+.2f}]"
        )


if __name__ == "__main__":
    main()
