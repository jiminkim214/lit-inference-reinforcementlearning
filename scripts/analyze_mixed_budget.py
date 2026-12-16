#!/usr/bin/env python3
"""Aggregate mixed-team Guided ISMCTS and iteration-budget experiments."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_matches(folder: Path) -> list[dict]:
    with open(folder / "matches.csv", newline="") as f:
        return list(csv.DictReader(f))


def _load_decisions(folder: Path) -> list[dict]:
    with open(folder / "decisions.csv", newline="") as f:
        return list(csv.DictReader(f))


def _deal_points_and_margins(folder: Path, condition: str) -> dict[int, tuple[float, float]]:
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


def _bootstrap_ci(values: list[float], seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(len(arr), size=(20000, len(arr)))
    lo, hi = np.quantile(arr[idx].mean(axis=1), [0.025, 0.975])
    return float(lo), float(hi)


def summarize_mixed(mixed_dir: Path, out_csv: Path, out_png: Path) -> list[dict]:
    matches = _load_matches(mixed_dir)
    decisions = _load_decisions(mixed_dir)
    dec_by_cond = {}
    for d in decisions:
        if d["side"] == "A":
            dec_by_cond.setdefault(d["condition"], []).append(d)

    rows = []
    for m in matches:
        cond = m["condition"]
        per_deal = _deal_points_and_margins(mixed_dir, cond)
        pts_list = [v[0] for v in per_deal.values()]
        mar_list = [v[1] for v in per_deal.values()]
        pts_lo, pts_hi = _bootstrap_ci(pts_list)
        mar_lo, mar_hi = _bootstrap_ci(mar_list)
        # Pool side A ask success across seats
        a_decs = dec_by_cond.get(cond, [])
        asks = sum(int(d["asks"]) for d in a_decs)
        hits = sum(int(d["successful_asks"]) for d in a_decs)
        ask_rate = hits / asks if asks else 0.0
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
                "points": float(np.mean(pts_list)),
                "points_lo95": pts_lo,
                "points_hi95": pts_hi,
                "mean_margin": float(m["mean_margin"]),
                "margin_lo95": mar_lo,
                "margin_hi95": mar_hi,
                "ask_rate": ask_rate,
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels_map = {
        "mixed-one-guided": "1 Guided + 2 Greedy",
        "mixed-two-guided": "2 Guided + 1 Greedy",
        "full-guided": "3 Guided (full)",
        "mixed-one-pimc": "1 PIMC + 2 Greedy",
    }
    order = [
        "mixed-one-guided",
        "mixed-two-guided",
        "full-guided",
        "mixed-one-pimc",
    ]
    ordered = [next(r for r in rows if r["condition"] == c) for c in order if any(r["condition"] == c for r in rows)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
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
    ax1.set_xlabel("Games vs. 3x Greedy (60 games per matchup)")
    ax1.set_title("Mixed-team outcomes")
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
    ax2.set_title("Set margin vs. 3x Greedy")
    ax2.grid(True, axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return rows


def summarize_budget(
    budget_dir: Path, latency_dir: Path | None, out_csv: Path, out_png: Path
) -> list[dict]:
    matches = _load_matches(budget_dir)
    decisions = _load_decisions(budget_dir)
    dec_a = {d["condition"]: d for d in decisions if d["side"] == "A"}

    rows = []
    for m in matches:
        cond = m["condition"]
        per_deal = _deal_points_and_margins(budget_dir, cond)
        pts_list = [v[0] for v in per_deal.values()]
        mar_list = [v[1] for v in per_deal.values()]
        mar_lo, mar_hi = _bootstrap_ci(mar_list)
        d = dec_a[cond]
        rows.append(
            {
                "condition": cond,
                "iterations": int(m["iterations"]) if m["iterations"] else "",
                "cap_seconds": m["seconds"],
                "complete_pairs": int(m["complete_pairs"]),
                "unfinished": int(m["unfinished"]),
                "wins": int(m["wins"]),
                "draws": int(m["draws"]),
                "losses": int(m["losses"]),
                "points": float(np.mean(pts_list)),
                "mean_margin": float(m["mean_margin"]),
                "margin_lo95": mar_lo,
                "margin_hi95": mar_hi,
                "ask_rate": float(d["ask_rate"]),
                "mean_ms": float(d["mean_ms"]),
                "p95_ms": float(d["p95_ms"]),
                "max_ms": float(d["max_ms"]),
                "over_cap": d["over_cap"],
            }
        )

    if latency_dir is not None and (latency_dir / "matches.csv").exists():
        l_matches = _load_matches(latency_dir)
        l_dec_a = {d["condition"]: d for d in _load_decisions(latency_dir) if d["side"] == "A"}
        for m in l_matches:
            cond = m["condition"]
            d = l_dec_a[cond]
            rows.append(
                {
                    "condition": cond,
                    "iterations": "",
                    "cap_seconds": m["seconds"],
                    "complete_pairs": int(m["complete_pairs"]),
                    "unfinished": int(m["unfinished"]),
                    "wins": int(m["wins"]),
                    "draws": int(m["draws"]),
                    "losses": int(m["losses"]),
                    "points": (int(m["wins"]) + 0.5 * int(m["draws"]))
                    / max(int(m["complete_pairs"]) * 2, 1),
                    "mean_margin": float(m["mean_margin"]),
                    "margin_lo95": "",
                    "margin_hi95": "",
                    "ask_rate": float(d["ask_rate"]),
                    "mean_ms": float(d["mean_ms"]),
                    "p95_ms": float(d["p95_ms"]),
                    "max_ms": float(d["max_ms"]),
                    "over_cap": d["over_cap"],
                }
            )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    iter_rows = sorted(
        [r for r in rows if r["iterations"] != ""],
        key=lambda r: int(r["iterations"]),
    )
    iters = [int(r["iterations"]) for r in iter_rows]
    margins = np.array([r["mean_margin"] for r in iter_rows])
    err_lo = margins - np.array([r["margin_lo95"] for r in iter_rows])
    err_hi = np.array([r["margin_hi95"] for r in iter_rows]) - margins
    mean_ms = [r["mean_ms"] for r in iter_rows]
    p95_ms = [r["p95_ms"] for r in iter_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    ax1.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    ax1.errorbar(
        iters,
        margins,
        yerr=[err_lo, err_hi],
        fmt="o-",
        color="#08796d",
        capsize=4,
        linewidth=1.8,
    )
    ax1.set_xlabel("ISMCTS iterations per decision")
    ax1.set_ylabel("Mean set margin vs. Greedy")
    ax1.set_title("Guided ISMCTS strength vs. iteration budget")
    ax1.set_xticks(iters)
    ax1.grid(True, alpha=0.25)

    ax2.plot(iters, mean_ms, "o-", color="#1f5a96", linewidth=1.8, label="Mean ms")
    ax2.plot(iters, p95_ms, "s--", color="#b75c38", linewidth=1.5, label="p95 ms")
    ax2.set_xlabel("ISMCTS iterations per decision")
    ax2.set_ylabel("Decision latency (ms)")
    ax2.set_title("Guided ISMCTS latency vs. iteration budget")
    ax2.set_xticks(iters)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mixed-dir", type=Path, required=True)
    p.add_argument("--budget-dir", type=Path, required=True)
    p.add_argument("--latency-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "summary")
    args = p.parse_args()

    mixed_rows = summarize_mixed(
        args.mixed_dir,
        args.out_dir / "mixed_guided.csv",
        args.out_dir / "mixed_guided.png",
    )
    budget_rows = summarize_budget(
        args.budget_dir,
        args.latency_dir,
        args.out_dir / "guided_budget.csv",
        args.out_dir / "guided_budget.png",
    )
    print("Mixed-team summary:")
    for r in mixed_rows:
        print(
            f"  {r['condition']:18s} {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L  "
            f"margin={r['mean_margin']:+.2f} [{r['margin_lo95']:+.2f}, {r['margin_hi95']:+.2f}]"
        )
    print("Budget summary:")
    for r in budget_rows:
        print(
            f"  {r['condition']:18s} {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L  "
            f"margin={r['mean_margin']:+.2f}  mean={r['mean_ms']:.1f}ms  p95={r['p95_ms']:.1f}ms"
        )


if __name__ == "__main__":
    main()
