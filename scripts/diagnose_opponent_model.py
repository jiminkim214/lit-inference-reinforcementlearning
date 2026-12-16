#!/usr/bin/env python3
"""Diagnose why opponent modeling increased Brier error and sweep alpha/normalization.

Uses the same 30 greedy self-play deals (seeds 1000..1029), 12 evenly spaced
snapshots per game, observer = seed % 6, and 32 sampled worlds as
experiments/report.json so baseline metrics align with results/summary/calibration.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from litbot.agents.factory import make_agent
from litbot.belief.constraints import constraints_from_obs
from litbot.belief.engine import BeliefEngine, _marginals_from_samples
from litbot.belief.opponent import effective_sample_size, reweight
from litbot.cards import STANDARD, TOY_12
from litbot.game import apply_move, new_game


VARIANTS: list[tuple[str, bool, float]] = [
    ("sample", False, 0.0),
    ("raw_a0.25", False, 0.25),
    ("raw_a0.50", False, 0.50),
    ("raw_a1.00", False, 1.00),
    ("raw_a1.50", False, 1.50),
    ("norm_a0.00", True, 0.00),
    ("norm_a0.25", True, 0.25),
    ("norm_a0.50", True, 0.50),
    ("norm_a1.00", True, 1.00),
    ("norm_a1.50", True, 1.50),
]


def run_diagnosis(
    *,
    deck: int = 48,
    seed0: int = 1000,
    games: int = 30,
    snapshots: int = 12,
    samples: int = 32,
    max_plies: int = 1000,
) -> list[dict]:
    spec = STANDARD if deck == 48 else TOY_12
    # stats[(variant, stage)] = dict of accumulators
    stats: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {
            "positions": 0,
            "predictions": 0,
            "squared": 0.0,
            "ess_sum": 0.0,
            "sample_count_sum": 0.0,
            "seconds": 0.0,
        }
    )

    for g in range(games):
        seed = seed0 + g
        agents = [
            make_agent("greedy", n_samples=samples, seed=seed * 17 + i)
            for i in range(spec.n_players)
        ]
        state = new_game(spec, seed)
        moves = []
        while not state.is_terminal() and state.plies < max_plies:
            p = state.current_player
            move = agents[p].select(state.observe(p))
            moves.append(move)
            state = apply_move(state, move)

        observer = seed % spec.n_players
        positions = {i * len(moves) // snapshots for i in range(snapshots)}
        state = new_game(spec, seed)
        for i, move in enumerate(moves):
            if i in positions:
                stage = ("early", "middle", "late")[3 * i // len(moves)]
                obs = state.observe(observer)
                cons = constraints_from_obs(obs)
                cards = cons.unknown_cards()
                if cards:
                    players = [p for p in range(spec.n_players) if p != observer]
                    pairs = [(c, p) for c in cards for p in players]
                    truth = [int(state.holder_of(c) == p) for c, p in pairs]

                    t0 = time.perf_counter()
                    base_belief = BeliefEngine(
                        n_samples=samples, seed=seed * 100000 + i
                    ).infer(obs)
                    base_dt = time.perf_counter() - t0
                    base_samples = base_belief.samples
                    if base_samples:
                        for label, normalized, alpha in VARIANTS:
                            if label == "sample":
                                weighted = base_samples
                                marg = base_belief.marginals
                                dt = base_dt
                            else:
                                tw0 = time.perf_counter()
                                weighted = reweight(
                                    obs,
                                    cons,
                                    base_samples,
                                    alpha,
                                    normalized=normalized,
                                )
                                marg = _marginals_from_samples(spec, cons, weighted)
                                dt = base_dt + (time.perf_counter() - tw0)
                            if not weighted:
                                continue
                            sq = sum(
                                (marg[c][p] - y) ** 2
                                for (c, p), y in zip(pairs, truth)
                            )
                            ess = effective_sample_size(weighted)
                            for st in (stage, "all"):
                                acc = stats[label, st]
                                acc["positions"] += 1
                                acc["predictions"] += len(pairs)
                                acc["squared"] += sq
                                acc["ess_sum"] += ess
                                acc["sample_count_sum"] += len(weighted)
                                acc["seconds"] += dt
            state = apply_move(state, move)

    rows = []
    for label, normalized, alpha in VARIANTS:
        family = "baseline" if label == "sample" else ("normalized" if normalized else "unnormalized")
        for stage in ("all", "early", "middle", "late"):
            acc = stats[label, stage]
            pos = int(acc["positions"])
            preds = int(acc["predictions"])
            if pos == 0 or preds == 0:
                continue
            mean_ess = acc["ess_sum"] / pos
            mean_n = acc["sample_count_sum"] / pos
            rows.append(
                {
                    "variant": label,
                    "family": family,
                    "alpha": alpha,
                    "stage": stage,
                    "positions": pos,
                    "predictions": preds,
                    "brier": acc["squared"] / preds,
                    "mean_ess": mean_ess,
                    "mean_samples": mean_n,
                    "ess_ratio": mean_ess / mean_n if mean_n > 0 else 0.0,
                    "mean_ms": 1000.0 * acc["seconds"] / pos,
                }
            )
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "variant",
        "family",
        "alpha",
        "stage",
        "positions",
        "predictions",
        "brier",
        "mean_ess",
        "mean_samples",
        "ess_ratio",
        "mean_ms",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def plot_diagnosis(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_rows = [r for r in rows if r["stage"] == "all"]
    base = next(r for r in all_rows if r["variant"] == "sample")
    raw = sorted(
        [base] + [r for r in all_rows if r["family"] == "unnormalized"],
        key=lambda r: r["alpha"],
    )
    norm = sorted(
        [r for r in all_rows if r["family"] == "normalized"],
        key=lambda r: r["alpha"],
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))

    ax1.axhline(0.16, color="#888888", linestyle=":", linewidth=1.2, label="Uniform (0.1600)")
    ax1.axhline(
        base["brier"],
        color="#2a6f4e",
        linestyle="--",
        linewidth=1.2,
        label=f"Constraint sampler ({base['brier']:.4f})",
    )
    ax1.plot(
        [r["alpha"] for r in raw],
        [r["brier"] for r in raw],
        "o-",
        color="#b83b2a",
        linewidth=1.8,
        label="Unnormalized $n^\\alpha$",
    )
    ax1.plot(
        [r["alpha"] for r in norm],
        [r["brier"] for r in norm],
        "s-",
        color="#1f5a96",
        linewidth=1.8,
        label="Normalized $n^\\alpha / \\sum n_h^\\alpha$",
    )
    ax1.set_xlabel("Exponent $\\alpha$")
    ax1.set_ylabel("Binary Brier score (lower is better)")
    ax1.set_title("Calibration error vs. opponent-model exponent")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8, frameon=True)

    ax2.plot(
        [r["alpha"] for r in raw],
        [r["mean_ess"] for r in raw],
        "o-",
        color="#b83b2a",
        linewidth=1.8,
        label="Unnormalized $n^\\alpha$",
    )
    ax2.plot(
        [r["alpha"] for r in norm],
        [r["mean_ess"] for r in norm],
        "s-",
        color="#1f5a96",
        linewidth=1.8,
        label="Normalized $n^\\alpha / \\sum n_h^\\alpha$",
    )
    ax2.axhline(
        base["mean_samples"],
        color="#2a6f4e",
        linestyle="--",
        linewidth=1.2,
        label=f"Nominal samples ({base['mean_samples']:.1f})",
    )
    ax2.set_xlabel("Exponent $\\alpha$")
    ax2.set_ylabel("Mean Effective Sample Size (ESS)")
    ax2.set_title("Sample weight collapse vs. exponent")
    ax2.set_ylim(0, base["mean_samples"] + 3)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8, frameon=True)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deck", type=int, default=48, choices=(12, 48))
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--games", type=int, default=30)
    p.add_argument("--snapshots", type=int, default=12)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument(
        "--csv",
        type=Path,
        default=ROOT / "results" / "summary" / "opponent_diagnosis.csv",
    )
    p.add_argument(
        "--plot",
        type=Path,
        default=ROOT / "results" / "summary" / "opponent_diagnosis.png",
    )
    args = p.parse_args()

    rows = run_diagnosis(
        deck=args.deck,
        seed0=args.seed,
        games=args.games,
        snapshots=args.snapshots,
        samples=args.samples,
    )
    write_csv(rows, args.csv)
    plot_diagnosis(rows, args.plot)
    print(f"Wrote {args.csv} and {args.plot}")
    for r in rows:
        if r["stage"] == "all":
            print(
                f"{r['variant']:11s}  brier={r['brier']:.4f}  "
                f"ESS={r['mean_ess']:5.2f}/{r['mean_samples']:4.1f} "
                f"({100*r['ess_ratio']:4.1f}%)  {r['mean_ms']:.2f} ms"
            )


if __name__ == "__main__":
    main()
