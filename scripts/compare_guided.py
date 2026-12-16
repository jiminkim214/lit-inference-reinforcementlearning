"""Compare original and guided ISMCTS on matching deals against greedy."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    config = json.loads((args.run / "manifest.json").read_text())["config"]
    results = []
    for seed in range(config["seed"], config["seed"] + config["deals"]):
        row = {"seed": seed}
        for agent in ("original", "guided"):
            path = args.run / "raw" / f"{agent}-vs-greedy-{seed}.json"
            games = json.loads(path.read_text())["data"]
            assert [g["swapped"] for g in games] == [False, True]
            if not all(g["finished"] for g in games):
                break
            row[f"{agent}_win_rate"] = (
                sum(g["winner"] == int(g["swapped"]) for g in games) / 2
            )
            row[f"{agent}_margin"] = (
                sum(g["scores"][i] - g["scores"][1 - i] for i, g in enumerate(games))
                / 2
            )
        else:
            results.append(row)
    if not results:
        raise SystemExit("No jointly completed pairs")
    with (args.run / "paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    # Resample whole deals, retaining both seat orders and both agents.
    n = len(results)
    indices = np.random.default_rng(42).integers(n, size=(10000, n))
    stats = {"complete_deals": n}
    for field in ("win_rate", "margin"):
        delta = np.array(
            [r[f"guided_{field}"] - r[f"original_{field}"] for r in results]
        )
        stats[field] = dict(
            change=delta.mean(),
            bootstrap95=np.quantile(
                delta[indices].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        )
    plot(args.run, results)
    output = json.dumps(stats, indent=2)
    print(output)
    (args.run / "paired.json").write_text(output + "\n")


def plot(run, results):
    os.environ.setdefault("MPLCONFIGDIR", str(run.resolve() / ".mpl"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (a, b) = plt.subplots(
        1, 2, figsize=(9, 4), gridspec_kw={"width_ratios": [1, 2]}
    )
    names = ["original", "guided"]
    colors = ["#586879", "#087974"]
    rates = [np.mean([r[f"{agent}_win_rate"] for r in results]) for agent in names]
    a.bar(["Original", "Guided"], rates, color=colors, width=0.6)
    for i, rate in enumerate(rates):
        a.text(i, rate + 0.025, f"{rate:.1%}", ha="center", fontweight="bold")
    a.set_ylim(0, 1.1)
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.set_title("Win rate against greedy", loc="left")
    delta = sorted(r["guided_margin"] - r["original_margin"] for r in results)
    b.bar(range(1, len(delta) + 1), delta, color=[colors[int(v >= 0)] for v in delta])
    b.axhline(0, color="#263645", lw=1)
    b.set_title("Change in set margin against greedy", loc="left")
    b.set_xlabel("Deals ordered by change, averaging both seat orders")
    b.set_ylabel("Guided minus original (sets)")
    for ax in [a, b]:
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(run / ("paired." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
