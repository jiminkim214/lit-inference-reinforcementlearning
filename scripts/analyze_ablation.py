"""Audit paired ablations, compute deal-level contrasts and export figures."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


def read_run(folder):
    config = json.loads((folder / "manifest.json").read_text())["config"]
    data = {}
    for name, condition in config["conditions"].items():
        data[name] = {}
        for seed in range(config["seed"], config["seed"] + config["deals"]):
            checkpoint = json.loads(
                (folder / "raw" / f"{name}-{seed}.json").read_text()
            )
            pair = checkpoint["data"]
            assert checkpoint["seed"] == seed and checkpoint["condition"] == name
            assert len(pair) == 2
            for side, game in enumerate(pair):
                assert game["seed"] == seed and game["swapped"] == bool(side)
                assert game["names"][side::2] == [condition["teams"][0]] * 3
                assert game["names"][1 - side :: 2] == [condition["teams"][1]] * 3
                assert game["deck_size"] == config["deck"]
                assert game["plies"] == len(game["decisions"])
            if not all(g["finished"] for g in pair):
                continue
            outcomes = [
                0.5 if g["winner"] is None else float(g["winner"] == i)
                for i, g in enumerate(pair)
            ]
            margins = [g["scores"][i] - g["scores"][1 - i] for i, g in enumerate(pair)]
            data[name][seed] = np.array(
                [sum(x == 1 for x in outcomes) / 2, np.mean(outcomes), np.mean(margins)]
            )
    return data


def contrast(label, a, b=None):
    seeds = sorted(a.keys() if b is None else a.keys() & b.keys())
    if not seeds:
        raise ValueError(f"No complete paired observations for {label}")
    delta = np.array([a[s] if b is None else a[s] - b[s] for s in seeds])
    idx = np.random.default_rng(42).integers(len(seeds), size=(20000, len(seeds)))
    limits = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975], axis=0)
    row = {"comparison": label, "paired_deals": len(seeds)}
    for i, field in enumerate(("wins", "points", "margin")):
        row[field] = delta[:, i].mean()
        row[field + "_lo"], row[field + "_hi"] = limits[:, i]
    return row


def plot(out, rows):
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / ".mpl"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    titles = {
        "original": "Original",
        "guidance-only": "Ask guidance only",
        "widening-only": "Widening only",
        "claims-only": "Claim policy only",
        "horizon-only": "Turn reward + horizon",
        "guided": "Full guided",
        "fixed-vs-pimc": "Fixed work",
        "guided-vs-pimc-100ms": "100 ms per move",
    }
    palette = ["#08796d", "#cad6dc", "#b75c38"]
    fig, axes = plt.subplots(
        2, 1, figsize=(9, 6), gridspec_kw={"height_ratios": [3, 1]}
    )
    for ax, group, label in zip(
        axes,
        [rows[:-2], rows[-2:]],
        ["Against greedy  /  60 search iterations", "Guided ISMCTS against PIMC"],
    ):
        for i, r in enumerate(group):
            n = 2 * int(r["complete_pairs"])
            left = 0
            for j, k in enumerate(["wins", "draws", "losses"]):
                count = int(r[k])
                width = count / n
                ax.barh(i, width, left=left, color=palette[j], height=0.7)
                if count:
                    ax.text(
                        left + width / 2,
                        i,
                        str(count),
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="#193749" if j == 1 else "white",
                        fontweight="bold",
                    )
                left += width
        ax.set_yticks(range(len(group)), [titles[r["condition"]] for r in group])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=9)
        ax.set_title(label, loc="left", fontweight="bold", pad=8)
    fig.legend(
        [Patch(color=c) for c in palette],
        ["Wins", "Draws", "Losses"],
        loc="upper right",
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.05,
        0.02,
        "Counts include only complete seat-swapped pairs. Bar lengths show shares of included games.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"comparison.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    fixed = read_run(out / "fixed")
    timed = read_run(out / "timed")["guided-vs-pimc-100ms"]
    stats = [
        contrast(key + " minus original", val, fixed["original"])
        for key, val in fixed.items()
        if key not in ("original", "fixed-vs-pimc")
    ]
    stats.append(
        contrast("guided minus guidance-only", fixed["guided"], fixed["guidance-only"])
    )
    stats.append(contrast("timed minus fixed vs PIMC", timed, fixed["fixed-vs-pimc"]))
    stats.append(contrast("timed vs PIMC (absolute)", timed))
    with (out / "contrasts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=stats[0].keys())
        w.writeheader()
        w.writerows(stats)
    rows = []
    for sub in ("fixed", "timed"):
        with (out / sub / "matches.csv").open() as f:
            rows.extend(csv.DictReader(f))
    plot(out, rows)


if __name__ == "__main__":
    main()
