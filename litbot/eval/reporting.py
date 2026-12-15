"""Aggregate paired checkpoints without treating moves or swapped games as independent."""
import csv
import json
from collections import defaultdict
from math import log, sqrt
from statistics import mean

import numpy as np


def ratio(a, b):
    return a / b if b else None


def interval(values):
    """Distribution-free 95% Hoeffding bounds for independent [0,1] deal scores."""
    if not values:
        return None, None
    radius = sqrt(log(40) / (2 * len(values)))
    return max(0, mean(values) - radius), min(1, mean(values) + radius)


def match_summary(name, condition, pairs):
    complete = [pair for pair in pairs if all(g["finished"] for g in pair)]
    games = [g for pair in complete for g in pair]
    wins = [
        mean(int(g["winner"] == int(g["swapped"])) for g in pair) for pair in complete
    ]
    low, high = interval(wins)
    scores = [g["scores"][:: (-1 if g["swapped"] else 1)] for g in games]
    draws = sum(g["winner"] is None for g in games)
    won = sum(g["winner"] == int(g["swapped"]) for g in games)
    return dict(
        condition=name,
        team=condition["teams"][0],
        opponent=condition["teams"][1],
        deals=len(pairs),
        complete_pairs=len(complete),
        unfinished=sum(not g["finished"] for pair in pairs for g in pair),
        wins=won,
        draws=draws,
        losses=len(games) - won - draws,
        win_rate=ratio(won, len(games)),
        low95=low,
        high95=high,
        draw_rate=ratio(draws, len(games)),
        mean_sets=ratio(sum(a for a, b in scores), len(games)),
        mean_margin=ratio(sum(a - b for a, b in scores), len(games)),
        mean_plies=ratio(sum(g["plies"] for g in games), len(games)),
    )


def behavior(name, pairs, cap):
    groups = defaultdict(list)
    for pair in pairs:
        for g in pair:
            for d in g["decisions"]:
                player = d["player"]
                side = "A" if player % 2 == int(g["swapped"]) else "B"
                groups[side, g["names"][player]].append(d)
    for (side, agent), decisions in sorted(groups.items()):
        times = np.array([d["seconds"] for d in decisions])
        inference = [d["inference_seconds"] for d in decisions if "samples" in d]
        asks = [d["ask"] for d in decisions if "ask" in d]
        claims = [d["claim"] for d in decisions if "claim" in d]
        limit = cap if agent.startswith(("ismcts", "pimc")) else None
        yield dict(
            condition=name,
            side=side,
            agent=agent,
            moves=len(times),
            asks=len(asks),
            successful_asks=sum(asks),
            ask_rate=ratio(sum(asks), len(asks)),
            claims=len(claims),
            incorrect_claims=len(claims) - sum(claims),
            claim_accuracy=ratio(sum(claims), len(claims)),
            mean_ms=1000 * times.mean(),
            p95_ms=1000 * np.percentile(times, 95),
            max_ms=1000 * times.max(),
            cap_seconds=limit,
            over_cap=int(sum(times > limit)) if limit else None,
            inferences=len(inference),
            empty_samples=sum(d.get("samples") == 0 for d in decisions),
            mean_inference_ms=ratio(1000 * sum(inference), len(inference)),
        )


def calibration_tables(traces):
    groups = defaultdict(list)
    bins = defaultdict(list)
    for trace in traces:
        by_position = defaultdict(list)
        for row in trace["rows"]:
            by_position[row["ply"]].append(row)
        for rows in by_position.values():
            # All methods use the same eligible snapshots for the main comparison.
            valid = not any(r["failed"] for r in rows)
            for r in rows:
                for stage in (r["stage"], "all"):
                    groups[r["method"], stage].append((r, valid))
                if valid:
                    for b in r["bins"]:
                        bins[r["method"], b["bin"]].append(b)
    summary, reliability = [], []
    for (method, stage), entries in sorted(groups.items()):
        usable = [r for r, ok in entries if ok]
        n = sum(r["n"] for r in usable)
        ref = [r for r in usable if "absolute" in r]
        summary.append(
            dict(
                method=method,
                stage=stage,
                attempted=len(entries),
                failures=sum(r["failed"] for r, _ in entries),
                matched=len(usable),
                predictions=n,
                brier=ratio(sum(r["squared"] for r in usable), n),
                exact_predictions=sum(r["n"] for r in ref),
                mae_to_exact=ratio(
                    sum(r["absolute"] for r in ref), sum(r["n"] for r in ref)
                ),
                mean_ms=1000 * mean(r["seconds"] for r, _ in entries),
            )
        )
    for (method, idx), entries in sorted(bins.items()):
        n = sum(b["n"] for b in entries)
        reliability.append(
            dict(
                method=method,
                bin=idx,
                n=n,
                predicted=sum(b["predicted"] * b["n"] for b in entries) / n,
                observed=sum(b["observed"] * b["n"] for b in entries) / n,
            )
        )
    return summary, reliability


def report(out, config):
    tables = defaultdict(list)
    for name, condition in config["conditions"].items():
        paths = [
            out / "raw" / f"{name}-{i}.json"
            for i in range(config["seed"], config["seed"] + config["deals"])
        ]
        pairs = [json.loads(p.read_text())["data"] for p in paths if p.exists()]
        if not pairs:
            continue
        row = match_summary(name, condition, pairs)
        row.update(
            target_deals=config["deals"],
            seconds=condition.get("seconds"),
            iterations=None
            if "seconds" in condition
            or not any("ismcts" in t for t in condition["teams"])
            else condition.get("iterations", config["iterations"]),
        )
        tables["matches"].append(row)
        tables["decisions"].extend(behavior(name, pairs, condition.get("seconds")))
        for pair in pairs:
            for g in pair:
                tables["games"].append(
                    dict(
                        condition=name,
                        seed=g["seed"],
                        swapped=g["swapped"],
                        finished=g["finished"],
                        plies=g["plies"],
                        seconds=g["seconds"],
                        sets_a=g["scores"][int(g["swapped"])],
                        sets_b=g["scores"][1 - int(g["swapped"])],
                    )
                )
    traces = []
    for path in sorted((out / "raw").glob("calibration-*.json")):
        item = json.loads(path.read_text())
        if item["condition"] != "calibration":
            continue
        trace = item["data"]
        traces.append(trace)
        tables["trajectories"].append(
            dict(
                seed=item["seed"],
                finished=trace["finished"],
                plies=trace["plies"],
                positions=trace["positions"],
                scored=len(set(r["ply"] for r in trace["rows"])),
            )
        )
    tables["calibration"], tables["reliability"] = calibration_tables(traces)
    for name, rows in tables.items():
        if rows:
            with (out / f"{name}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    figures(out, tables, config)
    print(f"{len(tables['games'])} games and {len(traces)} calibration traces in {out}")


def figures(out, tables, config):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    def finish(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)

    rows = tables["matches"]
    if rows:
        fig, ax = plt.subplots(figsize=(8, 1.6 + 0.45 * len(rows)))
        for i, r in enumerate(rows):
            x = r["win_rate"]
            if x is not None:
                ax.plot([r["low95"], r["high95"]], [i, i], color="#5b9e99", lw=3)
                ax.scatter(x, i, color="#113e50", zorder=3)
            else:
                ax.text(0.04, i, "No complete pair", va="center", color="#973d26")
        ax.set_yticks(
            range(len(rows)),
            [f"{r['condition']}   ({r['complete_pairs']}/{r['deals']})" for r in rows],
        )
        ax.invert_yaxis()
        ax.set_xlim(-0.02, 1.02)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel("Team A win rate  •  95% Hoeffding bounds across deals")
        ax.set_title(
            f"{config['deck']}-card games   /   Complete pairs per attempted deal",
            loc="left",
        )
        finish(fig, "win-rates")
    if tables["reliability"]:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 4))
        ax.plot([0, 1], [0, 1], "--", color="#999")
        for method in ("uniform", "dp", "sample", "opponent"):
            points = [r for r in tables["reliability"] if r["method"] == method]
            ax.plot(
                [r["predicted"] for r in points],
                [r["observed"] for r in points],
                "o-",
                ms=4,
                label=method,
            )
            values = {
                r["stage"]: r["brier"]
                for r in tables["calibration"]
                if r["method"] == method
            }
            stages = ["early", "middle", "late"]
            bx.plot(stages, [values.get(stage) for stage in stages], "o-", label=method)
        ax.set(
            xlabel="Predicted probability",
            ylabel="Observed frequency",
            title="Card ownership",
        )
        bx.set(
            ylabel="Binary Brier score",
            xlabel="Third of recorded trajectory",
            title="Error by stage",
        )
        ax.legend(frameon=False)
        finish(fig, "beliefs")
    sweep = [
        r
        for r in rows
        if (r["condition"].startswith("budget-") or r["condition"] == "search")
        and r["win_rate"] is not None
    ]
    if len(sweep) > 1:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sweep.sort(key=lambda r: r["iterations"])
        ax.errorbar(
            [r["iterations"] for r in sweep],
            [r["win_rate"] for r in sweep],
            yerr=[
                [r["win_rate"] - r["low95"] for r in sweep],
                [r["high95"] - r["win_rate"] for r in sweep],
            ],
            fmt="o-",
            capsize=4,
        )
        ax.set(
            xlabel="ISMCTS iterations", ylabel="Win rate vs greedy", ylim=(-0.03, 1.03)
        )
        finish(fig, "budget")
