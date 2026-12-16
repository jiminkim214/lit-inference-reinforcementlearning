"""Export paired, coded results from the local LitBot participant study."""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web.study import CONDITIONS, DEFAULT_DB, QUESTIONS, read_studies


def average(values):
    return round(mean(values), 3) if values else None


def summarize(records):
    rows = []
    incomplete = Counter()
    preferences = Counter()
    order = Counter()
    experience = Counter()
    pairs = []
    for rec in records:
        if rec["phase"] != "done":
            incomplete["practice" if not rec["games"] else rec["phase"]] += 1
            continue
        games = rec["games"]
        if len(games) != 2 or {g["teammate"] for g in games} != set(CONDITIONS):
            raise ValueError("Unexpected study lineup")
        if not all(g["result"]["finished"] for g in games):
            incomplete["move_limit"] += 1
            continue
        first = games[0]["teammate"]
        order[first] += 1
        experience[rec["experience"]] += 1
        choice = rec["preference"]["choice"]
        favorite = (
            games[int(choice) - 1]["teammate"] if choice in ("1", "2") else choice
        )
        preferences[favorite] += 1
        pair = {}
        for number, game in enumerate(games, 1):
            result = game["result"]
            ratings = game["feedback"]["ratings"]
            row = dict(
                code=rec["code"],
                experience=rec["experience"],
                game=number,
                teammate=game["teammate"],
                opponent=game["opponent"],
                seed=game["seed"],
                sets_for=result["scores"][0],
                sets_against=result["scores"][1],
                outcome={0: "win", 1: "loss", None: "draw"}[result["winner"]],
                plies=result["plies"],
                preferred=favorite,
            )
            for key in QUESTIONS:
                row[key] = None if ratings[key] == "na" else int(ratings[key])
            rows.append(row)
            pair[game["teammate"]] = row
        pairs.append(pair)
    stats = {}
    for key in QUESTIONS:
        values = [
            (p[CONDITIONS[0]][key], p[CONDITIONS[1]][key])
            for p in pairs
            if all(row[key] is not None for row in p.values())
        ]
        stats[key] = dict(
            paired_n=len(values),
            greedy=average([g for g, h in values]),
            guided=average([h for g, h in values]),
            guided_minus_greedy=average([h - g for g, h in values]),
        )
    return (
        dict(
            complete_pairs=len(pairs),
            excluded=dict(incomplete),
            first_condition=dict(order),
            experience=dict(experience),
            preference=dict(preferences),
            outcomes={
                k: dict(Counter(p[k]["outcome"] for p in pairs)) for k in CONDITIONS
            },
            ratings=stats,
        ),
        rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db", type=Path, default=Path(os.environ.get("LITBOT_DB", DEFAULT_DB))
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output directory (defaults to summary next to database)",
    )
    args = parser.parse_args()
    if not args.db.is_file():
        parser.error("No study database yet. Start a session first or specify --db.")
    records = list(read_studies(args.db))
    summary, rows = summarize(records)
    out = args.out or args.db.parent / "summary"
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2)
    (out / "summary.json").write_text(text + "\n")
    with (out / "paired.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "code",
                "experience",
                "game",
                "teammate",
                "opponent",
                "seed",
                "sets_for",
                "sets_against",
                "outcome",
                "plies",
                "preferred",
                *QUESTIONS,
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    included = {row["code"] for row in rows}
    notes = [
        dict(
            code=rec["code"],
            games=[
                dict(teammate=g["teammate"], comments=g["feedback"]["comments"])
                for g in rec["games"]
            ],
            reason=rec["preference"]["reason"],
        )
        for rec in records
        if rec["code"] in included
    ]
    (out / "comments.json").write_text(
        json.dumps(notes, indent=2, ensure_ascii=False) + "\n"
    )
    print(text)


if __name__ == "__main__":
    main()
