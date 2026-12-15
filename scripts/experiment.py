"""Run or resume a LitBot experiment, then rebuild its tables and figures."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from litbot.eval.study import calibration_game, paired_games


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="+", help="condition names or calibration")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    jobs = dict(config["conditions"], calibration=None)
    if args.only and set(args.only) - jobs.keys():
        parser.error("Unknown condition. Choose from " + ", ".join(jobs))
    if (
        config["deck"] not in (12, 48)
        or min(config[k] for k in ("samples", "iterations", "max_plies", "snapshots"))
        <= 0
    ):
        parser.error("Use a 12 or 48 card deck and positive budgets")
    if (
        "calibration" in config["conditions"]
        or min(config["deals"], config["calibration_games"]) < 0
    ):
        parser.error("Invalid deal count or reserved condition name")
    for condition in config["conditions"].values():
        if ("seconds" in condition and "iterations" in condition) or min(
            condition.get("seconds", 1), condition.get("iterations", 1)
        ) <= 0:
            parser.error(
                "Choose either positive seconds or positive iterations per condition"
            )
    if any(not name.replace("-", "").isalnum() for name in jobs):
        parser.error("Use alphanumeric names and hyphens")
    out = args.out
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    digest = hashlib.sha256()
    for path in sorted((ROOT / "litbot").rglob("*.py")) + [Path(__file__)]:
        digest.update(path.read_bytes())
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous["config"] != config or (
            not args.report_only and previous["source"] != digest.hexdigest()
        ):
            parser.error(
                "Configuration or source changed. Choose a fresh --out directory."
            )
    elif args.report_only or any(raw.iterdir()):
        parser.error("Missing manifest")
    else:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
        save(
            manifest,
            dict(
                config=config,
                source=digest.hexdigest(),
                commit=revision,
                python=sys.version,
                platform=platform.platform(),
            ),
        )
    if not args.report_only:
        for name, condition in jobs.items():
            if args.only and name not in args.only:
                continue
            count = (
                config["calibration_games"] if condition is None else config["deals"]
            )
            for seed in range(config["seed"], config["seed"] + count):
                path = raw / f"{name}-{seed}.json"
                if path.exists():
                    continue
                print(f"{name} seed={seed}", flush=True)
                data = (
                    calibration_game(config, seed)
                    if condition is None
                    else paired_games(config, condition, seed)
                )
                save(path, dict(condition=name, seed=seed, data=data))
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / ".mpl"))
    from litbot.eval.reporting import report

    report(out, config)


if __name__ == "__main__":
    main()
