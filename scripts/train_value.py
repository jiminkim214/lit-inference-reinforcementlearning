#!/usr/bin/env python3
"""Stretch goal: train and validate a linear value function from self-play."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from litbot.agents.factory import make_agent
from litbot.cards import STANDARD, TOY_12
from litbot.game import Observation, apply_move, new_game
from litbot.rl.value import train_and_validate


def collect_grouped(
    spec,
    games: int,
    seed0: int = 8000,
    *,
    agent_kind: str = "greedy",
    n_samples: int = 24,
    max_plies: int = 1000,
) -> list[list[tuple[list[Observation], float]]]:
    """Collect per-game trajectories for all seats (both in-turn and out-of-turn)."""
    grouped: list[list[tuple[list[Observation], float]]] = []
    for g in range(games):
        seed = seed0 + g
        kw = {} if agent_kind == "random" else {"n_samples": n_samples}
        agents = [
            make_agent(agent_kind, seed=seed * 17 + i, **kw)
            for i in range(spec.n_players)
        ]
        state = new_game(spec, seed=seed)
        traj: dict[int, list[Observation]] = {p: [] for p in range(spec.n_players)}
        while not state.is_terminal() and state.plies < max_plies:
            hand_sizes = state.hand_sizes()
            scores = tuple(state.scores)
            claimed = tuple(state.claimed)
            cur = state.current_player
            plies = state.plies
            for q in range(spec.n_players):
                traj[q].append(
                    Observation(
                        spec=spec,
                        player=q,
                        hand=state.hands[q],
                        hand_sizes=hand_sizes,
                        current_player=cur,
                        scores=scores,
                        claimed=claimed,
                        history=(),
                        plies=plies,
                    )
                )
            move = agents[cur].select(state.observe(cur))
            state = apply_move(state, move)
        if not state.is_terminal():
            continue
        game_items: list[tuple[list[Observation], float]] = []
        for q, obs_list in traj.items():
            team = spec.team(q)
            y = float(state.scores[team] - state.scores[1 - team])
            game_items.append((obs_list, y))
        grouped.append(game_items)
    return grouped


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--seed", type=int, default=8000)
    p.add_argument("--agent", type=str, default="greedy")
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--l2", type=float, default=1.0)
    p.add_argument("--toy", action="store_true")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "summary" / "value_model.npz",
    )
    p.add_argument(
        "--metrics-out",
        type=Path,
        default=ROOT / "results" / "summary" / "value_training.json",
    )
    args = p.parse_args()
    spec = TOY_12 if args.toy else STANDARD
    grouped = collect_grouped(
        spec,
        args.games,
        seed0=args.seed,
        agent_kind=args.agent,
        n_samples=args.samples,
    )
    model, train_metrics, val_metrics = train_and_validate(
        grouped, val_fraction=args.val_fraction, l2=args.l2
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)

    report = {
        "deck": spec.n_cards,
        "agent": args.agent,
        "seed0": args.seed,
        "requested_games": args.games,
        "finished_games": len(grouped),
        "samples": args.samples,
        "l2": args.l2,
        "n_features": int(model.w.size),
        "bias": float(model.b),
        "train": train_metrics,
        "val": val_metrics,
    }
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(report, indent=2) + "\n")

    print(
        f"saved {args.out} (features={model.w.size}, bias={model.b:.3f})\n"
        f"  train ({train_metrics['n_games']} games, {train_metrics['n_obs']} obs): "
        f"RMSE={train_metrics['rmse']:.3f}  R2={train_metrics['r2']:.3f}  r={train_metrics['corr']:.3f}\n"
        f"  val   ({val_metrics['n_games']} games, {val_metrics['n_obs']} obs): "
        f"RMSE={val_metrics['rmse']:.3f}  R2={val_metrics['r2']:.3f}  r={val_metrics['corr']:.3f}"
    )


if __name__ == "__main__":
    main()
