"""Duplicate tournament harness for Literature agents."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional, Sequence

from litbot.agents.factory import make_agent
from litbot.cards import Spec, STANDARD
from litbot.game import AskEvent, ClaimEvent, play_game


@dataclass
class GameResult:
    seed: int
    names: list[str]
    scores: list[int]
    winner: Optional[int]
    plies: int
    seconds: float
    swapped: bool = False
    finished: bool = True
    decisions: list[dict] = field(default_factory=list)
    deck_size: int = 48

    def to_dict(self) -> dict:
        return asdict(self)


class _TimedAgent:
    def __init__(self, agent, decisions, replay):
        self.agent = agent
        self.decisions = decisions
        self.replay = replay

    def select(self, obs):
        start = time.perf_counter()
        move = self.agent.select(obs)
        entry = {"player": obs.player, "seconds": time.perf_counter() - start}
        engine = getattr(self.agent, "engine", None)
        if engine is not None and engine.last_marginals is not None:
            entry["inference_seconds"] = engine.last_seconds
            entry["samples"] = engine.last_samples
        if self.replay:
            entry["move"] = move
            if engine is not None:
                entry["marginals"] = engine.last_marginals
        if engine is not None:
            engine.last_marginals = None
        self.decisions.append(entry)
        return move


def play_match(
    names: Sequence[str],
    spec: Spec = STANDARD,
    seed: int = 0,
    swapped: bool = False,
    agent_kwargs: Optional[dict] = None,
    replay: bool = False,
    max_plies: int = 4000,
) -> GameResult:
    agent_kwargs = agent_kwargs or {}
    agents = []
    decisions = []
    for i, name in enumerate(names):
        kw = dict(agent_kwargs.get(name, {}))
        agent = make_agent(name, seed=seed * 17 + i, **kw)
        agents.append(_TimedAgent(agent, decisions, replay))
    t0 = time.perf_counter()
    state = play_game(agents, spec=spec, seed=seed, max_plies=max_plies)
    dt = time.perf_counter() - t0
    for entry, event in zip(decisions, state.history, strict=True):
        if isinstance(event, AskEvent):
            entry["ask"] = event.success
        elif isinstance(event, ClaimEvent):
            entry["claim"] = event.named == event.actual
    return GameResult(
        seed=seed,
        names=list(names),
        scores=list(state.scores),
        winner=state.winner(),
        plies=state.plies,
        seconds=dt,
        swapped=swapped,
        finished=state.is_terminal(),
        decisions=decisions,
        deck_size=spec.n_cards,
    )


def duplicate_pair(team_a: str, team_b: str) -> tuple[list[str], list[str]]:
    """Seats 0,2,4 vs 1,3,5. Return (lineup, swapped_lineup)."""
    a = [team_a, team_b, team_a, team_b, team_a, team_b]
    b = [team_b, team_a, team_b, team_a, team_b, team_a]
    return a, b


def run_tournament(
    matchups: Sequence[tuple[str, str]],
    games: int = 20,
    spec: Spec = STANDARD,
    seed0: int = 0,
    duplicate: bool = True,
    agent_kwargs: Optional[dict] = None,
    log_path: Optional[Path] = None,
    on_result=None,
    replay: bool = False,
    mixed: bool = False,
) -> list[GameResult]:
    results = []
    handle = open(log_path, "a") if log_path else None
    try:
        for a, b in matchups:
            lineups = duplicate_pair(a, b)
            if mixed:
                # Only the first seat on the experimental team uses agent a.
                lineups[0][2::2] = [b, b]
                lineups[1][3::2] = [b, b]
            for seed in range(seed0, seed0 + games):
                for side, names in enumerate(lineups if duplicate else lineups[:1]):
                    result = play_match(names, spec, seed, bool(side), agent_kwargs, replay)
                    results.append(result)
                    if on_result:
                        on_result(result)
                    if handle:
                        handle.write(json.dumps(result.to_dict()) + "\n")
                        handle.flush()
    finally:
        if handle:
            handle.close()
    return results


def _team_name(names):
    return names[0] if len(set(names)) == 1 else "+".join(names)


def summarize(results: Sequence[GameResult]) -> dict:
    """Report both seats from the first listed team's perspective."""
    from collections import defaultdict

    groups = defaultdict(list)
    for r in results:
        side = int(r.swapped)
        a = _team_name(r.names[side::2])
        b = _team_name(r.names[1-side::2])
        groups[f"{a} vs {b}"].append(r)

    out = {}
    for key, rows in groups.items():
        done = [r for r in rows if r.finished]
        n = len(done)
        wins = sum(r.winner == int(r.swapped) for r in done)
        draws = sum(r.winner is None for r in done)
        out[key] = {
            "games": len(rows), "finished": n, "unfinished": len(rows) - n,
            "wins": wins, "draws": draws, "losses": n - wins - draws,
            "win_rate": wins / n if n else None,
            "draw_rate": draws / n if n else None,
            "avg_sets": sum(r.scores[int(r.swapped)] for r in done) / n if n else None,
            "avg_plies": sum(r.plies for r in rows) / len(rows),
            "avg_seconds": sum(r.seconds for r in rows) / len(rows),
        }
    return out
