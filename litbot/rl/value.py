"""Team- and suit-symmetric linear value function for the RL stretch goal.

Features come from one player's observation (relative scores, turn ownership,
seat-rotated hand sizes, and suit-invariant half-suit concentration metrics).
The target is the eventual set-difference (my_team - opp_team) for the
observer's team. Once trained via ridge regression on self-play trajectories,
`LinearValue` can be plugged into `ValueGuidedISMCTSAgent` to evaluate leaf
positions at the turn cutoff.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from litbot.cards import popcount
from litbot.game import Observation


def features(obs: Observation) -> np.ndarray:
    """Return a team- and suit-symmetric feature vector from `obs`."""
    spec = obs.spec
    me = obs.player
    my_team = spec.team(me)
    opp_team = 1 - my_team
    n_p = spec.n_players
    team_size = n_p // spec.n_teams
    init_hand = max(spec.n_cards / n_p, 1.0)
    win_scale = max(float(spec.win_threshold), 1.0)

    my_score = obs.scores[my_team]
    opp_score = obs.scores[opp_team]
    my_turn = 1.0 if obs.current_player == me else 0.0
    my_team_turn = 1.0 if spec.team(obs.current_player) == my_team else 0.0
    active_hand = obs.hand_sizes[obs.current_player] / init_hand

    xs: list[float] = [
        my_score / win_scale,
        opp_score / win_scale,
        (my_score - opp_score) / win_scale,
        my_turn,
        my_team_turn,
        my_team_turn * active_hand,
        (1.0 - my_team_turn) * active_hand,
    ]

    # Seat-rotated hand sizes: offset 0 is observer, even offsets are teammates,
    # odd offsets are opponents (since teams sit alternately).
    for offset in range(n_p):
        xs.append(obs.hand_sizes[(me + offset) % n_p] / init_hand)

    my_team_cards = sum(
        obs.hand_sizes[p] for p in range(n_p) if spec.team(p) == my_team
    )
    opp_team_cards = sum(
        obs.hand_sizes[p] for p in range(n_p) if spec.team(p) == opp_team
    )
    total_live = my_team_cards + opp_team_cards
    my_active = sum(
        1 for p in range(n_p) if spec.team(p) == my_team and obs.hand_sizes[p] > 0
    )
    opp_active = sum(
        1 for p in range(n_p) if spec.team(p) == opp_team and obs.hand_sizes[p] > 0
    )
    xs.extend(
        [
            my_team_cards / total_live if total_live > 0 else 0.5,
            (my_team_cards - opp_team_cards) / max(float(spec.n_cards), 1.0),
            my_active / max(float(team_size), 1.0),
            opp_active / max(float(team_size), 1.0),
        ]
    )

    # Suit-invariant aggregates over unclaimed half-suits.
    n_unclaimed = 0
    touched = 0
    majority = 0
    near_complete = 0
    complete = 0
    sq_sum = 0.0
    max_mine = 0
    half_thresh = (spec.ranks_per_half + 1) // 2
    for hs in range(spec.n_halfsuits):
        if obs.claimed[hs] >= 0:
            continue
        n_unclaimed += 1
        mine = popcount(obs.hand & spec.halfsuit_mask(hs))
        if mine > 0:
            touched += 1
        if mine >= half_thresh:
            majority += 1
        if mine >= max(spec.ranks_per_half - 1, 1):
            near_complete += 1
        if mine == spec.ranks_per_half:
            complete += 1
        frac = mine / spec.ranks_per_half
        sq_sum += frac * frac
        if mine > max_mine:
            max_mine = mine

    denom = float(n_unclaimed) if n_unclaimed > 0 else 1.0
    xs.extend(
        [
            n_unclaimed / max(float(spec.n_halfsuits), 1.0),
            touched / denom,
            majority / denom,
            near_complete / denom,
            complete / denom,
            sq_sum / denom,
            max_mine / max(float(spec.ranks_per_half), 1.0),
        ]
    )
    return np.asarray(xs, dtype=np.float64)


@dataclass
class LinearValue:
    w: np.ndarray
    b: float = 0.0

    def predict(self, obs: Observation) -> float:
        x = features(obs)
        return float(self.w @ x + self.b)

    def save(self, path) -> None:
        np.savez(path, w=self.w, b=np.array([self.b]))

    @classmethod
    def load(cls, path) -> "LinearValue":
        data = np.load(path)
        return cls(w=data["w"], b=float(data["b"][0]))


def _stack_dataset(games: Iterable) -> tuple[np.ndarray, np.ndarray]:
    xs = []
    ys = []
    for traj, y in games:
        for obs in traj:
            xs.append(features(obs))
            ys.append(float(y))
    if not xs:
        raise ValueError("no training data")
    return np.stack(xs), np.asarray(ys, dtype=np.float64)


def train_from_games(
    games: Iterable,
    l2: float = 1e-2,
) -> LinearValue:
    """Ridge regression: features -> eventual team set difference.

    `games` yields (list of Observation from one seat, final set-diff for that team).
    The bias term is not L2-penalized.
    """
    X, y = _stack_dataset(games)
    ones = np.ones((X.shape[0], 1), dtype=np.float64)
    A = np.concatenate([X, ones], axis=1)
    n_feat = A.shape[1]
    reg = l2 * np.eye(n_feat, dtype=np.float64)
    reg[-1, -1] = 0.0  # do not regularize intercept
    theta = np.linalg.solve(A.T @ A + reg, A.T @ y)
    return LinearValue(w=theta[:-1], b=float(theta[-1]))


def evaluate_model(model: LinearValue, games: Iterable) -> dict[str, float]:
    """Compute regression metrics on a set of (observations, target) trajectories."""
    X, y = _stack_dataset(games)
    preds = X @ model.w + model.b
    err = preds - y
    mse = float(np.mean(err * err))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    var_y = float(np.mean((y - np.mean(y)) ** 2))
    r2 = 1.0 - mse / var_y if var_y > 1e-12 else 0.0
    std_p = float(np.std(preds))
    std_y = float(np.std(y))
    corr = (
        float(np.mean((preds - np.mean(preds)) * (y - np.mean(y))) / (std_p * std_y))
        if std_p > 1e-12 and std_y > 1e-12
        else 0.0
    )
    return {
        "n_obs": int(y.size),
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "corr": corr,
    }


def train_and_validate(
    grouped_games: Sequence[list[tuple[list[Observation], float]]],
    *,
    val_fraction: float = 0.2,
    l2: float = 1e-2,
) -> tuple[LinearValue, dict[str, float], dict[str, float]]:
    """Split strictly by whole game, fit on train games, evaluate on train and val."""
    n_games = len(grouped_games)
    if n_games < 2:
        raise ValueError("need at least 2 games for a train/validation split")
    n_val = max(1, int(round(n_games * val_fraction)))
    n_train = n_games - n_val
    if n_train < 1:
        raise ValueError("val_fraction leaves no training games")

    train_items = [item for game in grouped_games[:n_train] for item in game]
    val_items = [item for game in grouped_games[n_train:] for item in game]
    model = train_from_games(train_items, l2=l2)
    train_metrics = evaluate_model(model, train_items)
    val_metrics = evaluate_model(model, val_items)
    train_metrics["n_games"] = n_train
    val_metrics["n_games"] = n_val
    return model, train_metrics, val_metrics
