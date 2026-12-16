"""Tests for symmetric LinearValue features, validation split, and value-guided search."""

import numpy as np

from litbot.agents.factory import make_agent
from litbot.agents.value_guided import ValueGuidedISMCTSAgent
from litbot.cards import TOY_6, TOY_12
from litbot.game import GameState, Observation, apply_move, new_game
from litbot.rl.value import (
    LinearValue,
    evaluate_model,
    features,
    train_and_validate,
    train_from_games,
)


def test_features_finite():
    state = new_game(TOY_6, seed=0)
    x = features(state.observe(0))
    assert x.ndim == 1
    assert np.isfinite(x).all()


def test_features_team_swap_invariant():
    spec = TOY_12
    # Rotate all players by +1 (swapping team 0 and team 1) and swap scores/claimed.
    obs_a = Observation(
        spec=spec,
        player=0,
        hand=(1 << 0) | (1 << 1) | (1 << 3),
        hand_sizes=(3, 2, 1, 2, 2, 2),
        current_player=3,
        scores=(1, 0),
        claimed=(0, -1, -1, -1),
        history=(),
        plies=5,
    )
    obs_b = Observation(
        spec=spec,
        player=1,
        hand=(1 << 0) | (1 << 1) | (1 << 3),
        hand_sizes=(2, 3, 2, 1, 2, 2),
        current_player=4,
        scores=(0, 1),
        claimed=(1, -1, -1, -1),
        history=(),
        plies=5,
    )
    assert np.allclose(features(obs_a), features(obs_b))


def test_features_halfsuit_permutation_invariant():
    spec = TOY_12
    # Swap half-suit 0 (cards 0..2) with half-suit 2 (cards 6..8).
    obs_a = Observation(
        spec=spec,
        player=0,
        hand=(1 << 0) | (1 << 1),
        hand_sizes=(2, 2, 2, 2, 2, 2),
        current_player=0,
        scores=(0, 1),
        claimed=(-1, 1, -1, -1),
        history=(),
        plies=2,
    )
    obs_b = Observation(
        spec=spec,
        player=0,
        hand=(1 << 6) | (1 << 7),
        hand_sizes=(2, 2, 2, 2, 2, 2),
        current_player=0,
        scores=(0, 1),
        claimed=(-1, -1, -1, 1),
        history=(),
        plies=2,
    )
    assert np.allclose(features(obs_a), features(obs_b))


def test_ols_fit_and_roundtrip(tmp_path):
    state = new_game(TOY_6, seed=1)
    obs = [state.observe(0), state.observe(1)]
    model = train_from_games([(obs, 1.0), (obs, -1.0)])
    assert isinstance(model, LinearValue)
    v = model.predict(state.observe(0))
    assert np.isfinite(v)

    save_path = tmp_path / "val.npz"
    model.save(save_path)
    loaded = LinearValue.load(save_path)
    assert np.allclose(loaded.w, model.w)
    assert loaded.b == model.b


def test_train_and_validate_splits_by_game():
    spec = TOY_12
    grouped = []
    for seed in range(6):
        state = new_game(spec, seed=seed)
        # Synthetic clear signal: team 0 has score +1 on even seeds, -1 on odd seeds.
        s0, s1 = (1, 0) if seed % 2 == 0 else (0, 1)
        state = GameState(spec, list(state.hands), current_player=0, scores=[s0, s1])
        items = []
        for p in range(6):
            team = spec.team(p)
            y = float(s0 - s1) if team == 0 else float(s1 - s0)
            items.append(([state.observe(p)], y))
        grouped.append(items)
    model, tr, va = train_and_validate(grouped, val_fraction=0.33, l2=1e-2)
    assert tr["n_games"] == 4
    assert va["n_games"] == 2
    assert va["r2"] > 0.8
    ev = evaluate_model(model, grouped[-1])
    assert ev["rmse"] < 0.5


def test_value_guided_ismcts_plays_legal_move():
    state = new_game(TOY_12, seed=4)
    n_feat = features(state.observe(0)).size
    model = LinearValue(w=np.zeros(n_feat, dtype=np.float64), b=0.0)
    agent = ValueGuidedISMCTSAgent(
        iterations=12, n_samples=8, rollout_cutoff=6, seed=2, value_model=model
    )
    move = agent.select(state.observe(state.current_player))
    nxt = apply_move(state, move)
    assert nxt.invariant_errors() == []

    # Factory registration also works cleanly.
    factory_agent = make_agent(
        "ismcts-guided-value",
        iterations=10,
        n_samples=8,
        rollout_cutoff=6,
        seed=3,
        value_model=model,
    )
    move2 = factory_agent.select(state.observe(state.current_player))
    assert apply_move(state, move2).invariant_errors() == []
