import json
import math
import random
from pathlib import Path

import pytest

from litbot.agents.factory import make_agent
from litbot.belief.constraints import assignment_consistent, constraints_from_obs
from litbot.belief.sampler import sample_worlds
from litbot.cards import STANDARD, TOY_6
from litbot.eval.reporting import behavior, calibration_tables, interval, match_summary
from litbot.eval.study import evaluate_state, paired_games
from litbot.game import apply_move, new_game


def test_full_deck_samples_replay_after_transfers_and_misses():
    rng = random.Random(5)
    state = new_game(STANDARD, 0)
    players = [make_agent("greedy", seed=i, n_samples=8) for i in range(6)]
    for i in range(60):
        if state.is_terminal():
            break
        p = state.current_player
        obs = state.observe(p)
        if i % 5 == 0:
            cons = constraints_from_obs(obs)
            worlds = sample_worlds(obs, 8, rng, cons)
            assert worlds
            assert all(assignment_consistent(obs, a, cons) for a, _ in worlds)
        state = apply_move(state, players[p].select(obs))
    assert i > 20


def test_calibration_exact_and_matched_failures():
    rows = evaluate_state(new_game(TOY_6, 2), 0, 128, 7)
    trace = {"rows": [dict(r, stage="early") for r in rows]}
    summary, bins = calibration_tables([trace])
    assert bins
    for r in summary:
        assert r["predictions"] == 25
        assert r["brier"] == pytest.approx(.16)
        assert r["mae_to_exact"] == pytest.approx(0)
    trace["rows"][-1]["failed"] = True
    summary, bins = calibration_tables([trace])
    assert not bins
    assert all(r["brier"] is None for r in summary)


def test_pair_summary_swap_and_exclusions():
    first = dict(finished=True, swapped=False, scores=[5, 2], winner=0, plies=10)
    second = dict(finished=True, swapped=True, scores=[4, 4], winner=None, plies=8)
    pairs = [[first, second], [first, dict(second, finished=False)]]
    row = match_summary("test", {"teams": ["a", "b"]}, pairs)
    assert row["complete_pairs"] == row["unfinished"] == 1
    assert row["mean_margin"] == 1.5 and row["mean_sets"] == 4.5
    assert row["win_rate"] == row["draw_rate"] == .5
    lo, hi = interval([.5] * 30)
    assert 0 < lo < .5 < hi < 1
    assert math.isclose(1 - hi, lo)


def test_decisions_use_actual_side_and_agent():
    decisions = [dict(player=1, seconds=.02, ask=False),
                 dict(player=1, seconds=.04, claim=True),
                 dict(player=0, seconds=.01, ask=True)]
    game = dict(swapped=True, names=["greedy", "ismcts"], decisions=decisions)
    a, b = behavior("mixed", [[game]], .03)
    assert a["side"] == "A" and a["agent"] == "ismcts"
    assert a["over_cap"] == 1 and a["ask_rate"] == 0 and a["claim_accuracy"] == 1
    assert b["ask_rate"] == 1 and b["claim_accuracy"] is None


def test_paired_games_reproducible_without_clock():
    cfg = json.loads((Path(__file__).parents[1] / "experiments/pilot.json").read_text())
    cfg.update(deck=12, replay=True)
    condition = cfg["conditions"]["mixed"]
    pairs = [paired_games(cfg, condition, 7) for _ in range(2)]
    assert pairs[0][1]["names"][1] == "ismcts"
    for one, two in zip(*pairs):
        assert [d["move"] for d in one["decisions"]] == [d["move"] for d in two["decisions"]]
        assert len(one["decisions"]) == one["plies"]
