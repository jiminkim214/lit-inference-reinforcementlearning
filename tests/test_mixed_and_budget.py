"""Tests for mixed-team Guided ISMCTS lineups and factory variants."""

from litbot.agents.factory import make_agent
from litbot.cards import TOY_12
from litbot.eval.study import paired_games
from litbot.game import apply_move, new_game


def test_ismcts_guided_om_plays_legal_move():
    state = new_game(TOY_12, seed=2)
    agent = make_agent("ismcts-guided-om", seed=3, n_samples=8, iterations=12, rollout_cutoff=6)
    move = agent.select(state.observe(state.current_player))
    nxt = apply_move(state, move)
    assert nxt.invariant_errors() == []


def test_mixed_guided_paired_games_finish():
    config = {
        "deck": 12,
        "samples": 8,
        "iterations": 10,
        "pimc_depth": 1,
        "max_plies": 400,
    }
    condition = {"teams": ["ismcts-guided+greedy+greedy", "greedy"]}
    pair = paired_games(config, condition, seed=4)
    assert len(pair) == 2
    assert pair[0]["swapped"] is False
    assert pair[1]["swapped"] is True
    assert pair[0]["names"] == ["ismcts-guided", "greedy", "greedy", "greedy", "greedy", "greedy"]
    assert pair[1]["names"] == ["greedy", "ismcts-guided", "greedy", "greedy", "greedy", "greedy"]
    assert all(g["finished"] for g in pair)
