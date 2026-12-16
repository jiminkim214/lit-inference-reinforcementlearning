from types import SimpleNamespace

import pytest

from litbot.agents.ablation import ClaimsOnly, GuidanceOnly, WideningOnly, VARIANTS
from litbot.agents.factory import make_agent
from litbot.agents.ismcts import _Node
from litbot.cards import STANDARD, TOY_6
from litbot.game import GameState, apply_move, legal_asks, new_game


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_ablation_seeded_and_legal(name):
    state = new_game(STANDARD, seed=5000)
    obs = state.observe(state.current_player)
    decisions = [
        make_agent(name, seed=1, iterations=10, n_samples=8).select(obs)
        for _ in range(2)
    ]
    assert decisions[0] == decisions[1]
    apply_move(state, decisions[0])


def test_guidance_filters_only_root():
    agent = GuidanceOnly()
    state = new_game(STANDARD, seed=5000)
    obs = state.observe(state.current_player)
    target = legal_asks(state)[0]
    belief = SimpleNamespace(
        p_success=lambda p, c: float((p, c) == target[1:]),
        team_owns_prob=lambda *args: 0,
    )
    agent._before_search(obs, belief, [])
    assert agent._tree_moves(_Node(), state, belief, obs.team(), True) == [target]
    assert len(agent._tree_moves(_Node(), state, belief, obs.team(), False)) > 1


def test_widening_reuses_children_until_width_increases():
    agent = WideningOnly()
    state = new_game(STANDARD, seed=5000)
    node = _Node()
    a, b = legal_asks(state)[:2]
    node.children = {a: _Node(), b: _Node()}
    node.n = {a: 2, b: 1}
    assert set(agent._tree_moves(node, state, None, 0, False)) == {a, b}
    node.n[b] += 1
    assert len(agent._tree_moves(node, state, None, 0, False)) > 2


def test_claims_only_uses_joint_probability():
    hands = [1, 8, 2, 16, 4, 32]
    obs = GameState(TOY_6, hands, current_player=0).observe(0)
    other = [1, 8, 4, 16, 2, 32]
    agent = ClaimsOnly()
    assert agent._before_search(obs, None, [(hands, 9), (other, 1)]) == (
        "claim",
        0,
        (0, 2, 4),
    )
    assert agent._before_search(obs, None, [(hands, 8), (other, 2)]) is None


def test_turn_horizon_stops_at_miss():
    state = GameState(TOY_6, [1, 8, 2, 16, 4, 32], current_player=0)
    node = _Node()
    agent = make_agent("ismcts-horizon-only", seed=5)
    belief = SimpleNamespace(team_owns_prob=lambda *args: 0)
    agent._iterate(node, state, 0, belief)
    assert sum(node.n.values()) == 1 and sum(node.w.values()) == 0
    assert not next(iter(node.children.values())).children
