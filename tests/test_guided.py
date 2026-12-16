import random
from types import SimpleNamespace

from litbot.agents.factory import make_agent
from litbot.agents.guided import GuidedISMCTSAgent, TurnNode, _claim, _node
from litbot.agents.ismcts import ISMCTSAgent
from litbot.cards import STANDARD, TOY_6
from litbot.game import GameState, apply_move, new_game


def test_separate_agents_and_bounded_expansion():
    assert type(make_agent("ismcts")) is ISMCTSAgent
    agent = make_agent("ismcts-guided", iterations=60, seed=55)
    assert type(agent) is GuidedISMCTSAgent
    state = new_game(STANDARD, seed=7)
    move = agent.select(state.observe(state.current_player))
    apply_move(state, move)
    root = agent.last_root
    assert sum(root.visits.values()) == root.total == 60
    assert 1 <= len(root.visits) <= 8
    assert root.probability[move] > 0
    assert any(child.total > 0 for child in root.children.values())


def test_condition_on_successful_asks():
    # After P1 gives card 0, the second world is no longer possible.
    belief = SimpleNamespace(
        cons=SimpleNamespace(known_loc=[-1, -1, 3]),
        samples=[({0: 1, 1: 5}, 1), ({0: 5, 1: 1}, 3)],
    )
    asks = [("ask", 5, 1), ("ask", 1, 1), ("ask", 3, 2)]
    node = _node(asks, belief, random.Random(1), [("ask", 1, 0)])
    assert node.probability == dict(zip(asks, [1, 0, 1]))
    assert set(node.candidates) == {asks[0], asks[2]}


def test_claim_requires_correct_joint_ownership():
    a = [1, 8, 2, 16, 4, 32]
    b = [1, 8, 4, 16, 2, 32]
    obs = GameState(TOY_6, a, current_player=0).observe(0)
    expected = ("claim", 0, (0, 2, 4))
    assert _claim(obs, [(a, 8), (b, 2)], False) is None
    assert _claim(obs, [(a, 8), (b, 2)], True) == expected
    assert _claim(obs, [(a, 9), (b, 1)], False) == expected


def test_tied_visits_use_reward_then_probability():
    a, b = ("ask", 1, 0), ("ask", 3, 0)
    node = TurnNode([a, b], {a: .4, b: .6})
    node.visits.update({a: 4, b: 4})
    assert node.best() == b
    node.value[a] = 1
    assert node.best() == a


def test_zero_budget_is_legal_and_seeded():
    state = new_game(STANDARD, seed=1)
    obs = state.observe(state.current_player)
    moves = [GuidedISMCTSAgent(seed=8, time_budget=0).select(obs) for _ in range(2)]
    assert moves[0] == moves[1]
    apply_move(state, moves[0])
