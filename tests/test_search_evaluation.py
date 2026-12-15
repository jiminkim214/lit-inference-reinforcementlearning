import json

from litbot.agents.ismcts import ISMCTSAgent, _Node
from litbot.cards import STANDARD, TOY_12
from litbot.eval.tournament import GameResult, duplicate_pair, play_match, run_tournament, summarize
from litbot.game import apply_move, new_game


def test_opponent_selection_reverses_value_only():
    node = _Node()
    for move, value in [(("a",), 1), (("b",), -1)]:
        node.n[move] = node.avail[move] = 1
        node.w[move] = value
    assert max(node.n, key=lambda m: node.ucb(m, 1, 1)) == ("a",)
    assert max(node.n, key=lambda m: node.ucb(m, 1, -1)) == ("b",)


def test_search_uses_world_weights(monkeypatch):
    state = new_game(STANDARD, 0)
    obs = state.observe(state.current_player)
    agent = ISMCTSAgent(seed=0, iterations=3, use_opponent_model=True)
    belief = agent.engine.infer(obs)
    first, second = belief.sampled_state_hands()[:2]
    monkeypatch.setattr(belief, "sampled_state_hands", lambda: [(first[0], 0), (second[0], 1)])
    monkeypatch.setattr(agent.engine, "infer", lambda *a, **kw: belief)
    visited = []
    monkeypatch.setattr(agent, "_iterate", lambda root, s, *args: visited.append(s.hands))
    agent.select(obs)
    assert [tuple(h) for h in visited] == [tuple(second[0])] * 3


def test_zero_budget_avoids_search_and_repeat_inference(monkeypatch):
    state = new_game(STANDARD, 0)
    agent = ISMCTSAgent(seed=0, time_budget=0)
    def unexpected(*args, **kwargs):
        raise AssertionError("budget exhausted")
    monkeypatch.setattr(agent, "_iterate", unexpected)
    monkeypatch.setattr(agent._greedy.engine, "infer", unexpected)
    apply_move(state, agent.select(state.observe(state.current_player)))


def test_duplicate_summary_excludes_unfinished():
    a, b = duplicate_pair("greedy", "random")
    cutoff = play_match(a, max_plies=0)
    assert not cutoff.finished
    rows = [GameResult(1, a, [5, 2], 0, 10, 1),
            GameResult(1, b, [4, 4], None, 15, 1, True), cutoff]
    stats = summarize(rows)["greedy vs random"]
    assert stats["unfinished"] == 1
    assert stats["draw_rate"] == stats["win_rate"] == 0.5
    assert stats["avg_sets"] == 4.5
    assert summarize([cutoff])["greedy vs random"]["win_rate"] is None


def test_mixed_replay(tmp_path):
    path = tmp_path / "mixed.jsonl"
    rows = run_tournament([("greedy", "random")], games=1, spec=TOY_12,
                          mixed=True, replay=True, log_path=path)
    assert summarize(rows)["greedy+random+random vs random"]["games"] == 2
    for line in path.read_text().splitlines():
        game = json.loads(line)
        state = new_game(TOY_12, game["seed"])
        for entry in game["decisions"]:
            assert entry["player"] == state.current_player
            assert entry["seconds"] >= 0
            state = apply_move(state, tuple(entry["move"]))
        assert list(state.scores) == game["scores"]
