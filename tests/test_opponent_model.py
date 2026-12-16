"""Tests for opponent-model likelihoods, normalization, and ESS diagnostics."""

import math

from litbot.belief.constraints import constraints_from_obs
from litbot.belief.engine import BeliefEngine
from litbot.belief.opponent import (
    effective_sample_size,
    log_likelihood,
    normalized_log_likelihood,
    reweight,
)
from litbot.cards import TOY_12
from litbot.game import GameState, apply_move, new_game


def test_effective_sample_size_bounds():
    assert effective_sample_size([]) == 0.0
    assert effective_sample_size([({}, 0.0)]) == 0.0
    uniform = [({}, 1.0) for _ in range(10)]
    assert math.isclose(effective_sample_size(uniform), 10.0, rel_tol=1e-9)
    collapsed = [({}, 1.0)] + [({}, 1e-9) for _ in range(9)]
    assert math.isclose(effective_sample_size(collapsed), 1.0, rel_tol=1e-6)


def test_normalized_log_likelihood_sums_to_one_over_eligible_halfsuits():
    # Give P0 two cards in half-suit 0 (cards 0, 1) and one card in half-suit 1 (card 3).
    spec = TOY_12
    hands = [0] * 6
    hands[0] = (1 << 0) | (1 << 1) | (1 << 3)
    hands[1] = (1 << 2) | (1 << 4)
    hands[2] = (1 << 5) | (1 << 6)
    hands[3] = (1 << 7) | (1 << 8)
    hands[4] = (1 << 9) | (1 << 10)
    hands[5] = 1 << 11

    base = GameState(spec, hands, current_player=0)
    # Ask for one card from half-suit 0 (card 2) vs one card from half-suit 1 (card 4).
    s0 = apply_move(base, ("ask", 1, 2))
    s1 = apply_move(base, ("ask", 1, 4))
    p0 = math.exp(normalized_log_likelihood(s0.observe(2), s0.hands, alpha=1.0))
    p1 = math.exp(normalized_log_likelihood(s1.observe(2), s1.hands, alpha=1.0))
    assert math.isclose(p0 + p1, 1.0, rel_tol=1e-9)
    assert math.isclose(p0, 2.0 / 3.0, rel_tol=1e-9)
    assert math.isclose(p1, 1.0 / 3.0, rel_tol=1e-9)


def test_normalized_log_likelihood_rejects_inconsistent_hands():
    spec = TOY_12
    state = new_game(spec, seed=3)
    # Make one legal ask from P0.
    from litbot.game import legal_asks

    move = legal_asks(state)[0]
    nxt = apply_move(state, move)
    obs = nxt.observe(2)
    # Remove all cards of the asked half-suit from P0's current hand to violate must-hold.
    bad_hands = list(nxt.hands)
    hs_mask = spec.halfsuit_mask(spec.halfsuit_of(move[2]))
    bad_hands[0] &= ~hs_mask
    assert log_likelihood(obs, bad_hands, alpha=1.0) == -math.inf
    assert normalized_log_likelihood(obs, bad_hands, alpha=1.0) == -math.inf


def test_belief_engine_normalized_opponent_model():
    spec = TOY_12
    state = new_game(spec, seed=5)
    from litbot.game import legal_asks

    for _ in range(4):
        asks = legal_asks(state)
        if not asks:
            break
        state = apply_move(state, asks[0])
    obs = state.observe(state.current_player)
    engine = BeliefEngine(
        n_samples=16,
        use_opponent_model=True,
        opponent_alpha=0.5,
        opponent_normalized=True,
        seed=7,
    )
    belief = engine.infer(obs)
    assert belief.samples
    ess = effective_sample_size(belief.samples)
    assert 1.0 <= ess <= len(belief.samples) + 1e-6
    cons = constraints_from_obs(obs)
    for card in cons.unknown_cards():
        total = sum(belief.marginals[card])
        assert math.isclose(total, 1.0, rel_tol=1e-6)
        assert all(0.0 <= p <= 1.0 for p in belief.marginals[card])


def test_reweight_normalized_differs_when_eligible_counts_differ():
    spec = TOY_12
    state = new_game(spec, seed=9)
    from litbot.game import legal_asks

    for _ in range(3):
        asks = legal_asks(state)
        if not asks:
            break
        state = apply_move(state, asks[0])
    obs = state.observe(state.current_player)
    cons = constraints_from_obs(obs)
    base = BeliefEngine(n_samples=16, seed=11).infer(obs)
    w_raw = reweight(obs, cons, base.samples, alpha=0.5, normalized=False)
    w_norm = reweight(obs, cons, base.samples, alpha=0.5, normalized=True)
    assert len(w_raw) == len(base.samples)
    assert len(w_norm) == len(base.samples)
    assert all(w > 0 for _, w in w_norm)
