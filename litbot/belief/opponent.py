"""Simple opponent model: asking behavior as extra evidence.

A player who asks about a half-suit must hold at least one card of it at
that time (already a hard constraint). Soft evidence: they are more likely
to ask from half-suits they hold more of. Repeated asks about the same
half-suit therefore up-weight worlds where they hold several of those cards.

Likelihood of an observed ask given a reconstructed initial deal is
proportional to (cards of that half-suit in the asker's hand at that time)^alpha.
"""

from __future__ import annotations

import math

from litbot.belief.constraints import reconstruct_initial
from litbot.cards import popcount
from litbot.game import AskEvent, ClaimEvent, Observation


def log_likelihood(
    obs: Observation,
    current_hands: list[int],
    alpha: float = 1.5,
) -> float:
    spec = obs.spec
    hands = reconstruct_initial(current_hands, obs)
    like = 0.0
    for event in obs.history:
        if isinstance(event, AskEvent):
            hs = spec.halfsuit_of(event.card)
            n = popcount(hands[event.asker] & spec.halfsuit_mask(hs))
            # Must be >= 1 if the deal is consistent; still guard.
            if not n:
                return -math.inf
            like += alpha * math.log(n)
            bit = 1 << event.card
            if event.success:
                hands[event.target] &= ~bit
                hands[event.asker] |= bit
        elif isinstance(event, ClaimEvent):
            start = event.halfsuit * spec.ranks_per_half
            hmask = spec.halfsuit_mask(event.halfsuit)
            for p in range(spec.n_players):
                hands[p] &= ~hmask
    return like


def likelihood_of_history(obs, current_hands, alpha=1.5):
    return math.exp(log_likelihood(obs, current_hands, alpha))


def reweight(obs, cons, samples, alpha):
    """Subtract the maximum log likelihood to avoid overflow on long games."""
    from litbot.belief.constraints import hands_from_assignment

    logs = [log_likelihood(obs, hands_from_assignment(obs, a, cons), alpha)
            for a, _ in samples]
    peak = max(logs, default=-math.inf)
    if peak == -math.inf:
        return []
    return [(a, math.exp(log_w - peak)) for (a, _), log_w in zip(samples, logs)]
