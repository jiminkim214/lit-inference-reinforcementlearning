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


def normalized_log_likelihood(
    obs: Observation,
    current_hands: list[int],
    alpha: float = 0.5,
) -> float:
    """Log-likelihood normalizing each ask across the asker's eligible half-suits.

    At each ask, the probability of choosing half-suit h is modeled as
    n_h^alpha / sum_{h' in eligible} n_{h'}^alpha, where eligible half-suits
    are unclaimed sets in which the asker holds between 1 and ranks_per_half-1
    cards.
    """
    spec = obs.spec
    hands = reconstruct_initial(current_hands, obs)
    claimed = [False] * spec.n_halfsuits
    like = 0.0
    for event in obs.history:
        if isinstance(event, AskEvent):
            hs = spec.halfsuit_of(event.card)
            asker_hand = hands[event.asker]
            n = popcount(asker_hand & spec.halfsuit_mask(hs))
            if n <= 0 or n >= spec.ranks_per_half:
                return -math.inf
            denom = 0.0
            for h in range(spec.n_halfsuits):
                if claimed[h]:
                    continue
                cnt = popcount(asker_hand & spec.halfsuit_mask(h))
                if 0 < cnt < spec.ranks_per_half:
                    denom += cnt ** alpha
            if denom <= 0.0:
                return -math.inf
            like += alpha * math.log(n) - math.log(denom)
            bit = 1 << event.card
            if event.success:
                hands[event.target] &= ~bit
                hands[event.asker] |= bit
        elif isinstance(event, ClaimEvent):
            claimed[event.halfsuit] = True
            hmask = spec.halfsuit_mask(event.halfsuit)
            for p in range(spec.n_players):
                hands[p] &= ~hmask
    return like


def likelihood_of_history(obs, current_hands, alpha=1.5):
    return math.exp(log_likelihood(obs, current_hands, alpha))


def effective_sample_size(samples) -> float:
    """Kish's effective sample size: (sum w)^2 / sum(w^2)."""
    if not samples:
        return 0.0
    total = sum(w for _, w in samples)
    sq = sum(w * w for _, w in samples)
    if total <= 0.0 or sq <= 0.0:
        return 0.0
    return (total * total) / sq


def reweight(obs, cons, samples, alpha, *, normalized: bool = False):
    """Subtract the maximum log likelihood to avoid overflow on long games."""
    from litbot.belief.constraints import hands_from_assignment

    fn = normalized_log_likelihood if normalized else log_likelihood
    logs = [fn(obs, hands_from_assignment(obs, a, cons), alpha)
            for a, _ in samples]
    peak = max(logs, default=-math.inf)
    if peak == -math.inf:
        return []
    return [(a, math.exp(log_w - peak)) for (a, _), log_w in zip(samples, logs)]
