"""Markov-chain sampler over current card locations.

Unknown cards are assigned to players under capacity and forbidden-location
constraints. A random swap chain mixes the assignment; samples that fail
the history-replay check are discarded. When few cards are unknown we fall
back to exact enumeration.
"""

from __future__ import annotations

import random
import time
from typing import Optional

from litbot.belief.constraints import (
    Constraints,
    assignment_consistent,
    constraints_from_obs,
    hands_from_assignment,
    reconstruct_initial,
)
from litbot.belief.enumerator import enumerate_consistent
from litbot.game import AskEvent, Observation

ENUMERATE_MAX_UNKNOWN = 7


def _requirements(obs, cons):
    """Unknown cards have never moved. Reverse known transfers to recover
    which asks require an additional stationary card in that half-suit.
    Claimed suits have no unknown cards and can be ignored.
    """
    known = reconstruct_initial(hands_from_assignment(obs, {}, cons), obs)
    required = set()
    for event in obs.history:
        if not isinstance(event, AskEvent):
            continue
        hs = obs.spec.halfsuit_of(event.card)
        if obs.claimed[hs] >= 0:
            continue
        if not known[event.asker] & obs.spec.halfsuit_mask(hs):
            required.add((event.asker, hs))
        if event.success:
            known[event.target] &= ~(1 << event.card)
            known[event.asker] |= 1 << event.card
    return required


def _matching(cons, required, rng):
    """Match cards to hand slots, reserving one slot per required half-suit."""
    slots = sorted(required)
    for player, capacity in enumerate(cons.remaining_capacity()):
        free = capacity - sum(p == player for p, _ in required)
        if free < 0:
            return None
        slots.extend([(player, None)] * free)
    choices = []
    for player, hs in slots:
        allowed = [c for c in cons.unknown_cards() if not cons.is_forbidden(player, c)
                   and (hs is None or cons.spec.halfsuit_of(c) == hs)]
        rng.shuffle(allowed)
        choices.append(allowed)
    owners = {}

    def assign(slot, seen):
        for card in choices[slot]:
            if card in seen:
                continue
            seen.add(card)
            if card not in owners or assign(owners[card], seen):
                owners[card] = slot
                return True
        return False

    for slot in sorted(range(len(slots)), key=lambda i: len(choices[i])):
        if not assign(slot, set()):
            return None
    return {card: slots[slot][0] for card, slot in owners.items()}


def _swap(asn, cons, rng, required, counts):
    a, b = rng.sample(list(asn), 2)
    pa, pb = asn[a], asn[b]
    if pa == pb or cons.is_forbidden(pb, a) or cons.is_forbidden(pa, b):
        return
    ha, hb = cons.spec.halfsuit_of(a), cons.spec.halfsuit_of(b)
    if ha != hb:
        for key in ((pa, ha), (pb, hb)):
            if key in required and counts[key] == 1:
                return
        counts[pa, ha] -= 1
        counts[pb, hb] -= 1
        counts[pa, hb] += 1
        counts[pb, ha] += 1
    asn[a], asn[b] = pb, pa


def sample_worlds(
    obs: Observation,
    n_samples: int,
    rng: random.Random,
    cons: Optional[Constraints] = None,
    burn: int = 80,
    sweep: int = 24,
    opponent_weight=None,
    deadline: float | None = None,
) -> list[tuple[dict[int, int], float]]:
    """Return a list of (assignment, weight).

    `opponent_weight(assignment) -> float` is an optional likelihood.
    """
    cons = cons or constraints_from_obs(obs)
    unknown = cons.unknown_cards()
    if len(unknown) <= ENUMERATE_MAX_UNKNOWN:
        worlds = enumerate_consistent(obs, cons, deadline=deadline)
        if not worlds:
            return []
        out = []
        if n_samples >= len(worlds):
            chosen = worlds
        else:
            chosen = [worlds[i] for i in rng.sample(range(len(worlds)), n_samples)]
        for asn in chosen:
            w = 1.0 if opponent_weight is None else max(opponent_weight(asn), 1e-12)
            out.append((asn, w))
        return out

    from collections import Counter

    if deadline is not None and time.perf_counter() >= deadline:
        return []
    required = _requirements(obs, cons)
    asn = _matching(cons, required, rng)
    if asn is None or not assignment_consistent(obs, asn, cons):
        return []
    counts = Counter((p, cons.spec.halfsuit_of(c)) for c, p in asn.items())
    for _ in range(burn):
        _swap(asn, cons, rng, required, counts)
    samples: list[tuple[dict[int, int], float]] = []
    guard = 0
    max_tries = max(n_samples * 20, 200)
    while len(samples) < n_samples and guard < max_tries:
        guard += 1
        if deadline is not None and time.perf_counter() >= deadline:
            break
        for _s in range(sweep):
            _swap(asn, cons, rng, required, counts)
        if not assignment_consistent(obs, asn, cons):
            continue
        w = 1.0 if opponent_weight is None else max(opponent_weight(asn), 1e-12)
        samples.append((dict(asn), w))
    return samples


def sample_hands(
    obs: Observation,
    n_samples: int,
    rng: random.Random,
    cons: Optional[Constraints] = None,
    opponent_weight=None,
) -> list[tuple[list[int], float]]:
    from litbot.belief.constraints import hands_from_assignment

    cons = cons or constraints_from_obs(obs)
    worlds = sample_worlds(obs, n_samples, rng, cons, opponent_weight=opponent_weight)
    return [(hands_from_assignment(obs, asn, cons), w) for asn, w in worlds]
