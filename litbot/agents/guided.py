"""Turn-limited ISMCTS. Each child represents a publicly successful ask.

A miss ends our turn, so no opponent decision is made with the root player's
private knowledge. A hit conditions the node's belief on that observation.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field

from litbot.agents.determinize import state_from_sample
from litbot.agents.ismcts import ISMCTSAgent
from litbot.agents.random_agent import _solo_claims, _transfers
from litbot.game import (
    Move,
    apply_move,
    iter_unclaimed_halfsuits,
    legal_asks,
    legal_asks_from,
)


@dataclass
class TurnNode:
    candidates: list[Move]
    probability: dict[Move, float]
    visits: Counter = field(default_factory=Counter)
    value: Counter = field(default_factory=Counter)
    children: dict = field(default_factory=dict)
    total: int = 0

    def choose(self, exploration):
        # Progressive widening keeps early visits concentrated on plausible asks.
        width = 1 + math.isqrt(self.total)
        moves = self.candidates[:width]
        for m in moves:
            if not self.visits[m]:
                return m
        return max(
            moves,
            key=lambda m: self.value[m] / self.visits[m]
            + exploration * math.sqrt(math.log(self.total + 1) / self.visits[m]),
        )

    def best(self):
        return max(
            self.visits,
            key=lambda m: (
                self.visits[m],
                self.value[m] / self.visits[m],
                self.probability[m],
            ),
        )


def _node(asks, belief, rng, hits=()):
    # Unrequested cards never move during an uninterrupted sequence of hits.
    # Condition on their joint assignments instead of multiplying marginals.
    if not hits:
        probs = {m: belief.p_success(m[1], m[2]) for m in asks}
    else:
        known = belief.cons.known_loc
        worlds = [
            (a, w)
            for a, w in belief.samples
            if all(a.get(c, known[c]) == p for _, p, c in hits)
        ]
        total = sum(w for _, w in worlds)
        counts = Counter()
        for a, w in worlds:
            for c, p in a.items():
                counts[c, p] += w
        probs = {}
        for move in asks:
            _, p, c = move
            probs[move] = (
                float(known[c] == p) if known[c] >= 0 else counts[c, p] / total
            )
    peak = max(probs.values(), default=0)
    # Protect certain transfers and exclude very unlikely guesses.
    candidates = [
        m
        for m, p in probs.items()
        if p > 0 and p >= peak - (0 if peak >= 1 - 1e-9 else 0.12)
    ]
    rng.shuffle(candidates)
    candidates.sort(key=probs.get, reverse=True)
    return TurnNode(candidates, probs)


def _claim(obs, worlds, forced):
    """Choose the most probable complete, team-owned assignment."""
    spec = obs.spec
    team = spec.team_players(spec.team(obs.player))
    votes = Counter()
    total = sum(w for _, w in worlds)
    for hs in iter_unclaimed_halfsuits(obs.claimed):
        mask = spec.halfsuit_mask(hs)
        for hands, w in worlds:
            if sum((hands[p] & mask) for p in team) != mask:
                continue
            owners = tuple(
                next(p for p in team if hands[p] & (1 << c))
                for c in spec.cards_of_halfsuit(hs)
            )
            votes[("claim", hs, owners)] += w
    if votes:
        move, weight = votes.most_common(1)[0]
        if forced or weight >= 0.90 * total:
            return move
    return None


class GuidedISMCTSAgent(ISMCTSAgent):
    name = "ismcts-guided"

    def select(self, obs):
        start = time.perf_counter()
        deadline = (
            None
            if self.time_budget is None
            else start + max(0, self.time_budget - min(0.003, 0.05 * self.time_budget))
        )
        self.last_root = None
        solo = _solo_claims(obs)
        if solo:
            return solo[0]
        passes = _transfers(obs)
        if passes:
            return self.rng.choice(passes)
        belief = self.engine.infer(obs, deadline=deadline)
        worlds = belief.sampled_state_hands()
        asks = legal_asks_from(
            obs.spec, obs.player, obs.hand, obs.hand_sizes, obs.claimed
        )
        if worlds:
            claim = _claim(obs, worlds, not asks)
            if claim:
                return claim
        if not worlds or not asks:
            return self._greedy.choose_from_belief(obs, belief)

        root = _node(asks, belief, self.rng)
        self.last_root = root
        if not root.candidates:
            return self._greedy.choose_from_belief(obs, belief)
        weights = [w for _, w in worlds]
        for _ in range(self.iterations):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            hands, _weight = self.rng.choices(worlds, weights=weights, k=1)[0]
            self._simulate(root, state_from_sample(obs, hands), belief)
        return (
            root.best() if root.total else self._greedy.choose_from_belief(obs, belief)
        )

    def _simulate(self, root, state, belief):
        node = root
        hits = []
        path = []
        reward = 0.0
        spec = state.spec
        player = state.current_player
        team = spec.team_players(spec.team(player))
        for depth in range(max(1, self.rollout_cutoff)):
            if not node.candidates:
                break
            move = node.choose(self.exploration)
            path.append((node, move))
            state = apply_move(state, move, record=False)
            if state.current_player != player:
                break
            hits.append(move)
            mask = spec.halfsuit_mask(spec.halfsuit_of(move[2]))
            held = sum((state.hands[p] & mask).bit_count() for p in team)
            # Reward retained turns and especially completing the team's set.
            reward += 0.6**depth * (1 + 0.5 * (held == spec.ranks_per_half))
            if depth + 1 >= self.rollout_cutoff:
                break
            if move not in node.children:
                node.children[move] = _node(legal_asks(state), belief, self.rng, hits)
            node = node.children[move]
        for parent, move in path:
            parent.total += 1
            parent.visits[move] += 1
            parent.value[move] += reward
