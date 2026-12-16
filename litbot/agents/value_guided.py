"""Guided ISMCTS augmented with a self-play LinearValue leaf evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from litbot.agents.guided import GuidedISMCTSAgent, _node
from litbot.game import apply_move, legal_asks
from litbot.rl.value import LinearValue

DEFAULT_VALUE_PATH = (
    Path(__file__).resolve().parents[2] / "results" / "summary" / "value_model.npz"
)


class ValueGuidedISMCTSAgent(GuidedISMCTSAgent):
    """Turn-limited Guided ISMCTS using a learned LinearValue at simulation cutoffs.

    At the end of each simulated turn (on a miss, empty candidates, or depth
    cutoff), adds a discounted potential-based value delta
    `value_weight * (0.6 ** steps) * (V(leaf) - V(root))` to the immediate
    hit/completion reward.
    """

    name = "ismcts-guided-value"

    def __init__(
        self,
        *args,
        value_model: Optional[LinearValue] = None,
        value_path: Optional[Path | str] = None,
        value_weight: float = 0.4,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.value_weight = value_weight
        if value_model is not None:
            self.value_model: Optional[LinearValue] = value_model
        else:
            path = Path(value_path) if value_path is not None else DEFAULT_VALUE_PATH
            self.value_model = LinearValue.load(path) if path.exists() else None
        self._root_value = 0.0

    def select(self, obs):
        self._root_value = (
            self.value_model.predict(obs) if self.value_model is not None else 0.0
        )
        return super().select(obs)

    def _simulate(self, root, state, belief):
        node = root
        hits = []
        path = []
        reward = 0.0
        spec = state.spec
        player = state.current_player
        team = spec.team_players(spec.team(player))
        steps = 0
        for depth in range(max(1, self.rollout_cutoff)):
            if not node.candidates:
                break
            move = node.choose(self.exploration)
            path.append((node, move))
            state = apply_move(state, move, record=False)
            steps = depth + 1
            if state.current_player != player:
                break
            hits.append(move)
            mask = spec.halfsuit_mask(spec.halfsuit_of(move[2]))
            held = sum((state.hands[p] & mask).bit_count() for p in team)
            reward += 0.6**depth * (1 + 0.5 * (held == spec.ranks_per_half))
            if depth + 1 >= self.rollout_cutoff:
                break
            if move not in node.children:
                node.children[move] = _node(legal_asks(state), belief, self.rng, hits)
            node = node.children[move]

        if self.value_model is not None and steps > 0:
            leaf_val = self.value_model.predict(state.observe(player))
            delta = max(-2.0, min(2.0, leaf_val - self._root_value))
            reward += self.value_weight * (0.6**steps) * delta

        for parent, move in path:
            parent.total += 1
            parent.visits[move] += 1
            parent.value[move] += reward
