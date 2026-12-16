"""Single additions to the original ISMCTS policy for the fixed-work study."""
import math
from litbot.agents.guided import _claim
from litbot.agents.ismcts import ISMCTSAgent, _Node
from litbot.game import apply_move, legal_asks_from


class GuidanceOnly(ISMCTSAgent):
    name = "ismcts-guidance-only"

    def _before_search(self, obs, belief, worlds):
        asks = legal_asks_from(
            obs.spec, obs.player, obs.hand, obs.hand_sizes, obs.claimed
        )
        prob = {m: belief.p_success(m[1], m[2]) for m in asks}
        peak = max(prob.values(), default=0)
        cutoff = peak if peak >= 1 - 1e-9 else peak - 0.12
        self.allowed = {m for m, p in prob.items() if p > 0 and p >= cutoff}

    def _tree_moves(self, node, state, belief, team, at_root):
        moves = super()._tree_moves(node, state, belief, team, at_root)
        if at_root and self.allowed:
            return [m for m in moves if m[0] != "ask" or m in self.allowed]
        return moves


class WideningOnly(ISMCTSAgent):
    name = "ismcts-widening-only"

    def _tree_moves(self, node, state, belief, team, at_root):
        moves = super()._tree_moves(node, state, belief, team, at_root)
        expanded = [m for m in moves if m in node.children]
        width = 1 + math.isqrt(sum(node.n.values()))
        # Keep legal children and expand uniformly when a slot opens.
        return expanded if len(expanded) >= width else moves


class ClaimsOnly(ISMCTSAgent):
    name = "ismcts-claims-only"

    def _before_search(self, obs, belief, worlds):
        asks = legal_asks_from(
            obs.spec, obs.player, obs.hand, obs.hand_sizes, obs.claimed
        )
        claim = _claim(obs, worlds, forced=not asks)
        if claim or asks:
            return claim
        return self._greedy.choose_from_belief(obs, belief)

    def _tree_moves(self, node, state, belief, team, at_root):
        moves = super()._tree_moves(node, state, belief, team, at_root)
        # The joint vote is the only source of voluntary root claims.
        return [m for m in moves if m[0] != "claim"] if at_root else moves


class HorizonOnly(ISMCTSAgent):
    name = "ismcts-horizon-only"

    def _iterate(self, root, state, root_team, belief):
        # Retain baseline action sets, expansion, and root tie breaking. Each
        # simulation follows only the current player's turn, as in Guided.
        path = []
        node = root
        player = state.current_player
        team = state.spec.team_players(root_team)
        reward = 0.0
        for depth in range(self.rollout_cutoff):
            if state.is_terminal() or state.current_player != player:
                break
            moves = self._tree_moves(node, state, belief, root_team, depth == 0)
            if not moves:
                break
            for move in moves:
                node.avail[move] = node.avail.get(move, 0) + 1
            untried = [m for m in moves if m not in node.children]
            if untried:
                move = self.rng.choice(untried)
                node.children[move] = _Node()
            else:
                move = max(moves, key=lambda m: node.ucb(m, self.exploration))
            path.append((node, move))
            node = node.children[move]
            state = apply_move(state, move, record=False)
            if move[0] == "ask" and state.current_player == player:
                mask = state.spec.halfsuit_mask(state.spec.halfsuit_of(move[2]))
                held = sum((state.hands[p] & mask).bit_count() for p in team)
                reward += 0.6**depth * (1 + 0.5 * (held == state.spec.ranks_per_half))
            elif move[0] == "claim":
                # Baseline tree offers only correct claims in this sampled deal.
                reward += 0.6**depth
        for parent, move in path:
            parent.n[move] = parent.n.get(move, 0) + 1
            parent.w[move] = parent.w.get(move, 0.0) + reward


VARIANTS = {
    cls.name: cls for cls in (GuidanceOnly, WideningOnly, ClaimsOnly, HorizonOnly)
}
