"""Paired experiments. One checkpoint contains one seed in one condition."""
import time
from dataclasses import asdict

from litbot.agents.factory import make_agent
from litbot.belief.constraints import constraints_from_obs
from litbot.belief.counting import dp_marginals
from litbot.belief.engine import BeliefEngine
from litbot.belief.enumerator import exact_marginals
from litbot.cards import STANDARD, TOY_12
from litbot.eval.calibration import CalibrationPoint, binned_reliability
from litbot.eval.tournament import play_match
from litbot.game import apply_move, new_game


def paired_games(config, condition, seed):
    spec = STANDARD if config["deck"] == 48 else TOY_12
    samples = config["samples"]
    cap = condition.get("seconds")
    iterations = condition.get("iterations", config["iterations"])
    if cap is not None:
        iterations = 1000000  # clock, not the normal iteration count, stops search
    options = {}
    for name in {agent for team in condition["teams"] for agent in team.split("+")}:
        if name == "random":
            continue
        kw = dict(n_samples=samples)
        if name.startswith("ismcts"):
            kw.update(iterations=iterations, time_budget=cap, rollout_cutoff=12)
        if name == "pimc":
            kw.update(time_budget=cap, inner_depth=config["pimc_depth"])
        options[name] = kw
    a, b = condition["teams"]
    left = a.split("+") if "+" in a else [a] * 3
    right = b.split("+") if "+" in b else [b] * 3
    if len(left) != 3 or len(right) != 3:
        raise ValueError("Each team needs one policy or three seats")
    games = []
    for swapped in (False, True):
        names = [name for pair in zip(left, right) for name in pair]
        game = play_match(
            names,
            spec,
            seed,
            swapped,
            options,
            config.get("replay", False),
            config["max_plies"],
        )
        games.append(asdict(game))
        left, right = right, left
    return games


def evaluate_state(state, observer, samples, seed):
    """Score only unknown live cards. Hold the observation and Monte Carlo seed fixed."""
    obs = state.observe(observer)
    cons = constraints_from_obs(obs)
    cards = cons.unknown_cards()
    if not cards:
        return []
    players = [p for p in range(obs.spec.n_players) if p != observer]
    pairs = [(c, p) for c in cards for p in players]
    truth = [int(state.holder_of(c) == p) for c, p in pairs]
    rows = []
    reference = None
    methods = ["uniform", "dp", "sample", "opponent"]
    if len(cards) <= 8:
        methods.insert(0, "exact")
    for method in methods:
        start = time.perf_counter()
        count = None
        if method == "uniform":
            probs = [1 / len(players)] * len(pairs)
        else:
            if method in ("dp", "exact"):
                fn = dp_marginals if method == "dp" else exact_marginals
                marg, count = fn(obs)
            else:
                belief = BeliefEngine(
                    n_samples=samples,
                    seed=seed,
                    use_opponent_model=method == "opponent",
                ).infer(obs)
                marg, count = belief.marginals, len(belief.samples)
            probs = [marg[c][p] for c, p in pairs]
        elapsed = time.perf_counter() - start
        row = dict(
            method=method,
            seconds=elapsed,
            unknown=len(cards),
            count=count,
            ply=state.plies,
            observer=observer,
            failed=count == 0,
        )
        rows.append(row)
        if not row["failed"]:
            if method == "exact":
                reference = probs
            points = [
                CalibrationPoint(p, hit, player, card, state.plies)
                for p, hit, (card, player) in zip(probs, truth, pairs)
            ]
            row.update(
                n=len(pairs),
                bins=binned_reliability(points),
                squared=sum((p - y) ** 2 for p, y in zip(probs, truth)),
            )
            if reference is not None:
                row["absolute"] = sum(abs(p - q) for p, q in zip(probs, reference))
    return rows


def calibration_game(config, seed):
    spec = STANDARD if config["deck"] == 48 else TOY_12
    agents = [
        make_agent("greedy", n_samples=config["samples"], seed=seed * 17 + i)
        for i in range(6)
    ]
    state = new_game(spec, seed)
    moves = []
    while not state.is_terminal() and state.plies < config["max_plies"]:
        p = state.current_player
        move = agents[p].select(state.observe(p))
        moves.append(move)
        state = apply_move(state, move)
    finished = state.is_terminal()
    # Replay evenly spaced positions without retaining quadratic history copies.
    state = new_game(spec, seed)
    positions = {
        i * len(moves) // config["snapshots"] for i in range(config["snapshots"])
    }
    rows = []
    for i, move in enumerate(moves):
        if i in positions:
            stage = ("early", "middle", "late")[3 * i // len(moves)]
            for row in evaluate_state(
                state, seed % 6, config["samples"], seed * 100000 + i
            ):
                rows.append(dict(row, stage=stage))
        state = apply_move(state, move)
    return dict(
        finished=finished, plies=len(moves), positions=len(positions), rows=rows
    )
