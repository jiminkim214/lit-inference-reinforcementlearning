"""Local, single-computer Literature sessions for free play and paired studies."""
import json
import os
import secrets
import sys
import time
from pathlib import Path

from flask import Flask, abort, redirect, render_template, request, url_for

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from litbot.agents.factory import make_agent
from litbot.agents.random_agent import _transfers
from litbot.cards import STANDARD, card_name
from litbot.game import apply_move, legal_asks, new_game
from litbot.serialize import obs_to_dict
from web.study import DEFAULT_DB, EXPERIENCE, QUESTIONS, assign, database, load, save

app = Flask(__name__)
app.config.update(
    DATABASE=os.environ.get("LITBOT_DB", str(DEFAULT_DB)),
    MAX_CONTENT_LENGTH=32768,
    MAX_PLIES=1000,
)
POLICIES = {
    "greedy": "Greedy",
    "ismcts-guided": "Guided ISMCTS",
    "ismcts": "Original ISMCTS",
    "pimc": "PIMC",
    "random": "Random",
    "greedy-om": "Greedy + opponent model",
    "ismcts-om": "ISMCTS + opponent model",
    "pimc-om": "PIMC + opponent model",
}


@app.after_request
def privacy(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


def form_choice(name, choices):
    value = request.form.get(name)
    if value not in choices:
        abort(400, "Please go back and complete every required field.")
    return value


def game_record(teammate, opponent, seed):
    return dict(
        teammate=teammate,
        opponent=opponent,
        seed=seed,
        moves=[],
        since=0,
        started=time.time(),
        result=None,
        feedback=None,
    )


def restore(game):
    state = new_game(STANDARD, seed=game["seed"])
    for move in game["moves"]:
        state = apply_move(state, tuple(move))
    return state


def bot(game, player, ply):
    kind = game["teammate" if player % 2 == 0 else "opponent"]
    options = {}
    if kind.startswith("ismcts"):
        options.update(n_samples=32, iterations=60, rollout_cutoff=12, time_budget=1.0)
    elif kind.startswith("pimc"):
        options.update(n_samples=32, inner_depth=1)
    elif kind.startswith("greedy"):
        options.update(n_samples=32)
    # Independent per-decision random streams allow exact resumption after restart.
    return make_agent(kind, seed=game["seed"] * 10000 + ply * 6 + player, **options)


def play(game, state, move):
    state = apply_move(state, move)
    game["moves"].append(move)
    if state.is_terminal() or state.plies >= app.config["MAX_PLIES"]:
        game["result"] = dict(
            scores=state.scores,
            winner=state.winner(),
            plies=state.plies,
            finished=state.is_terminal(),
            ended=time.time(),
        )
    return state


def advance(game, state):
    # Short batches let the browser show progress and checkpoint long AI streaks.
    for _ in range(12):
        p = state.current_player
        if game["result"] or p == 0:
            return
        move = bot(game, p, state.plies).select(state.observe(p))
        state = play(game, state, move)


@app.get("/")
def index():
    return render_template("index.html", policies=POLICIES, experience=EXPERIENCE)


@app.post("/new")
def new():
    mode = form_choice("mode", ("free", "study"))
    token = secrets.token_urlsafe(24)
    rec = dict(
        mode=mode,
        code=secrets.token_hex(5).upper(),
        games=[],
        created=time.time(),
        phase="play",
        preference=None,
    )
    if mode == "study":
        rec["experience"] = form_choice("experience", EXPERIENCE)
        form_choice("agree", ("yes",))
        rec["practice"] = game_record("greedy", "greedy", 90001)
    else:
        try:
            seed = int(request.form.get("seed") or secrets.randbelow(10**7))
            if not 0 <= seed < 2**31:
                raise ValueError
        except ValueError:
            abort(400, "Choose a seed from 0 to 2147483647.")
        rec["games"].append(
            game_record(
                form_choice("teammate", POLICIES),
                form_choice("opponent", POLICIES),
                seed,
            )
        )
    with database(app.config["DATABASE"]) as db:
        db.execute("INSERT INTO sessions VALUES (?,0,?)", (token, json.dumps(rec)))
    response = redirect(url_for("game", gid=token))
    response.set_cookie("litbot", token, httponly=True, samesite="Strict")
    return response


def read(gid):
    if request.cookies.get("litbot") != gid:
        abort(404, "This session is unavailable. Start a new session on this browser.")
    with database(app.config["DATABASE"]) as db:
        row = load(db, gid)
    if not row:
        abort(404)
    return row


def current(rec):
    return rec["games"][-1] if rec["games"] else rec["practice"]


@app.get("/game/<gid>")
def game(gid):
    revision, rec = read(gid)
    study = rec["mode"] == "study"
    number = len(rec["games"])
    ctx = dict(
        gid=gid,
        revision=revision,
        study=study,
        number=number,
        phase=rec["phase"],
        code=rec["code"],
        questions=QUESTIONS,
        policies=POLICIES,
    )
    if rec["phase"] != "play":
        return render_template("game.html", **ctx)
    game = current(rec)
    state = restore(game)
    obs = state.observe(0)
    view = obs_to_dict(obs)
    events = [e.to_dict(STANDARD) for e in obs.history]
    recent = events[game["since"] :]
    for event in events:
        if event["type"] == "claim":
            event["owners"] = [
                (card_name(c), p)
                for c, p in zip(
                    STANDARD.cards_of_halfsuit(event["halfsuit"]), event["actual"]
                )
            ]
    asks = legal_asks(state) if not game["result"] and state.current_player == 0 else []
    return render_template(
        "game.html",
        **ctx,
        view=view,
        events=events,
        recent=recent,
        result=game["result"],
        lineup=None if study else [game["opponent"], game["teammate"]],
        seed=None if study else game["seed"],
        transfers=_transfers(obs),
        targets=sorted({m[1] for m in asks}),
        cards={m[2]: card_name(m[2]) for m in asks},
    )


def human_move(state):
    kind = form_choice("kind", ("ask", "claim", "pass"))
    if kind == "ask":
        move = ("ask", int(request.form["target"]), int(request.form["card"]))
        if move in legal_asks(state):
            return move
    elif kind == "claim" and state.hands[0]:
        hs = int(request.form["halfsuit"])
        owners = tuple(int(request.form[f"owner_{i}"]) for i in range(6))
        if 0 <= hs < 8 and set(owners) <= {0, 2, 4}:
            return ("claim", hs, owners)
    elif kind == "pass":
        for move in _transfers(state.observe(0)):
            if move[1] == int(request.form["dest"]):
                return move
    raise ValueError


def comment(key):
    return request.form.get(key, "").strip()[:1500]


@app.post("/game/<gid>/act")
def act(gid):
    revision, rec = read(gid)
    back = redirect(url_for("game", gid=gid), code=303)
    if request.form.get("revision") != str(revision):
        return back
    action = request.form.get("action")
    phase = rec["phase"]
    entry = current(rec)
    if phase == "play" and action in ("move", "advance") and not entry["result"]:
        state = restore(entry)
        if action == "move" and state.current_player == 0:
            try:
                move = human_move(state)
                entry["since"] = state.plies
                state = play(entry, state, move)
            except ValueError:
                abort(400, "Invalid move. Go back and reload the table.")
        elif action != "advance" or state.current_player == 0:
            abort(400)
        advance(entry, state)
    elif phase == "play" and action == "begin" and not rec["games"] and entry["moves"]:
        with database(app.config["DATABASE"]) as db:
            db.execute("BEGIN IMMEDIATE")
            if load(db, gid)[0] != revision:
                return back
            rec["schedule"] = assign(db, gid)
            teammate, seed = rec["schedule"][0]
            rec["games"].append(game_record(teammate, "greedy", seed))
            del rec["practice"]
            save(db, gid, revision, rec)
        return back
    elif phase == "play" and action == "feedback" and entry["result"] and rec["games"]:
        ratings = {
            k: form_choice(k, ("1", "2", "3", "4", "5", "na")) for k in QUESTIONS
        }
        entry["feedback"] = dict(
            ratings=ratings, comments=comment("comments"), saved=time.time()
        )
        rec["phase"] = (
            "done"
            if rec["mode"] == "free"
            else ("break" if len(rec["games"]) == 1 else "compare")
        )
    elif phase == "break" and action == "next":
        teammate, seed = rec["schedule"][1]
        rec["games"].append(game_record(teammate, "greedy", seed))
        rec["phase"] = "play"
    elif phase == "compare" and action == "preference":
        rec["preference"] = dict(
            choice=form_choice("choice", ("1", "2", "equal", "unsure")),
            reason=comment("reason"),
            saved=time.time(),
        )
        rec["phase"] = "done"
    else:
        abort(400)
    with database(app.config["DATABASE"]) as db:
        save(db, gid, revision, rec)
    return back


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
