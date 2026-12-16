import pytest

from litbot.agents.factory import make_agent
from scripts.summarize_study import summarize
from web import app as w
from web.study import CONDITIONS, EXPERIENCE, QUESTIONS, database, load, read_studies


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setitem(w.app.config, "TESTING", True)
    monkeypatch.setitem(w.app.config, "DATABASE", tmp_path / "tests.sqlite3")
    return w.app.test_client()


def get_record(path):
    with database(w.app.config["DATABASE"]) as db:
        return load(db, path.split("/")[-1])


def post(c, path, action, **data):
    rev, _ = get_record(path)
    result = c.post(
        path + "/act",
        data=dict(action=action, revision=rev, **data),
        follow_redirects=True,
    )
    assert result.status_code == 200
    return result


def start(c):
    r = c.post("/new", data=dict(mode="study", experience=EXPERIENCE[0], agree="yes"))
    assert r.status_code == 302
    path = r.location
    assert "Practice" in c.get(path).text
    post(
        c, path, "move", kind="claim", halfsuit=0, **{f"owner_{i}": 2 for i in range(6)}
    )
    result = post(c, path, "begin")
    assert "Game 1 of 2" in result.text
    assert "greedy" not in result.text.lower() and "ismcts" not in result.text.lower()
    return path


def finish(c, path):
    agent = make_agent("greedy", seed=42)
    for _ in range(200):
        _, rec = get_record(path)
        game = w.current(rec)
        if game["result"]:
            assert game["result"]["finished"]
            break
        state = w.restore(game)
        if state.current_player:
            post(c, path, "advance")
            continue
        move = agent.select(state.observe(0))
        if move[0] == "ask":
            post(c, path, "move", kind="ask", target=move[1], card=move[2])
        elif move[0] == "claim":
            post(
                c,
                path,
                "move",
                kind="claim",
                halfsuit=move[1],
                **{f"owner_{i}": v for i, v in enumerate(move[2])},
            )
        else:
            post(c, path, "move", kind="pass", dest=move[1])
    else:
        pytest.fail("did not finish")
    page = c.get(path).text
    assert "Save feedback" in page
    assert page.count("<li class=") == len(game["moves"])


def test_full_study_and_summary(client):
    for i in range(2):
        path = start(client)
        for number in range(2):
            finish(client, path)
            revision, rec = get_record(path)
            assert rec["games"][number]["teammate"] == CONDITIONS[(i + number) % 2]
            assert rec["games"][number]["seed"] == 100000 + number
            data = {key: "4" if i == number else "5" for key in QUESTIONS}
            if i == number == 0:
                data["claims"] = "na"
            saved = post(client, path, "feedback", **data)
            assert "saved" in saved.text
            assert (
                client.post(
                    path + "/act",
                    data=dict(revision=revision, action="feedback", **data),
                ).status_code
                == 303
            )
            assert get_record(path)[0] == revision + 1
            if number == 0:
                post(client, path, "next")
        assert "Thank you" in post(client, path, "preference", choice=str(2 - i)).text
    stats, rows = summarize(read_studies(w.app.config["DATABASE"]))
    assert len(rows) == 4 and stats["complete_pairs"] == 2
    assert stats["preference"] == {"ismcts-guided": 2}
    assert stats["ratings"]["claims"]["paired_n"] == 1
    assert stats["ratings"]["trust"]["guided_minus_greedy"] == 1


def test_validation_privacy_and_stale_forms(client):
    assert client.post("/new", data={"mode": "study"}).status_code == 400
    path = start(client)
    assert w.app.test_client().get(path).status_code == 404
    rev, rec = get_record(path)
    for payload in [
        dict(action="feedback"),
        dict(action="begin"),
        dict(action="move", kind="ask", target=2, card=0),
    ]:
        assert (
            client.post(path + "/act", data=dict(revision=rev, **payload)).status_code
            == 400
        )
    assert get_record(path) == (rev, rec)
    assert summarize(read_studies(w.app.config["DATABASE"]))[0]["complete_pairs"] == 0


def test_free_play_and_cap(client, monkeypatch):
    monkeypatch.setitem(w.app.config, "MAX_PLIES", 1)
    assert "Guided ISMCTS" in client.get("/").text
    path = client.post(
        "/new",
        data=dict(mode="free", teammate="ismcts-guided", opponent="pimc", seed=0),
    ).location
    assert "Guided ISMCTS" in client.get(path).text
    page = post(
        client,
        path,
        "move",
        kind="claim",
        halfsuit=0,
        **{f"owner_{i}": 2 for i in range(6)},
    )
    assert "unfinished" in page.text
    assert (
        client.post(
            path + "/act", data=dict(revision=1, action="feedback", asks="9")
        ).status_code
        == 400
    )
    assert (
        "Thank you"
        in post(client, path, "feedback", **{k: "3" for k in QUESTIONS}).text
    )
    assert not list(read_studies(w.app.config["DATABASE"]))


def test_browser_claim_data(client):
    import json
    import re

    page = client.post(
        "/new",
        data=dict(mode="free", teammate="greedy", opponent="greedy", seed=7),
        follow_redirects=True,
    )
    sets = json.loads(re.search("data-sets='([^']+)'", page.text).group(1))
    assert len(sets) == 8
    assert [card["id"] for group in sets for card in group["cards"]] == list(range(48))
