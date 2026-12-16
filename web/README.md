# LitBot facilitator guide

Run the study in person, on one computer with a modern browser, JavaScript
and cookies enabled. The server listens on loopback only. Do not expose the
Flask development server to the public internet.

## Before the session

From the repository root, with the project dependencies installed, run

```bash
python web/app.py
```

Open [the local table](http://127.0.0.1:5000). Keep the terminal running.
For a port conflict use `python -m flask --app web.app run --port 5027`
and visit http://127.0.0.1:5027 instead. Use **Free play** for demonstrations.
To rehearse the entire study without advancing the real condition order, stop
the live server and launch a separate rehearsal database instead.

```bash
LITBOT_DB=web/data/rehearsal.sqlite3 python web/app.py
```

Stop with Control+C and restart without the prefix before real participants.
Use the same real database throughout. Each browser profile has one active
session. Starting another deal in that profile replaces its access cookie.

## Run one participant

1. Recruit a volunteer outside the team. Explain that the class requires
   participant names and NetIDs in the report credits. Keep that roster
   separately, without game or response codes. Do not enter names in comments.
2. Open a fresh private browser window. Ask the volunteer to review **How to
   play**, select their experience and read the participation notice. They
   can decline or stop at any time. A partial session remains stored locally
   and is excluded from paired results.
3. Select **Start practice**. Demonstrate one request and the public history.
   Let the volunteer practice until comfortable. After at least one action,
   select **Begin game 1** when control returns. Practice is discarded.
4. Let them play without hints. P0 is the human and P2 and P4 are teammates.
   Each scored game ends at five sets or a 4–4 draw. Rate only the two
   teammates. Use N/A when a behavior did not occur.
5. After **Game 1 saved**, start game 2. After the second questionnaire, ask
   the participant to choose a preferred team or indicate no preference or
   uncertainty. Wait for **Thank you!** before closing all private windows.
6. For a server restart, restart in the same directory using the same database
   and reload the current game tab. Keep the tab and cookie until completion.
   Do not share game links or terminal request logs. A lost cookie requires
   a new session. Do not start two sessions for the same volunteer.

## Design and interpretation

The first study entrant to begin game 1 gets Greedy teammates first and
Guided ISMCTS second. The next gets the reverse order. Each consecutive pair
of entrants gets the same two distinct deals, with one deal per game position.
All opponents are Greedy. Incomplete participation can unbalance the order.
Use an even number of volunteers where practical. Do not reveal the condition
order before the preference question. Algorithm names and seeds are hidden in
the study games. Behavior may still give clues to the strategy.

Both teammate conditions request 32 sampled worlds. Guided uses up to 60
iterations, a 12-step horizon and a one-second decision target. The web
interface uses per-decision random seeds. The browser advances up to 12 AI
actions at a time. A 1,000-action limit marks a game unfinished.
A participant can consult the complete public history, newest first.

## Summarize privately

```bash
python scripts/summarize_study.py
```

The app stores coded sessions in `web/data/litbot.sqlite3`. No names or NetIDs
are requested by the software. The summary command reads that database and
replaces three local exports under `web/data/summary/`.

- `summary.json` reports completed pairs, exclusions, presentation order,
  experience, preferences, outcomes, and paired 1–5 rating means.
- `paired.csv` contains two rows per included participant. The preferred
  policy is repeated on both rows, so count preferences once per code.
- `comments.json` contains optional game comments and preference reasons.
  Review these privately and remove identifying details before quoting.

For each question the analysis uses only participants who rated both games
numerically. Report the paired count beside each mean. Positive differences
favor Guided. Free play, practice, incomplete sessions and pairs containing
a move-limit game do not enter the comparisons. Use `--db` and `--out` to
read or export elsewhere. Legacy feedback.jsonl is untouched and excluded.

Keep the database, exports, comments, terminal logs and credit roster private.
Git ignores web/data, but a manual project ZIP may still include it. Archive
tracked source files only and review the archive before submission.
