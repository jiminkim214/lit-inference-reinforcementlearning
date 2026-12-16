# LitBot

LitBot plays **Literature**, a six-player card game where teammates must cooperate without discussing their hands. Can a player use the public history of asks and transfers to infer who holds each card and decide when to claim a set?

We built a rules engine, a probabilistic model of hidden hands, and agents that use those beliefs to choose moves. Under our [rules](RULES.md), any incorrect claim awards the half-suit to the opposing team. The first team to five half-suits wins.

## Experimental results

[Full findings](results/summary/README.md) · [Tournament results](results/summary/matches.csv) · [Decision metrics](results/summary/decisions.csv) · [Paired comparisons](results/summary/contrasts.csv)

We ran **1,440 tournament games** across three rounds. Each matchup used 30 deals played twice, with teams swapping seats. Four games reached the move limit. Excluding both games in each affected pair left 1,432 games for outcome estimates.

**Filtering unlikely asks produced the largest gain among the four changes tested individually.** Against greedy, that change alone improved the original agent’s average set margin by 3.85 sets per game. The full guided agent won one more game than the agent using ask guidance alone. The difference was too small to establish an advantage on these deals.

![Wins, draws and losses against greedy for six ISMCTS variants, followed by two comparisons against PIMC](results/summary/comparison.png)

**Guided ISMCTS and PIMC each won 18 games and drew 24** with a shared 100 ms decision budget. Guided ISMCTS averaged 88.6 ms per move and PIMC averaged 91.7 ms. Both occasionally exceeded the target.

### Predicting hidden cards

We scored predictions at 360 positions in 30 separate greedy self-play games. A lower Brier score means the predicted probabilities were closer to the observed card locations.

| Inference method | Binary Brier score | Mean time per position |
|---|---:|---:|
| Uniform baseline | 0.1600 | <0.01 ms |
| Dynamic programming | 0.1519 | 49.09 ms |
| **Constraint-based sampling** | **0.1477** | **3.19 ms** |
| Sampling with opponent modeling | 0.1636 | 4.68 ms |

Constraint-based sampling was about 15 times faster than dynamic programming in this run. Weighting sampled hands by players’ asking behavior increased prediction error overall.

![Predicted versus observed card ownership and prediction error by game stage](results/summary/beliefs.png)

[Calibration data](results/summary/calibration.csv) · [Comparison figure (PDF)](results/summary/comparison.pdf) · [Calibration figure (PDF)](results/summary/beliefs.pdf)

## Setup

Use Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Tests

```bash
pytest
```

Tests cover game rules, hidden-card inference, agent decisions, replay, and paired tournament statistics.

## Agents

| Name | Behaviour |
| --- | --- |
| `random` | Choose a random legal ask and occasionally guess a claim |
| `greedy` | Ask for the card with highest `P(target has it)` |
| `pimc` | Perfect Information Monte Carlo (PIMC) votes across sampled deals |
| `ismcts` | Information Set Monte Carlo Tree Search (ISMCTS) with claims in the tree |
| `ismcts-guided` | Filter unlikely asks, widen the search gradually, and evaluate sequences until the turn ends |
| `ismcts-guided-value` | Guided ISMCTS with a self-play `LinearValue` leaf evaluator at turn cutoffs |
| `ismcts-om` / `greedy-om` / `pimc-om` / `ismcts-guided-om` | Same, with asking-behaviour likelihood weights |

```bash
# Toy-deck duplicate: greedy vs random
python scripts/run_tournament.py --quick --games 8

# Mixed team: one ISMCTS + two greedy teammates vs three greedy
python scripts/run_tournament.py --mixed --games 8 --quick

# Belief calibration (constraint vs opponent model)
python scripts/calibrate_belief.py --toy --games 4

# Stretch-goal value fit
python scripts/train_value.py --toy --games 8
```

Full-deck ISMCTS is aimed at a **one second per move** budget (`time_budget=1.0`).

## Human evaluation

```bash
python web/app.py
```

Open [LitBot locally](http://127.0.0.1:5000). Choose **Free play** for a demo.
**Participant study** provides practice and two games with the teammate names
hidden, followed by ratings and a preference question. Use one browser at a time.
See the [facilitator guide](web/README.md) before enrolling participants.

Run `python scripts/summarize_study.py` to export coded responses and paired
summaries. Keep `web/data/` private and out of submission archives.

Terminal play:

```bash
python -m litbot.play --teammate greedy --opponent random
```

## Layout

```
litbot/          engine, belief, agents, eval, rl
tests/           unit + checkpoint tests
web/             Flask table
scripts/         tournaments, calibration, profiling
experiments/     study designs and configurations
results/summary/ findings, tables, and figures
RULES.md         edge-case rules spec
```

## Reproduce the experiments

Start with a short pilot from the repository root. Choose a fresh output directory for a new run. Repeating the same command resumes saved checkpoints.

```bash
python scripts/experiment.py experiments/pilot.json --out results/runs/pilot-example
```

1. [Original evaluation](experiments/README.md) covers inference accuracy, agent tournaments, and computational budgets.
2. [Guided ISMCTS](experiments/guided.md) compares the revised agent with the original on fresh deals.
3. [Ablation and equal-time study](experiments/ablation.md) tests individual changes and compares Guided ISMCTS with PIMC.
4. [Opponent-model diagnosis](experiments/opponent.md) sweeps likelihood exponents and measures effective sample size collapse.
5. [Mixed teams and iteration scaling](experiments/mixed-budget.md) tests Guided ISMCTS with Greedy teammates and across iteration/1 s budgets.
6. [Self-play value function](experiments/value.md) trains a symmetric `LinearValue` model and evaluates `ismcts-guided-value`.

The [summary](results/summary/README.md) contains the saved figures and aggregate data. Raw checkpoints and private replay logs stay local.
