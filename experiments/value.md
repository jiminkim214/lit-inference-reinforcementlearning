# Self-play linear value function in Guided ISMCTS (stretch goal)

This study completes the proposal's self-play value-estimation stretch goal:
training a lightweight position evaluator from self-play game outcomes and
using it during tree search.

## Model and training (`litbot/rl/value.py`, `scripts/train_value.py`)

`features(obs)` extracts 24 team- and suit-symmetric features from a single
player's observation:

- Relative team scores (`my_score`, `opp_score`, `score_diff`)
- Turn ownership and active-player hand size (`my_turn`, `my_team_turn`,
  active teammate/opponent card counts)
- Seat-rotated hand sizes, team card share, card difference, and active-player
  counts per team
- Suit-invariant aggregates over unclaimed half-suits (touched sets, majorities,
  near-complete and complete sets, Herfindahl concentration, and maximum stack)

We collected 100 completed 48-card Greedy self-play games (`seeds 8000–8099`,
recording observations from all 6 seats at every ply so both in-turn and
out-of-turn positions are represented) and split strictly by whole game:

- **Train (`80` games, `51,636` observations):** RMSE `2.072`, $R^2 = 0.157$, $r = 0.396$
- **Held-out validation (`20` games, `12,486` observations):** RMSE `2.377`, $R^2 = 0.197$, $r = 0.461$

Learned weights match game intuition: positive weight on score differential
(`+2.28`), team turn retention (`+0.38`), active teammates (`+0.93`), and
half-suit concentration (`+1.30`) / completion (`+1.58`); negative weight on
being spread thin across touched half-suits (`-0.49`) and active opponents
(`-0.34`). Weights are saved to `results/summary/value_model.npz` and training
metrics to `results/summary/value_training.json`.

## Integration into search (`litbot/agents/value_guided.py`)

`ValueGuidedISMCTSAgent` (`ismcts-guided-value`) extends `GuidedISMCTSAgent`.
When a simulated turn ends (either by missing an ask, exhausting candidates,
or reaching the 12-ply cutoff), it adds a discounted potential-based value
delta `0.4 * (0.6 ** steps) * clip(V(leaf) - V(root), -2, 2)` to the immediate
turn reward. Subtracting `V(root)` keeps leaf returns centered on the same
scale as the UCB exploration constant regardless of the current scoreline.

## Reproduction

```bash
python scripts/train_value.py --games 100 --seed 8000 --samples 24 --l2 1.0
python scripts/experiment.py experiments/value.json --out results/runs/value
python scripts/analyze_value.py results/runs/value
```

## Evaluation on unseen deals (`seeds 9000–9029`)

All 180 games (30 paired deals per matchup, swapped seats, 32 sampled worlds,
60 iterations) finished within the 1,000-move cap. Deal seeds `9000–9029` are
strictly disjoint from training (`8000–8079`) and validation (`8080–8099`).

| Matchup | W | D | L | Points (95% CI) | Mean set margin (95% CI) | Ask success | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Guided vs. Greedy | 19 | 16 | 25 | 0.450 (0.367–0.533) | −0.23 (−0.68 to +0.23) | 65.4% | 12.0 |
| **Value-Guided vs. Greedy** | **24** | **13** | **23** | **0.508 (0.408–0.608)** | **+0.08 (−0.53 to +0.70)** | **66.6%** | **13.8** |
| **Value-Guided vs. Guided** | **31** | **14** | **15** | **0.633 (0.542–0.725)** | **+0.90 (+0.32 to +1.48)** | **67.4%** | **13.1** |

- **Head-to-head:** `ismcts-guided-value` beat `ismcts-guided` **31W–14D–15L**,
  with a paired 95% bootstrap interval strictly above zero for both points
  (`0.542–0.725`) and set margin (`+0.32` to `+1.48` sets per game), adding
  about `1.1–1.8 ms` per decision.
- **Against Greedy:** `ismcts-guided-value` gained `+5` wins and `+0.32` sets
  per game over `ismcts-guided` on the same 30 deals, though that indirect
  paired contrast still spans zero (`−0.48` to `+1.12`).
