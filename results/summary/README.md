# LitBot experimental results

**Which changes helped ISMCTS play Literature?** Using card-location estimates to filter unlikely asks produced the largest gain among the four changes we tested individually. With 100 ms per move, Guided ISMCTS and PIMC each won 18 games and drew 24.

[Match results](matches.csv) · [Decision metrics](decisions.csv) · [Belief accuracy](calibration.csv) · [Paired estimates](contrasts.csv)

## Which changes helped against greedy?

Each row uses the same 30 deals, played twice with teams swapping seats. Each intermediate policy adds one change to the original agent. Set margin is the average number of sets won minus sets conceded per game.

| Policy | Wins | Draws | Losses | Ask success | Set margin |
|---|---:|---:|---:|---:|---:|
| Original ISMCTS | 0 | 2 | 58 | 39.0% | −4.60 |
| Ask guidance only | 16 | 18 | 26 | 65.7% | −0.75 |
| Progressive widening only | 0 | 0 | 60 | 25.7% | −4.85 |
| Claim policy only | 1 | 2 | 57 | 38.0% | −4.30 |
| Turn reward and horizon only | 11 | 17 | 32 | 58.4% | −1.35 |
| **Full Guided ISMCTS** | **17** | **18** | **25** | **66.3%** | **−0.57** |

Ask guidance improved the original agent’s margin by **3.85 sets per game** (95% paired bootstrap interval +3.05 to +4.62). The full agent gained another 0.18 sets over guidance alone (−0.78 to +1.15). These deals leave that additional benefit uncertain.

![Outcomes against greedy and PIMC](comparison.png)

[Download the comparison figure](comparison.pdf)

## How did Guided ISMCTS compare with PIMC?

| Budget | Guided wins | Draws | PIMC wins | Guided set margin |
|---|---:|---:|---:|---:|
| Fixed work | 24 | 11 | 25 | −0.35 |
| 100 ms per move | 18 | 24 | 18 | +0.02 |

Counting draws as half a point, Guided averaged 0.50 points per timed game (95% interval 0.41–0.59). Neither agent had a clear advantage. Guided averaged 88.6 ms per move and PIMC averaged 91.7 ms. They exceeded the target on 21 of 2,771 and 12 of 2,847 decisions, respectively.

## How well did the agents locate hidden cards?

Across 360 positions from 30 greedy self-play games, the sampler had the lowest mean squared probability error. The behavioral model made predictions less accurate overall. Lower Brier scores are better.

| Method | Binary Brier score | Mean inference time |
|---|---:|---:|
| Uniform | 0.1600 | <0.01 ms |
| Dynamic programming | 0.1519 | 49.09 ms |
| **Constraint-based sampling** | **0.1477** | **3.19 ms** |
| Sampling with the opponent model | 0.1636 | 4.68 ms |

![Observed frequencies and Brier scores by game stage](beliefs.png)

[Download the calibration figure](beliefs.pdf)

## How to read the data

The three rounds cover 1,440 tournament games. Four games reached the move limit. Excluding both seat orders for those four deals leaves 1,432 games for outcome estimates. Decision metrics include every attempted game. Calibration games are separate.

| CSV run label | Deal seeds | Scope |
|---|---|---|
| report | 1000–1029 | Original tournament and [iteration sweep](budget.pdf) |
| guided | 3000–3029 | [First guided comparison](paired.pdf) |
| ablation-study/fixed | 5000–5029 | Single changes, full agent and fixed-work PIMC |
| ablation-study/timed | 5000–5029 | Shared 100 ms target |

Guided won 26 of 60 games against greedy in its first evaluation and 17 of 60 in the later study. The deals differed. Compare policies within a round to control for starting hands.

The [original study](../../experiments/README.md), [guided comparison](../../experiments/guided.md), and [ablation study](../../experiments/ablation.md) document the configurations and reproduction commands.

Fixed work uses 60 ISMCTS iterations unless varied, 32 requested worlds and one-ply PIMC continuations. The paired intervals in contrasts.csv resample whole deals 20,000 times and are exploratory. Individual win-rate bounds in matches.csv use Hoeffding’s inequality. In contrasts.csv, points give half credit for draws and wins give none. The final row reports absolute timed performance.

## Follow-up analyses

Three additional studies (on separate deal seeds, without altering the three main rounds above) examine remaining questions from the proposal:

- **[Opponent-model diagnosis](../../experiments/opponent.md)** ([CSV](opponent_diagnosis.csv) · [figure](opponent_diagnosis.png)): Replaying the 360 calibration positions (`seeds 1000–1029`), `alpha = 1.5` collapsed Kish's effective sample size to `10.16 / 31.75` (`6.79 / 32` in mid-game). Tempering to `alpha = 0.25` preserved `91.5%` ESS and slightly lowered Brier error from `0.1477` to `0.1470`.
- **[Mixed teams and iteration scaling](../../experiments/mixed-budget.md)** ([mixed CSV](mixed_guided.csv) · [mixed figure](mixed_guided.png) · [budget CSV](guided_budget.csv) · [budget figure](guided_budget.png)): On `seeds 6000–6029`, one Guided ISMCTS seat with two Greedy teammates scored `25W–19D–16L` (`+0.45` sets) against three Greedy opponents. Sweeping `10` to `150` iterations (`seeds 7000–7029`) shifted margin from `−0.42` to `+0.42` (`p95 = 49.6 ms`), and a 1.0 s/move feasibility check completed with zero overruns (`max = 997.9 ms`).
- **[Self-play value function](../../experiments/value.md)** ([training JSON](value_training.json) · [CSV](value_comparison.csv) · [figure](value_comparison.png)): A 24-feature team- and suit-symmetric `LinearValue` trained on 80 Greedy self-play games (`seeds 8000–8079`) achieved held-out validation $R^2 = 0.197$ ($r = 0.461$, `seeds 8080–8099`). Plugged into `ismcts-guided-value`, it beat `ismcts-guided` `31W–14D–15L` (`+0.90` sets, 95% CI `+0.32` to `+1.48`) on unseen deals (`seeds 9000–9029`).
