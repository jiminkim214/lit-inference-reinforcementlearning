# Mixed-team coordination and iteration scaling for Guided ISMCTS

In `experiments/report.json`, mixed-team coordination (`mixed-one`, `mixed-two`),
iteration sweeps (`budget-10/25/100`), and the one-second latency check
(`experiments/latency.json`) were evaluated using the original `ismcts` agent.
Because original `ismcts` struggled against Greedy, those runs could not measure
how a working search agent cooperates with Greedy teammates or scales with
additional search iterations.

## Configurations

- `experiments/mixed-guided.json`: 30 full-deck deals (`seeds 6000–6029`,
  60 games per matchup with swapped seats, 32 sampled worlds, 60 ISMCTS
  iterations, 1-ply PIMC) comparing:
  - `mixed-one-guided`: 1 Guided ISMCTS + 2 Greedy vs. 3 Greedy
  - `mixed-two-guided`: 2 Guided ISMCTS + 1 Greedy vs. 3 Greedy
  - `full-guided`: 3 Guided ISMCTS vs. 3 Greedy
  - `mixed-one-pimc`: 1 PIMC + 2 Greedy vs. 3 Greedy
- `experiments/guided-budget.json`: 30 full-deck deals (`seeds 7000–7029`,
  60 games per condition) sweeping Guided ISMCTS iterations across
  `10`, `25`, `60`, and `150` against 3 Greedy opponents.
- `experiments/guided-latency.json`: 1 duplicate deal (`seed 90`, 2 games)
  checking the proposal's one-second per-move target for Guided ISMCTS.

## Reproduction

```bash
python scripts/experiment.py experiments/mixed-guided.json --out results/runs/mixed-guided
python scripts/experiment.py experiments/guided-budget.json --out results/runs/guided-budget
python scripts/experiment.py experiments/guided-latency.json --out results/runs/guided-latency
python scripts/analyze_mixed_budget.py \
  --mixed-dir results/runs/mixed-guided \
  --budget-dir results/runs/guided-budget \
  --latency-dir results/runs/guided-latency
```

## Findings

All 482 games across the three runs finished within the 1,000-move cap.

### Mixed teams vs. 3x Greedy (`seeds 6000–6029`)

| Lineup | W | D | L | Points (draw=0.5) | Mean set margin (95% CI) | Ask success |
|---|---:|---:|---:|---:|---:|---:|
| 1 Guided + 2 Greedy | 25 | 19 | 16 | 0.575 | +0.45 (−0.23 to +1.10) | 66.3% |
| 2 Guided + 1 Greedy | 21 | 11 | 28 | 0.442 | −0.22 (−0.82 to +0.38) | 66.2% |
| 3 Guided (full) | 18 | 23 | 19 | 0.492 | −0.05 (−0.68 to +0.55) | 66.4% |
| 1 PIMC + 2 Greedy | 17 | 15 | 28 | 0.408 | −0.58 (−1.27 to +0.10) | 61.8% |

Guided ISMCTS integrates smoothly with Greedy teammates: unlike original
`ismcts` (which went 8W–12D–40L, −1.92 margin in `mixed-one`), one Guided
ISMCTS seat paired with two Greedy teammates achieved 25W–19D–16L (+0.45
sets). Because the 95% paired bootstrap intervals overlap zero on 30 deals,
differences among the three Guided lineups are within sampling noise.

### Guided ISMCTS iteration budget and latency (`seeds 7000–7029` + `seed 90`)

| Condition | W | D | L | Mean set margin (95% CI) | Mean ms | p95 ms | Max ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10 iterations | 19 | 15 | 26 | −0.42 (−1.03 to +0.25) | 4.1 | 8.9 | 46.7 |
| 25 iterations | 26 | 16 | 18 | +0.30 (−0.35 to +0.93) | 5.4 | 16.2 | 54.1 |
| 60 iterations | 21 | 19 | 20 | +0.03 (−0.50 to +0.60) | 7.6 | 24.5 | 82.3 |
| 150 iterations | 26 | 13 | 21 | +0.42 (−0.23 to +1.08) | 12.7 | 49.6 | 361.8 |
| 1.0 s budget (1 deal, 2 games) | 2 | 0 | 0 | +2.00 | 904.4 | 997.1 | 997.9 |

Increasing iterations from 10 to 150 shifted mean margin from −0.42 to +0.42
while keeping p95 decision latency under 50 ms. Under the 1.0 s/move budget
check, Guided ISMCTS completed both full-deck games with zero deadline
overruns (`max = 997.9 ms`).
