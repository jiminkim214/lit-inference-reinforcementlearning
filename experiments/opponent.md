# Opponent-model calibration diagnosis

In the main belief evaluation (`results/summary/calibration.csv`), adding the
original opponent model (`alpha = 1.5`) increased binary Brier error from
`0.1477` (constraint-based sampling) to `0.1636` (worse than the `0.1600`
uniform baseline).

## Hypothesis and setup

`litbot/belief/opponent.py` reweights each sampled world by multiplying
`(cards of asked half-suit)^alpha` across every ask in the public history.
Two mechanisms can degrade accuracy:

1. **Importance-weight collapse:** multiplying likelihoods across dozens of
   asks concentrates weight on a handful of sampled deals, slashing Kish's
   effective sample size (ESS).
2. **Choice-model mismatch:** unnormalized `n^alpha` does not divide by the
   asker's other eligible half-suits, whereas a normalized half-suit choice
   model `n^alpha / sum_{h in eligible} n_h^alpha` assumes asks are drawn
   across eligible sets rather than by a greedy policy.

To diagnose both effects without changing the underlying game trajectories or
Monte Carlo draws, `scripts/diagnose_opponent_model.py` replays the same
30 greedy self-play deals (`seeds 1000–1029`, 12 snapshots per game, 360
positions, 47,685 binary card-owner predictions, 32 sampled worlds) and
evaluates unnormalized and normalized weighting across `alpha` in
`{0.00, 0.25, 0.50, 1.00, 1.50}`.

## Reproduction

```bash
python scripts/diagnose_opponent_model.py
```

Outputs are written to `results/summary/opponent_diagnosis.csv` and
`results/summary/opponent_diagnosis.png`.

## Findings

| Variant | Overall Brier ↓ | Early | Middle | Late | Mean ESS (of 31.75) | ESS % |
|---|---:|---:|---:|---:|---:|---:|
| Constraint sampler (`sample`) | 0.1477 | 0.1609 | 0.1423 | 0.1146 | 31.75 | 100.0% |
| Unnormalized `alpha = 0.25` | **0.1470** | **0.1608** | **0.1417** | 0.1117 | 29.04 | 91.5% |
| Unnormalized `alpha = 0.50` | 0.1476 | 0.1617 | 0.1428 | **0.1105** | 23.30 | 73.4% |
| Unnormalized `alpha = 1.00` | 0.1537 | 0.1673 | 0.1511 | 0.1136 | 14.42 | 45.4% |
| Unnormalized `alpha = 1.50` (orig.) | 0.1636 | 0.1764 | 0.1638 | 0.1203 | 10.16 | 32.0% |
| Normalized `alpha = 0.00` | 0.1672 | 0.1705 | 0.1767 | 0.1368 | 9.52 | 30.0% |
| Normalized `alpha = 0.50` | 0.1577 | 0.1667 | 0.1593 | 0.1240 | 12.02 | 37.9% |
| Normalized `alpha = 1.00` | 0.1551 | 0.1677 | 0.1543 | 0.1147 | 14.15 | 44.6% |
| Normalized `alpha = 1.50` | 0.1603 | 0.1720 | 0.1611 | 0.1194 | 12.33 | 38.8% |

1. **Weight collapse explains the original regression.** At `alpha = 1.50`,
   mean ESS dropped to `10.16 / 31.75` overall and `6.79 / 32` (`21.2%`) in
   the middle game, inflating variance across all stages.
2. **Tempering `alpha` recovers and slightly improves calibration.** At
   `alpha = 0.25`, ESS stayed at `91.5%` and overall Brier improved slightly
   from `0.1477` to `0.1470` (late-game Brier dropped from `0.1146` to
   `0.1117`, and `0.1105` at `alpha = 0.50`).
3. **Normalizing by eligible half-suits also suffered ESS collapse.** Dividing
   by the count of eligible half-suits on every ask penalized hands spread
   across more sets, even though Greedy chooses asks by hit probability rather
   than sampling half-suits proportionally.
