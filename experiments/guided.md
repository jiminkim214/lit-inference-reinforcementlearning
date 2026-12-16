# Guided ISMCTS comparison

The original agent remains available as `ismcts`. Use `ismcts-guided` for the
turn-limited variant. The original report run (seeds 1000–1029) stays separate.
Development games used seeds 4000–4002. The comparison uses 3000–3029.

## Reproduction

From the repository root with the dependencies installed, run

```bash
python -m pytest -q
python scripts/experiment.py experiments/guided.json --out results/runs/guided
python scripts/compare_guided.py results/runs/guided
```

Checkpoints, raw decisions, tables, and plots are local to the output directory.
Choose a new directory to repeat a run from scratch. Use the original source
revision (284f760) to resume the older report configuration, since the
experiment runner guards against changes in the source hash.

## What changed

In the original tree, many root moves can tie with a single visit. The
guided variant ranks legal requests by estimated hit probability. It considers
asks within 0.12 of the highest probability, keeping only the most likely
when that probability is one. It starts with one action and widens to
1 + floor(sqrt(visits)). UCB allocates additional visits. Ties at decision
time use mean return, then probability. Shuffling breaks remaining ties.

Each simulation draws a weighted hidden deal. A hit keeps the turn and updates
the next node's distribution using the subset of sampled deals consistent
with all hits so far. A miss ends the simulation. A hit earns 1, plus 0.5
if the team now owns the whole half-suit, discounted by 0.6 per step. The
maximum length is 12 asks. This estimates near-term progress rather than a
full-game win probability. The policy does not reason about an opponent's
response after a miss.

Claims are handled before tree search. Vote on the complete six-card ownership
assignment in each sampled world and claim at 90% support, or take the most
supported assignment if forced. This threshold applies to the whole sample
pool, including worlds in which the team lacks cards. A player holding a
complete half-suit can claim immediately. If no sampled claim exists and no
ask is legal, use the existing forced-claim fallback.

## Interpretation

Each comparison uses 30 deals in both orientations with 32 requested worlds,
60 search iterations and the same game rules. Fixed iterations do not imply
equal elapsed time. See decisions.csv for measured timing. The PIMC comparison
uses one-ply continuation with 32 samples. The paired plot uses only the
original and guided matchups against greedy, requiring all four games on a
deal to finish. The paired 95% percentile bootstrap resamples complete deals
10,000 times with seed 42. A win counts as one and a draw as zero wins.
Set margin is our sets minus the opponent's. Results describe changes to the
whole policy. Separate ablations would be needed to attribute effects to a
specific change.

## Observed outcomes

All 240 games finished. Records are wins, draws, losses for the first policy.

| First policy | Opponent | W | D | L | Mean set margin |
|---|---|---:|---:|---:|---:|
| Original | Greedy | 0 | 0 | 60 | −4.82 |
| Guided | Greedy | 26 | 18 | 16 | +0.72 |
| Guided | Original | 60 | 0 | 0 | +4.77 |
| Guided | PIMC | 17 | 25 | 18 | −0.20 |

The paired change against greedy was +43.3 percentage points in win rate
(95% bootstrap interval +30.0 to +56.7) and +5.53 sets of margin
(+4.83 to +6.23). Against greedy, successful asks rose from 36.6% to
67.3% and total claims from 8 to 233. Average decision time fell from
15.65 ms to 7.85 ms, although the 95th percentile rose from 19.88 to
28.04 ms. The PIMC comparison gives no clear winner.

A separate replay of the first five deals in both orientations against
greedy reproduced the scores and game lengths. Of searches using all 60
iterations, 234/303 original and 43/477 guided decisions tied for highest
root visits. The decisions occur in different game histories. Ties are a
diagnostic, not proof of why the overall policy improved.
