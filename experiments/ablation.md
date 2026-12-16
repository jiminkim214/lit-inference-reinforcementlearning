# ISMCTS component study and equal-time comparison

## Protocol

The original paper runs and guided pilot remain separate. Every new condition uses
the same 30 full-deck deals (seeds 5000–5029), six players, two seat orders and a
1,000-move cap. The random streams are seeded by deal and seat. A matchup thus
has 60 games, with 30 independent deal units. The fixed-work comparisons use
32 requested samples, 60 ISMCTS iterations, a 12-step cutoff, and one-ply PIMC.
The time comparison gives both agents a 100 ms target for the entire selection.
It ran separately before the fixed-work jobs. Wall-clock outcomes can vary.

## Policies against greedy

This is a single-addition study. Each intermediate policy starts from the
original agent. The findings measure performance in that setting. They cannot
identify every interaction or say what removing a component from the complete
guided agent would do.

- Original uses the existing full-game tree and perfect-information rollouts.
- Guidance only filters root asks to positive-probability candidates within
  0.12 of the best estimated probability, or only maximum-probability
  asks when one appears certain. Search retains its original expansion and
  claim policy. Root estimates are not reused at opponents' nodes.
- Widening only limits expansion based on 1 + floor(sqrt(node visits)),
  retaining random expansion order. Children unavailable in a sampled deal
  do not count toward its expansion limit.
- Claims only uses the guided 90% vote on the entire proposed assignment
  before search. Forced claims can have lower support. Voluntary root
  claims no longer compete with asks in the tree.
- Horizon only uses the revised turn-limited search and discounted hit reward,
  including the half-suit completion bonus. It retains the original legal
  action sets. A correct simulated claim earns one discounted point because
  this variant still includes claims in the tree. Simulation stops when
  the turn passes, at terminal states, or at depth 12.
- Full guided uses the previously evaluated guided policy. It also conditions
  probabilities on simulated hits, samples worlds with replacement, prioritizes
  candidates by probability, and breaks visit ties using estimated value and
  probability. The four single changes do not sum to the full algorithm.

## Guided vs PIMC

Compare fixed work to the same matchup under a shared 100 ms target. Timing
includes belief inference, immediate claims, transfers and other early returns.
Report means, 95th percentiles, maxima and overrun counts. Both agents reserve
a small finish margin but elapsed time is not hard-bounded.

## Analysis

The main outcome estimates include a deal only if both games finish. Contrasts
require both games for each compared policy on the same deal. Decisions.csv
includes attempted games, including any censored games. Win fraction counts
draws as zero. Points give one for a win and half for a draw. Set margin is
sets won minus sets conceded. The contrasts file shows changes in each metric,
except its final row which shows the timed policy's absolute outcome.
The intervals in contrasts.csv are pointwise percentile bootstrap intervals
(20,000 resamples of whole paired deals, seed 42). Interpret them as exploratory.
No multiple-testing adjustment is applied. Constant observed differences can
give zero-width bootstrap intervals. The separate matches.csv files use
conservative Hoeffding bounds for individual win fractions.

## Reproduce in fresh directories

Run from the repository root with requirements installed. Do not overlap timed
and fixed workloads. Choose a new output root to avoid changing existing files.

```bash
python -m pytest -o addopts='' -q
python scripts/experiment.py experiments/guided-time.json --out results/runs/replication/timed
python scripts/experiment.py experiments/ablation.json --out results/runs/replication/fixed
python scripts/analyze_ablation.py results/runs/replication
```

The study archive contains the exact pre-ablation timed source in timed/source.
For the archived timing code, substitute timed/source/scripts/experiment.py in
the first experiment command. The later integration adds hooks to the original
search agent. Neither timed contestant's decision code was changed.

## Findings on seeds 5000–5029

All 480 games finished and all 44,049 decisions were logged. There were no
empty samples recorded. The original agent was also checked against an
archived source replay of the first five deals in both orientations, matching
scores, lengths, seats, ask and claim outcomes and sample counts.

| Against greedy | Wins | Draws | Losses | Mean set margin | Ask success |
|---|---:|---:|---:|---:|---:|
| Original | 0 | 2 | 58 | −4.60 | 39.0% |
| Guidance only | 16 | 18 | 26 | −0.75 | 65.7% |
| Widening only | 0 | 0 | 60 | −4.85 | 25.7% |
| Claims only | 1 | 2 | 57 | −4.30 | 38.0% |
| Horizon and reward only | 11 | 17 | 32 | −1.35 | 58.4% |
| Full guided | 17 | 18 | 25 | −0.57 | 66.3% |

Guidance produced the largest observed gain from a single addition, improving
the mean margin by 3.85 sets (paired 95% bootstrap interval +3.05 to +4.62).
Changing the horizon and reward improved it by 3.25 (+2.55 to +3.95).
Widening without guidance gave no observed wins. This does not rule out an
interaction with guidance. In an exploratory direct contrast, full guided
beat guidance alone by 0.18 sets on average (−0.78 to +1.15), with one
additional win. The full agent used 7.31 ms per decision on average versus
15.42 ms for guidance alone. Their 95th percentiles were 23.22 and 20.99 ms.
The full policy's 17 wins here versus 26 on the earlier 30 deals illustrate
sensitivity to the sample of deals. Both evaluations should be retained.

| Guided against PIMC | Wins | Draws | Losses | Mean set margin |
|---|---:|---:|---:|---:|
| Fixed work | 24 | 11 | 25 | −0.35 |
| 100 ms target | 18 | 24 | 18 | +0.02 |

At 100 ms the guided agent scored 0.50 points per game with draws worth half
(95% interval 0.408 to 0.592). Its set margin interval was −0.57 to +0.60.
The matched change in points from fixed work was +0.008 (−0.133 to +0.150).
Neither the observed tie nor the interval proves the policies equivalent.

| Timed agent | Mean ms | p95 ms | Max ms | Decisions over 100 ms |
|---|---:|---:|---:|---:|
| Guided | 88.56 | 97.20 | 230.55 | 21/2,771 |
| PIMC | 91.66 | 97.31 | 134.42 | 12/2,847 |

The timed comparison used equal targets, with 33 overruns across 5,618
decisions. The logs do not identify the cause of individual timing spikes.
