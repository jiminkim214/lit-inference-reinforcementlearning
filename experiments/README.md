# LitBot evaluation protocol

Run from the repository root using Python 3.10+ with requirements.txt installed.
On the team's Mac the tested interpreter is /Applications/anaconda3/bin/python.
All paths below are relative to the repository.

## Reproduce or resume

```bash
python -m pytest -o addopts='' -q
python scripts/experiment.py experiments/pilot.json --out results/runs/verified
python scripts/experiment.py experiments/toy.json --out results/runs/toy
python scripts/experiment.py experiments/report.json --out results/runs/report --only baseline calibration
python scripts/experiment.py experiments/report.json --out results/runs/report --only pimc search head-to-head behavior greedy-behavior
python scripts/experiment.py experiments/report.json --out results/runs/report --only mixed-one mixed-two budget-10 budget-25 budget-100
python scripts/experiment.py experiments/report.json --out results/runs/report --only timed
python scripts/experiment.py experiments/latency.json --out results/runs/latency
```

To run every remaining report condition in one command, omit --only.

```bash
python scripts/experiment.py experiments/report.json --out results/runs/report
```

Use --report-only to redraw from completed checkpoints. Run one writer per
directory. Stop with Ctrl-C and repeat the command. At most the in-progress
pair or calibration game needs recomputing. Each manifest records the config,
source hash, commit, Python and platform. Changed config or code requires a
fresh output directory. Timed runs vary with machine load. Run them separately
on the same machine with other intensive work paused. Keep the manifest,
raw checkpoints, CSVs and figures together. results/runs is ignored by Git.
Archive the report run separately before sharing or cleaning a checkout.

## Questions and planned comparisons

The pilot is for debugging only. The report uses the same 30 seeds (1000–1029)
in each of 12 conditions, for 720 games, plus 30 greedy self-play trajectories
for calibration using the same underlying deal seeds. Avoid treating reused
seeds as independent when comparing conditions. Record and justify any
changes to the plan before inspecting additional outcomes.

| Question | Conditions | Main measure |
|---|---|---|
| Does inference help against random play? | baseline | Greedy win rate and mean set margin |
| Does search outperform greedy? | pimc, search | Win rate and sets against the same baseline |
| Which search method performs better? | head-to-head, timed | ISMCTS vs PIMC with fixed work or a shared 100 ms cap |
| Does behavioral evidence help? | behavior, greedy-behavior | Each augmented policy vs its own original, plus calibration |
| Does search help mixed teams? | mixed-one, mixed-two, search | One, two or three ISMCTS players against greedy |
| Does more search pay off? | budget-10, budget-25, search, budget-100 | 10, 25, 60 and 100 iterations vs greedy, alongside runtime |
| Is the proposal's one-second limit feasible? | latency | One duplicate deal, observed p95, max and overrun count |

Mixed teams keep a fixed seat ordering within a team. Do not generalize to
all possible orders. Greedy vs random changes both ask and claim policy.
Use those results as a baseline rather than attributing the entire gap to
inference. Fixed work uses 32 sampled worlds when available, 60 ISMCTS
iterations unless varied, a 12-ply rollout cutoff and one-ply PIMC continuations.
PIMC can evaluate up to 12 candidate asks per world. Timed ISMCTS reuses its
sample pool. Timed PIMC draws fresh batches until the clock runs out. Both
reserve up to 3 ms to finish. A deadline is cooperative and may be exceeded.
The separate one-second run is a feasibility check, not a strength estimate.

## Reading the outputs

- matches.csv and win-rates.pdf show results for team A, the first team in
  the config. Each deal is played twice, swapping even and odd seats. Each
  complete deal contributes its mean of two win indicators. Draws count as
  zero wins and are also reported separately. The 95% Hoeffding bounds use
  independent deals as units, with radius sqrt(log(40)/(2n)), clipped to
  [0,1]. At 30 deals this is conservative (about ±25 percentage points).
  Avoid strong claims about small differences. Intervals are per matchup.
- A 1,000-move cutoff applies in report runs. If either game is unfinished,
  exclude both from outcome estimates. Report unfinished counts alongside
  the results and inspect games.csv for systematic exclusions. Score margins
  and averages in matches.csv are per completed game in complete pairs.
- decisions.csv includes all attempted games. Rates pool actions separately
  by team and agent. Ask success divides successful transfers by asks.
  Claim accuracy divides correct complete owner assignments by claims.
  A blank means no denominator. Inference times include sampling. Check
  empty_samples, measured p95 and max decision latency, and over_cap.
- budget.pdf plots the iteration sweep. For each important loss, use games.csv
  to identify the condition and seed. For a fixed-work replay copy the config,
  keep that condition, set seed to the observed seed, deals to 1,
  calibration_games to 0 and replay to true. Use a new output directory.
  The raw decisions include private beliefs. Timed games may differ on rerun.
- The summary and figure files reflect completed checkpoints only. Confirm
  deals equals target_deals for every planned condition before reporting.

## Inference study

Greedy self-play provides a common sequence of observations. Observer seat is
seed modulo six. Sample up to 12 evenly spaced positions, splitting the
recorded trajectory into thirds. trajectories.csv flags truncated trajectories
and counts snapshots with unknown cards. Empty positions contribute no points.

For each unknown live card, score five binary events, one for each possible
other player, using the simulator's true holder. Pool squared errors across
events. Lower Brier scores are better. A uniform 0.2 prediction scores 0.16.
These correlated events are not independent games. Compare methods on matched
positions only. calibration.csv includes failures, matched counts, mean
inference time per attempted position and stage scores. reliability.csv shows
counts, average forecast and observed frequency per probability bin. Check
small bins before interpreting beliefs.pdf.

DP enforces capacities and forbidden cards but omits historical must-hold
requirements. Sampling matches hidden cards to slots required by earlier asks,
then swaps cards while preserving constraints and checks the replay. It can
still mix poorly. The opponent model weights the same samples by observed
half-suit counts raised to 1.5. The toy run gives more tractable positions.
At eight or fewer unknowns exact enumeration supplies a reference for MAE.
At seven or fewer the sampler itself uses enumerated worlds, so separate
eight-card snapshots in raw data to assess the swap chain alone. Exact
Brier scores on that smaller subset cannot be compared to all-state scores.

## Supplementary human evaluation

Recruit volunteers outside the team. Explain the required course title-page
credit with name and NetID before participation. Keep identifying information
separate from game logs. Record prior experience, give a practice round, then
alternate which teammate condition is played first across participants.
Use greedy opponents for both games. Record game ID, teammate type, score,
the existing reasonableness rating and optional comments. Ask which teammate
the participant preferred and why. Summarize within-person differences and
report sample size and experience. Do not infer general playing strength from
a small convenience sample. The Flask form writes web/data/feedback.jsonl.
