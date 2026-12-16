# Results

[Browse the experimental findings, tables, and figures](summary/README.md) from all three tournament rounds. The [study protocols](../README.md#reproduce-the-experiments) explain how to reproduce them.

## Local tournament logs

Tournament JSONL logs, calibration dumps, and trained value weights are written here.

Use a fresh --out path per experiment. JSONL records append, while the summary
covers the latest invocation. Each deal is played twice with sides reversed,
including --mixed. Win rate and mean sets use finished games only, from the
first team's perspective. Runtime and move counts include unfinished games.

Each decision records the seat and elapsed select() time in seconds.
Add --replay to store moves and available card-by-player belief marginals.
These logs contain private information and can be large. For replay, create
new_game(spec, seed) with the logged deck size and seed, then apply_move
for each decision's move in order. ISMCTS checks its budget during inference
and between iterations. Individual operations can run past the deadline.
