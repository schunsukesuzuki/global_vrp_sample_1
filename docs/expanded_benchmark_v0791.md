# v0.7.9.1 — Expanded benchmark and group-aware split planning

## Protocol
Reaudit the pinned source and require exact agreement with the v0.7.9 report. Preserve Dataset v1. Use all 38 region-only candidates, without selection by solver outcome. Compare the flagged pairs locally, including full index-aligned travel matrices and constraints with and without source IDs. Retain all coarse/exact links conservatively, including transitive links through excluded cases; this is not an exhaustive near-duplicate detector or proof of independent customers.

Assign groups before any solve. Keep old split roles, reject groups crossing old partitions, and reject new members linked to EU. Choose a deterministic whole-group subset nearest ten new development cases by hash order and subset-sum. No stratification beyond group membership; inspect the proposed distributions before approval. Create five outer folds by greedy size balancing, with a group-disjoint inner calibration/dependence subset near 25% of the outer training pool. Produce plans for both v1 and v2 training cases. These are split plans, not executed model cross-validation; existing selector and training consumers are not switched to v2.

## Route gate
Run the unchanged constructive OR baseline for each new case, nominal 5 seconds, seed 42. Independently replay each solution and score Objective B. The solver itself optimizes coverage then travel, not necessarily the fleet-count objective. Verified empty solutions are retained; soft time overruns are recorded. Any error or proof contradiction blocks the entire freeze. No new model training.

## Execution

~~~bash
git switch main
git pull --ff-only origin main
docker compose build api
docker compose run --rm api python -m pytest -q tests/test_dataset_v079.py tests/test_dataset_v0791.py
docker compose run --rm api python -m app.expanded_benchmark prepare \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --frozen artifacts/fleet_selections/frozen_dataset.json \
  --audit artifacts/dataset_expansion_v079/d3d77eef5831.json \
  --evidence-dir artifacts/expanded_benchmark_v0791/run01
~~~

Output directory must be new. CPU only. Review plan.json, pair_review.json, proposal.json and per-case records before approval. Do not freeze if gate_pass is false. Freeze is a separate explicit human action:

~~~bash
docker compose run --rm api python -m app.expanded_benchmark freeze \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --frozen artifacts/fleet_selections/frozen_dataset.json \
  --audit artifacts/dataset_expansion_v079/d3d77eef5831.json \
  --evidence-dir artifacts/expanded_benchmark_v0791/run01 \
  --expected-sha <reviewed-proposal-sha256> \
  --reviewer "<reviewer>" --rationale "<review rationale>"
~~~

Freeze reaudits sources, reconstructs the plan and pair comparisons, checks hashes and independently replays all 38 saved solutions. Writes only a new frozen_dataset_v2.json beside v1; refuses overwrite. No automatic use of v2 by existing runtime. Raw matrices, routes and licensed inputs stay local. Mac Studio completed 14 regression tests in 0.06 s, verified all 38 candidates, and froze Dataset v2 following human review. See [final evidence](../logs/v0.7.9.1.md). The frozen manifest was independently checked against the reviewed proposal; 74/21/27 cases and 71/21/26 groups, no group separation within either nested CV plan. Development has no fleet-minimization flag cases; acknowledged during review. Model CV, neural compatibility and expanded training sweeps remain pending.
