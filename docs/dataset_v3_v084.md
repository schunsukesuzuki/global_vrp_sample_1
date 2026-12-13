# v0.8.4 — Dataset expansion and matched retraining

## Stage A: candidate audit and proposal

Use the existing licensed noncommercial Routific source inventory (264 cases), not synthetic duplicates. v2's 122 cases and original roles/folds are immutable. The 142 contract-extension cases are the candidate pool, not an eligibility count. Re-audit source hashes and normalized roundtrip. Accept supported CVRP/CVRPTW/VRP/VRPTW/TSP including single-vehicle and entirely uncapped fleets without inventing capacity. Reject invalid/mixed capacity via adapter, unknown fields, precedence, missing objective flag, unmodeled proof semantics; defer multiple windows until frozen ranker qualification. No source constraint relaxation. Exact and coarse links plus index-aligned structural hashes excluding travel matrix and source IDs screen related cases. Block any new link merging existing v2 groups/roles; exclude additions linked to v2 development/EU. Retain all admissible candidates regardless of route score; any failed case blocks entire proposal. No claim of exhaustive deduplication.

Reserve approximately 20% of independent new groups by deterministic SHA ranking (seed 42) as new-cohort evaluation, never fit. Remaining groups are additions to old fit subsets, excluding all links to old test/calibration groups. Preserve the old five folds. Within each fold, nested sizes: original fit IDs, plus linked-fit additions and half of new independent training groups, plus all eligible new training groups. Record exact group counts. The original held-out test groups are common across sizes; new evaluation groups separately assess regime transfer. New cases are previously exposed source inventory, not blind external data. Size and regime diversity are confounded; compare within regime where possible. Do not choose sizes after seeing outcome.

Check scalar and graph input transforms and 5-second independent OR feasibility/score for all eligible new cases. This does not certify the native ranker or the full sweep. Record failures, do not drop inconvenient cases. Explicit human review of plan, pairs and proposal hash required before freezing v3. Freeze re-audits source and replays saved routes; new file only.

## Stage B (after reviewed freeze)
Native frozen-ranker preflight and four-arm/four-budget sweep on all newly admitted train/evaluation cases. Reuse v2 1,184 observations. No source or backend drift. Same 1M cap, seed 42, top-k 4, independent solution verification. Actual candidate count determines work. Do not run sweeps before review.

## Stage C (after verified sweeps)
Retrain fixed v083 K/L/M/N at each nested size. Same 400 steps, prior, normalization rules, seeds, allocation thresholds, full/held-budget protocols. Evaluate common v2 test groups and separate new evaluation groups, without selecting hyperparameters on either. Compare group-balanced MAE, calibration diagnostics, fixed NN-only, aggregate and per-case decision utility; record four-metric and unserved-only target spectra, regime coverage and actual fit-group counts. Do not equate repeated observations with independent groups. Stage B/C implementation follows the reviewed Stage A inventory; no results or v3 freeze claimed yet.

## Run Stage A

~~~bash
git switch main
git pull --ff-only origin main
docker compose build api
docker compose run --rm api python -m pytest -q tests/test_dataset_v084.py tests/test_operator_v083.py tests/test_graph_v082.py tests/test_graph_v081.py tests/test_graph_v080.py tests/test_selector_v076.py tests/test_dataset_v0791.py

docker compose run --rm api python -m app.dataset_v3 prepare \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --v1 artifacts/fleet_selections/frozen_dataset.json \
  --v2 artifacts/fleet_selections/frozen_dataset_v2.json \
  --evidence-dir artifacts/dataset_v3_v084/run01
~~~

Inspect plan.json, pair_review.json and proposal.json before freeze. The prepare command never freezes automatically. Use a fresh output directory for retries. No source data is pushed.


## Linkage review gate

Local Stage A run stopped at the new structural-linkage gate on 2026-12-13; 47 selected tests passed in 2.88 s. The affected IDs and matrix differences were not present in the exception. Run the read-only diagnostic before any new solver run:

~~~bash
docker compose run --rm api python -m app.dataset_v3 review-links \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --v1 artifacts/fleet_selections/frozen_dataset.json \
  --v2 artifacts/fleet_selections/frozen_dataset_v2.json \
  --evidence-dir artifacts/dataset_v3_v084/linkage_review01
~~~

The output linkage_review.json records all conflicting connected components, typed edges (including transitive links through unused cases), v2 roles/groups, affected original fold partitions and index-aligned pair matrix diagnostics. A fresh output directory is required. The original prepare/freeze gates remain strict. Do not bypass a conflict by discarding an edge or silently altering v2. A reviewed v3-only grouping/fold policy is required if the evidence warrants it. The diagnostic does not solve routes or freeze a dataset.
