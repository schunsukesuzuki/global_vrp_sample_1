# v0.8.4 — Dataset expansion and matched retraining

## Stage A: candidate audit and proposal

Use the existing licensed noncommercial Routific source inventory (264 cases), not synthetic duplicates. v2's 122 cases and original roles/folds are immutable. The 142 contract-extension cases are the candidate pool, not an eligibility count. Re-audit source hashes and normalized roundtrip. Accept supported CVRP/CVRPTW/VRP/VRPTW/TSP including single-vehicle and entirely uncapped fleets without inventing capacity. Reject invalid/mixed capacity via adapter, unknown fields, precedence, missing objective flag, unmodeled proof semantics; defer multiple windows until frozen ranker qualification. No source constraint relaxation. Exact and coarse links plus index-aligned structural hashes excluding travel matrix and source IDs screen related cases. Block any new link merging existing v2 groups/roles; exclude additions linked to v2 development/EU. Retain all admissible candidates regardless of route score; any failed case blocks entire proposal. No claim of exhaustive deduplication.

Reserve approximately 20% of independent new groups by deterministic SHA ranking (seed 42) as new-cohort evaluation, never fit. Remaining groups are additions to old fit subsets, excluding all links to old test/calibration groups. Preserve the old five folds. Within each fold, nested sizes: original fit IDs, plus linked-fit additions and half of new independent training groups, plus all eligible new training groups. Record exact group counts. The original held-out test groups are common across sizes; new evaluation groups separately assess regime transfer. New cases are previously exposed source inventory, not blind external data. Size and regime diversity are confounded; compare within regime where possible. Do not choose sizes after seeing outcome.

Check scalar and graph input transforms and 5-second independent OR feasibility/score for all eligible new cases. This does not certify the native ranker or the full sweep. Record failures, do not drop inconvenient cases. Explicit human review of plan, pairs and proposal hash required before freezing v3. Freeze re-audits source and replays saved routes; new file only.

## Stage B (after reviewed freeze)
Native frozen-ranker preflight and four-arm/four-budget sweep on all newly admitted train/evaluation cases. Reuse v2 1,184 observations. No source or backend drift. Same 1M cap, seed 42, top-k 4, independent solution verification. Actual candidate count determines work. Do not run sweeps before review.

## Stage C (after verified sweeps)
Retrain fixed v083 K/L/M/N at each nested size. Same 400 steps, prior, normalization rules, seeds, allocation thresholds, full/held-budget protocols. Evaluate common v2 test groups and separate new evaluation groups, without selecting hyperparameters on either. Compare group-balanced MAE, calibration diagnostics, fixed NN-only, aggregate and per-case decision utility; record four-metric and unserved-only target spectra, regime coverage and actual fit-group counts. Do not equate repeated observations with independent groups. Stages A–D completed; see the final exploratory archive audit. See the completed [archive audit](../logs/v0.8.4.md).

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


## Reviewed v3-only correction — 2026-12-13

11 tests passed in 0.17 s. Uploaded linkage report SHA256 a94499851bbb339e23b6669b8aa44bbc6c6770146c308e9bc667f0e00259d653 independently matched. One component pb-0073/pb-0210, both v2 train, all nonmatrix fields exact. 958x958 matrix, 917,764 entries, exact fraction .9352426113902921, MAE 1.1398442301070864 seconds, normalized L1 .0006258948444871716, max difference 272 seconds. Merge conservatively for v3 only. No proof of common customer identity. Same outer test fold; zero-based folds 2,3,4 split the pair across fit and calibration, not outer test. Keep all original outer test IDs, move the fit-side member to calibration in those folds, preserve all cases and original v2 manifest. Other conflicts or source/matrix drift block. Original v2-only baseline must be retrained on adjusted partitions for matched size comparisons; historical v083 is descriptive only. Plan stores original fit/calibration IDs and moved IDs. Review policy pinned to exact audit digest, component, edges, fold conflicts and matrix metrics. New tests and prepare execution pending.

## Stage B — native sweep implementation

Stage A: 13 selected tests passed in 0.17 s. Reviewed proposal digest 6c42c5d6054d1b146815a8cb56fcddbfc3503b012bd343cd5ad5ec8b8c495f50. 136/142 candidates verified, 109 new train and 27 new evaluation, 258 total cases. Frozen v3 manifest subsequently received and matched to the reviewed proposal. Stage B checks the locally frozen self digest and exact reviewed canonical plan/evidence/source digests, so no assumed manifest SHA. All 136 added cases measured, separate roles preserved. Same frozen v074 rankers, backend, source hashes, cap and seed. Each case independently replays all 16 solutions and verifies budget metadata. Stop on first blocked case, never discard or overwrite failures. Resume only at clean case boundaries with unchanged config and complete verified saved cases; interrupted partial case requires a fresh run. Stage C reader validates all new measurements before fitting.

Native Mac shell (not Docker):

~~~bash
unset JAX_PLATFORMS
export GRAPH_BACKEND=mlx JAX_PLATFORMS=cpu
.venv-mlx-graph/bin/python -u -m worker.dataset_v3_sweep \
  --training-dir artifacts/neural_runs/ef48fb5a3f92 \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --output artifacts/expanded_sweep_v084/run01 --check-only
~~~

After successful preflight, rerun without --check-only. 2,176 new observations, aggregate nominal replay cap 1.36 billion (136 x 4 x (250k+500k+750k+1M) = 1.36 billion); actual work can be smaller. No fitting or evaluation-based model selection. Completed: 18 tests passed, native preflight PASS, 136/136 verified, 2,176 new observations. Stage C retraining subsequently completed. See the [archive audit](../logs/v0.8.4.md) and evidence manifest. Preserve the original sweep config; basename collision in stage implementation hashes is documented; future evidence must use path-qualified keys. New evaluation is exposed through descriptive summaries and is not blind.


## Stage C — fixed-operator scaling implementation

Implemented in app/operator_scaling_v084.py. The exact reviewed v3, v080 and historical measurement digests are pinned. Before any fit, the CLI replays both expanded sweeps (28 + 136 cases, 2,624 route records), checks the old historical measurement inventory, recomputes scalar and graph inputs, and validates the frozen nested fit groups and new evaluation exclusion. The historical 46-case route search is not rerun. Path-qualified implementation hash keys avoid the Stage B basename collision; original Stage B evidence remains unchanged.

30 encoder fits (5 folds x 3 sizes x 2 budget modes), 120 Bayesian heads, identical v083 architecture and optimization. Fit-only target spectra and raw latent fields recorded at each query; per-query, case-joint and pooled case-query spectra distinguish across-case variation from budget variation. Old outer test cases evaluated once per size/mode/condition; new 27-case evaluation set evaluated separately per fold and summarized by mean fold metrics, never 135 independent cases. New evaluation is exposed; no hyperparameter selection on either evaluation cohort. Full-mode decisions and costs use saved independent restarts, not live adaptive searches. Seven new tests added; 25 selected tests passed locally.

~~~bash
git switch main
git pull --ff-only origin main
docker compose build api
docker compose run --rm api python -m pytest -q tests/test_dataset_v084.py tests/test_v3_sweep_v084.py tests/test_operator_scaling_v084.py

docker compose run --rm api python -m app.operator_scaling_v084 \
  --training-dir artifacts/neural_runs/ef48fb5a3f92 \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --v2-sweep artifacts/expanded_sweep_v080/run01 \
  --v3-sweep artifacts/expanded_sweep_v084/run01 \
  --output artifacts/operator_scaling_v084/run01.json \
  --check-only
~~~

After preflight PASS, repeat without --check-only. Output must not already exist. No new native search, no ranker retraining. Completed: 25 tests passed, 30 encoder fits and 120 heads. Report SHA256 0fc38698b559826dfa499a4e469a0cc308bdd8d03354a65df3cb49dd793edc03. Stage D stored-report audit completed; see [results and limitations](../logs/v0.8.4.md). No independent retraining or raw route replay in the archive audit.
