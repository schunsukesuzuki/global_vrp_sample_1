# v0.8.0 — Graph Feature Engineering

## Hypothesis and protocol
Compare fixed scalar features (10) and scalar plus directed graph descriptors (19) using the same conjugate model, priors, budget interactions and allocation rule. Graph descriptors use at most 128 coordinate-ordered unique visit locations and 8 outgoing nearest neighbors (or fewer when necessary). Median nearest and kth neighbor travel, nearest-distance CV, reciprocal edge fraction, largest weak component fraction, directed asymmetry, nearest vehicle endpoint travel, endpoint presence and diversity. This is sampled geometry, not a learned embedding or full-graph invariant. Ties by source index, directed travel preserved. Case-block residual likelihood unchanged.

A: old 46 with historical v0.7.6 folds; B: old 46 with frozen v1 group folds; C/D: frozen v2 74 with identical group folds. Use fit IDs only; reserve calibration/dependence IDs; no conformal claims. Primary paired endpoint is group-balanced mean absolute error of posterior median unserved predictions, normalized by visits, D minus C. Also record case-level raw coverage, width and stored-sweep allocation relative to uniform, NN-only and Oracle35. A/B/C comparisons descriptive; C/D isolates feature-set change including OOD geometry. Frozen rankers trained on old 46; selector CV only, not neural OOF.

## Execution
From repo root, after pulling main and building api:

~~~bash
docker compose run --rm api python -m pytest -q tests/test_graph_v080.py tests/test_selector_v076.py tests/test_dataset_v0791.py
~~~

Native Apple Silicon, use original MLX backend, no server required:
~~~bash
unset JAX_PLATFORMS
export GRAPH_BACKEND=mlx JAX_PLATFORMS=cpu
.venv-mlx-graph/bin/python -u -m worker.expanded_sweep \
  --training-dir artifacts/neural_runs/ef48fb5a3f92 \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --output artifacts/expanded_sweep_v080/run01 --check-only
~~~
Remove --check-only only after preflight passes. Reuse old 736 observations; 28 new cases x 16 independent invocations = 448. Nominal cap 280 million route evaluations total. Original source hashes, model manifests, checkpoint hashes, backend version, v1 and v2 digests must match. No automatic fallback/retraining. Per-case evidence saved; any blocked case prevents analysis, no resume implemented. Use new output directory for retries. Do not run concurrent native search workloads.

~~~bash
docker compose run --rm api python -m app.graph_feature_experiment \
  --training-dir artifacts/neural_runs/ef48fb5a3f92 \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --new-sweep artifacts/expanded_sweep_v080/run01 \
  --output artifacts/graph_feature_v080/run01.json
~~~
Analysis replays all new solutions against the independent verifier; validates old archive via v076 gate. Report retains group and case comparisons, old-case subset metrics and paired C/D results. No development/EU outcome access. Mac Studio completed 20 regression tests (2.33 s), preflight, 448 additional verified observations and all four comparisons. Primary hypothesis not supported: group-balanced MAE 11.64812% scalar vs 12.27302% graph; all decisions uniform. See [final results and interpretation](../logs/v0.8.0.md). No runtime/UI modifications.
