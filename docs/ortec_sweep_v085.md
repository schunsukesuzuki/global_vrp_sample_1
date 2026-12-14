# v0.8.5 A.2c — Native MLX qualification and matched response sweep

Status: implementation complete; local regression and native qualification pending.

## Locked experiment

Dataset v4: 248 admitted external cases (199 train, 49 evaluation; 194/48 screened groups). Preserve all frozen roles, original folds and exclusions. The finite-header-fleet partial-coverage task is not the original ORTEC all-served benchmark. Reuse historical v074 rollout and imitation checkpoints, source hashes, backend and search kernel. No model training or evaluation-driven tuning.

PlanarFeatures reads original x/y and applies case-local axis standardization with std floor 0.01 in source units and clipping to [-8,8]. All inherited dynamic features are unchanged. The original search function is privately bound to the planar feature class, not globally monkeypatched. The transferred ranker is out of domain: compatibility is not predictive accuracy.

Four independently restarted arms (unrestricted, heuristic_topk, imitation_topk, neural_topk), four route-replay caps (250k, 500k, 750k, 1M), seed 42, top-k 4. Observe unserved, vehicles used, travel seconds and algorithm seconds. Lexicographic unserved then travel objective. 3,968 new observations; nominal 2.48 billion replay evaluations, not equal actual work or time.

## Regression (Docker)

~~~bash
git switch main
git pull --ff-only origin main
docker compose build api
docker compose run --rm api python -m pytest -q \
  tests/test_dataset_v084.py tests/test_v3_sweep_v084.py \
  tests/test_operator_scaling_v084.py tests/test_regime_residual_v085.py \
  tests/test_loss_film_v085.py tests/test_ortec_inventory_v085.py \
  tests/test_ortec_dataset_v085.py tests/test_ortec_sweep_v085.py
~~~

15 new synthetic tests, 84 expected selected tests. Execution pending.

## Native qualification (Mac shell, not Docker)

~~~bash
unset JAX_PLATFORMS
export GRAPH_BACKEND=mlx JAX_PLATFORMS=cpu
.venv-mlx-graph/bin/python -u -m worker.ortec_sweep_v085 qualify \
  --source artifacts/external_sources/ortec2022 \
  --training-dir artifacts/neural_runs/ef48fb5a3f92 \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --v3-config artifacts/expanded_sweep_v084/run01/config.json \
  --output artifacts/expanded_sweep_v085/qualification01
~~~

Recheck frozen v4, historical config, source/checkpoint hashes, backend, license and all 248 selected blobs and transforms. Check native input dimensions/finiteness at three sampled visits per case. Smoke: smallest/median/largest train cases by customer count and ID, all four arms at 4,096 evaluations. Both rankers must actually execute. Independently verify 12 routes and persist evidence hashes. No evaluation smoke search; smoke is not teacher data.

~~~bash
zip -r ~/Desktop/ortec_native_qualification_v085_analysis.zip \
  artifacts/expanded_sweep_v085/qualification01
~~~

Review archive and printed qualification SHA256 before full sweep.

## Full sweep (after qualification review)

~~~bash
.venv-mlx-graph/bin/python -u -m worker.ortec_sweep_v085 sweep \
  --source artifacts/external_sources/ortec2022 \
  --training-dir artifacts/neural_runs/ef48fb5a3f92 \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --v3-config artifacts/expanded_sweep_v084/run01/config.json \
  --qualification artifacts/expanded_sweep_v085/qualification01 \
  --qualification-sha REVIEWED_QUALIFICATION_SHA256 \
  --output artifacts/expanded_sweep_v085/run01
~~~

Replace placeholder with reviewed qualification file digest. Revalidate smoke routes and config before full search. Stop on invalid case or safety timeout; preserve evidence. Resume only at clean verified case boundaries using identical arguments plus --resume. Replay completed cases; partial/blocked case directories require new run. Never overwrite completed runs. Save measurements and summary only after 248 verified cases and 3,968 independently replayed routes.

~~~bash
zip -r ~/Desktop/ortec_sweep_v085_analysis.zip \
  artifacts/expanded_sweep_v085/run01
~~~

Archive audit without original matrices/windows cannot independently prove full source feasibility. A.2d requires audited pinned measurements, not console success alone. No blind-test or independence proof; source and size are confounded. Noncommercial source and local artifacts only.
