# v0.8.1 — Graph Representation Learning

Fixed sampled directed graph (128 unique visit locations, eight outgoing and incoming neighbors). Nodes aggregate visit demand, service, windows, static fleet eligibility and directed depot proximity. Edge weights are row-normalized inverse travel-time weights. Two tanh message-passing layers (12 hidden, six latent channels), mean pooling. A linear auxiliary head predicts 16 normalized unserved counts from scalar features and embedding. Fit-only group-weighted normalization and squared loss, L2=0.01, full-batch Adam 200 steps at 0.01, seed 42+fold. Analytic reverse pass in NumPy; no new dependencies. Fixed choices, no tuning. Random control uses identical initial encoder, normalization and graph, without encoder training.

C scalar 10, D handcrafted 19, E scalar+random 16, F scalar+learned 16. Same frozen v2 group folds and Bayesian head as v080; fit IDs only, calibration/dependence reserved. Primary F minus C group-mean normalized MAE; F minus E tests learned vs random representation; F minus D descriptive representation comparison. Record all four decisions, fold weights, normalizers, embeddings and head models. C/D case-level reproduction against pinned v080 report required. Conditional Bayesian uncertainty ignores encoder uncertainty; no neural ranker retraining or new search, no blind evaluation. Small exposed cohort; negative results retained. No claim of full graph invariance or operator learning.

## Run
~~~bash
git switch main
git pull --ff-only origin main
docker compose build api
docker compose run --rm api python -m pytest -q tests/test_graph_v081.py tests/test_graph_v080.py tests/test_selector_v076.py tests/test_dataset_v0791.py
docker compose run --rm api python -m app.graph_representation_experiment \
  --training-dir artifacts/neural_runs/ef48fb5a3f92 \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --new-sweep artifacts/expanded_sweep_v080/run01 \
  --reference artifacts/graph_feature_v080/run01.json \
  --output artifacts/graph_representation_v081/run01.json
~~~
CPU only. Full archived sweep evidence required; replays new saved solutions, no new searches. Output must be new. Completed: 26 tests in 2.47 s, C/D parity PASS, F group MAE 14.36931% vs C 11.64812% and E 11.00402%. See [results and dimensional collapse diagnostics](../logs/v0.8.1.md).
