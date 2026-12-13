# v0.8.3 — Query-conditioned graph neural operator

## Model and hypothesis

Keep frozen Dataset v2 (74 train cases / 71 groups, 1,184 arm-budget observations). Defer dataset expansion and retraining until after v083. Model the response field over fractional search budget b in [0.25,1], per algorithm arm, with four transformed targets (unserved fraction, vehicle fraction, log travel per visit, log runtime). This is a finite-sensor neural integral operator prototype, not a claim of continuum convergence or resolution invariance.

Use the unchanged directed sampled graph of v081 (up to 128 unique visit locations, eight incoming/outgoing neighbors). Let h_i = tanh([x_i, Aout x_i, Ain x_i] W1 + c1). Let a_i = [h_i, Aout h_i, Ain h_i]. Query features q(b) = [log b, b-0.625]. The budget-dependent kernel is z(b) = mean_i tanh(a_i W2 + q(b) Q + c2). Pooling occurs after query interaction; no fixed graph-level latent bottleneck before budget conditioning. Conditional readout uses scalar features, log budget and its two historical interactions, and z(b). Width 16, hidden 12; group-weighted full-batch auxiliary training on all four transformed targets, Adam 400 updates, LR .005, L2 .01. Fixed seed 42+fold. The head is conjugate normal-inverse-gamma with historical case-block rho .75, 1024 posterior scenarios and same allocation thresholds. Node/scalar/target normalization uses fit-only cases. The common OOD gate uses scalar geometry. Conditional uncertainty excludes encoder uncertainty. Outputs at unobserved budgets are predictions only.

| Condition | Field |
|---|---|
| K | Scalar linear, common head and normalization |
| L | Random kernel, one-node scalar field |
| M | Random kernel, directed graph field |
| N | Learned query-conditioned directed graph kernel |

Primary contrast N-K group-balanced normalized MAE. M-L graph-field contrast; N-M learned vs random; historical C-J comparisons descriptive (normalization/OOD differ). All fit IDs only; calibration/dependence IDs reserved. Reproduce historical allocations from source measurements and validate report source/folds; record actual v082 report digest (not previously independently pinned). C-J copied from validated reference, not rerun.

## Budget interpolation

Two separately fitted protocols per fold. Full: train at 25/50/75/100%, evaluate same four on held-out groups; evaluate 35 saved allocations and fixed uniform/NN-only/Oracle35. Sparse: train encoder, normalization and readout exclusively at 25/50/100%, evaluate 75% on held-out groups. This tests joint held-group/held-budget interpolation; no claim about unmeasured budgets, monotonicity, continuation or live allocation. Independent restarts need not give monotone outcomes. No new search or development/EU outcome reads. No choice of model or epoch based on test metrics. Prior outer folds already exposed.

## Run

~~~bash
git switch main
git pull --ff-only origin main
docker compose build api
docker compose run --rm api python -m pytest -q tests/test_operator_v083.py tests/test_graph_v082.py tests/test_graph_v081.py tests/test_graph_v080.py tests/test_selector_v076.py tests/test_dataset_v0791.py
docker compose run --rm api python -m app.operator_experiment \
  --training-dir artifacts/neural_runs/ef48fb5a3f92 \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --new-sweep artifacts/expanded_sweep_v080/run01 \
  --reference artifacts/graph_scaling_v082/run01.json \
  --output artifacts/neural_operator_v083/run01.json
~~~

CPU NumPy; 4,000 full-batch encoder updates (5 folds x 2 protocols x 400). Replay of stored new route evidence, not fresh search. Output must be new. Completed: 39 tests passed in 2.64 s; full and held-budget reports audited. N-K primary hypothesis not supported. L reduces aggregate unserved by 233 vs fixed NN-only, but advantage depends on pb-0079; L has best held-budget group MAE (10.38424%). See [results and audit](../logs/v0.8.3.md). After v083, plan a separately frozen expanded dataset and retrain matched controls/operators before uncertainty-aware experiments. No runtime/UI changes.
