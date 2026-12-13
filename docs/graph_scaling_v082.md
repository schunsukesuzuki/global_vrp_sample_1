# v0.8.2 — Graph encoder scaling before neural operator research

User hypothesis: 200 updates and 6 latent dimensions may be insufficient. The v081 loss decrease and near-rank-one embeddings do not establish whether more updates or capacity will help. Keep all original inputs, labels, group folds, Bayesian priors and allocation rules. Compare:
- F: historical 12 hidden, 6 latent, 200 updates (pinned v081 report).
- G: 12/6, 2000 updates, same LR .01 and L2 .01; isolates longer optimization.
- H: 32/16, 2000 updates; jointly changes hidden and latent width.
- I: 32/16, 2000 updates, same initial state as H, adds weighted variance/covariance penalty.
- J: wide random encoder initialized identically to H/I, no encoder updates.
C/D/E/F are copied from the SHA-pinned report; G 200-step checkpoint must reproduce F weights and normalizers within fixed tolerance. All new conditions fit only frozen fit IDs, group weights unchanged. 200 and 1000 step weights saved; final 2000 weights used regardless of outer scores. No selection on test. 2 layers, same 128 sampled nodes and directed 8 neighbors. No additional dependencies or neural ranker retraining.

Diversity penalty: weighted covariance C of pooled embeddings, sd_j=sqrt(C_jj+1e-6). Add mean(max(0,0.2-sd_j)^2) + sum of squared off-diagonal C entries / [d(d-1)], unit weight. It encourages nonzero per-channel variance and reduced cross-covariance, not guaranteed independence. Analytic gradient and finite-difference tests. Same auxiliary standardized 16 unserved responses. Bayesian head conditional on learned features; 16+10 predictors for H/I/J. No uncertainty propagation. Primary I-C group MAE; G-F optimization, H-G width, I-H diversity, H/J and I/J training-control contrasts. Compare fixed NN-only and uniform. Report auxiliary fit/test standardized MSE, loss components, fit/test PCA spectrum/participation ratio, checkpoints, embeddings and paired decision outcomes. More updates/capacity may worsen overfitting. Exposed exploratory folds, only 42–43 fit groups; no blind test. No neural operator yet; postponed to v0.8.3, uncertainty-aware operator to v0.8.4.

## Run from repository root

~~~bash
git switch main
git pull --ff-only origin main
docker compose build api
docker compose run --rm api python -m pytest -q tests/test_graph_v082.py tests/test_graph_v081.py tests/test_graph_v080.py tests/test_selector_v076.py tests/test_dataset_v0791.py
docker compose run --rm api python -m app.graph_scaling_experiment \
  --training-dir artifacts/neural_runs/ef48fb5a3f92 \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --new-sweep artifacts/expanded_sweep_v080/run01 \
  --reference artifacts/graph_representation_v081/run01.json \
  --output artifacts/graph_scaling_v082/run01.json
~~~

CPU only; 30,000 full-batch updates across five folds and three trained conditions. No new routing search. Existing saved new-route evidence replayed before analysis. New output required; no restart support. Mac Studio reported 32 passed in 2.75 s and successful report generation. The primary I-C hypothesis was not supported (group MAE 15.21102% vs 11.64812%); H/I showed one improvement and zero regressions vs uniform. Detailed JSON audit completed: checkpoint parity passed, fit/test spectra independently recomputed, and all stored allocations matched. Effective dimensional collapse persists despite the diversity penalty. See [results and detailed audit](../logs/v0.8.2.md).
