# v0.7.7 — Matched-marginal shared-factor dependence modeling

## Research hypothesis and design

The v0.7.6 case-out-of-fit unserved-count residual correlations (0.927–0.996 across arms) motivate a shared difficulty factor. Does cross-arm dependence improve joint forecasts when marginal forecasts and the decision rule are held fixed? Compare paired case-level energy and variogram scores (lower is better). Record unchanged marginal coverage and width as an invariance check, not a calibration improvement. Record decisions as a secondary exploratory result; no threshold tuning. Negative or null decision results are retained.

This release implements a **regularized plug-in Gaussian factor rank copula** around the frozen conjugate Bayesian regression, not full hierarchical Bayesian factor inference. The original regression already correlates budget-level residuals within each arm (fixed rho=0.75); its complete within-arm objective trajectories are retained. Only the alignment across arms changes.

Reuse exactly the v0.7.6 deterministic five outer folds and inner splits: 26–27 marginal-fit cases, 10 dependence-estimation cases, 9–10 outer test cases. The 10 dependence cases are excluded from regression fitting; the outer test cases are excluded from both. No reuse of global v0.7.6 out-of-fold residuals to estimate fold-specific dependence. Final candidate: 34 fit / 12 dependence cases. Frozen neural rankers were trained on all NA Train, so this is selector-level cross-fitting, not neural cross-fitting.

## Algorithm

For each dependence case i, arm a, and budget u, compute normalized residuals against the frozen model's posterior median and average over the four budgets:

$$
e_{ia}=\frac{1}{4 n_i}\sum_u(y_{iau}-\operatorname{median}(Y_{iau})).
$$

Estimate the 4x4 sample correlation R across case blocks (constant residual columns have zero cross-correlation). Use fixed shrinkage 0.20, R_s=0.8 R+0.2 I. With leading eigenpair (d,v) of R_s, define loadings as sqrt(max(0,d-1)) times v, clipped componentwise to [-0.95,0.95], zero on constant columns. The sign of v is oriented by its sum; sign reversal is distributionally equivalent. This is a fixed spectral heuristic, not maximum-likelihood factor estimation. Draw independent standard normals Z and epsilon_a:

$$
G_a=\lambda_a Z+\sqrt{1-\lambda_a^2}\epsilon_a.
$$

For each arm, sort the original 1,024 posterior trajectories by the mean unserved count over four budgets (randomized tie-breaking with a fixed case seed). Rank-align this whole trajectory to G_a. Apply one common permutation to all four budgets and every objective component of that arm. All empirical within-arm joint objective distributions and marginal quantiles are exactly preserved. No calibrated scenario law follows automatically from v0.7.6 conformal intervals; this experiment does not inflate posterior draws. Other objectives are moved with the trajectories, not separately calibrated or explicitly modeled for cross-arm dependence. No monotonic performance constraint across budgets is imposed.

## Evaluation

For the 16-dimensional unserved-count fraction vector, empirical energy score (ensemble distribution, including self pairs) is

$$
ES=\frac{1}{\sqrt{16}}\left[\frac1M\sum_s\|X_s-y\|_2-\frac1{2M^2}\sum_{s,t}\|X_s-X_t\|_2\right].
$$

For p=1/2, report the mean over unordered pairs of the variogram terms

$$
VS_{jk}=\left(|y_j-y_k|^{1/2}-\frac1M\sum_s|X_{sj}-X_{sk}|^{1/2}\right)^2.
$$

Report all 120 pairs and the 96 cross-arm pairs separately. Equal case weighting. Scores measure unserved-count joint prediction only, not all objectives or runtime. Preserve the v0.7.4 exact lexicographic decision rule, 35 allocations, cap, OOD and posterior win/margin safeguards. Evaluate selected allocations from stored arm-budget outcomes, not fresh solver calls. Oracle35 is the best observed allocation among those 35, not a global routing optimum. Record paired selected objectives, proposals and fallback reasons.

## Mac Studio execution

Use the original complete training run, not validation or the v0.7.6 JSON alone.

~~~bash
docker compose build api
docker compose run --rm api python -m pytest -q tests/test_selector_v076.py tests/test_selector_v077.py
docker compose run --rm api python -m app.selector_dependence \
  artifacts/neural_runs/ef48fb5a3f92 \
  --output artifacts/selector_dependence_v077/ef48fb5a3f92.json
~~~

CPU-only; no MLX worker, neural training or route replay required. Reuse v0.7.6 full training-archive integrity checks. Output must be new and outside the source run. Existing worker/API/UI and checkpoint hashes are unchanged.

## Evidence and limits

Six new synthetic tests passed locally (1.69 s), using actual frozen selector/portfolio source with unrelated solver imports stubbed. The new source and test blobs match the locally tested files. An offline real-measurement preview completed on the provided v0.7.6 analysis ZIP (46 cases, 736 observations). Training measurement SHA256 was checked against the manifest and v0.7.6 report, and selector source SHA256 was matched. The preliminary ZIP lacked the full original training archive. Mac Studio subsequently completed the full CLI provenance gate and the 12-test v0.7.6/v0.7.7 Docker regression run (2.74 s). See [version log](../logs/v0.7.7.md) for results. No licensed inputs, per-case report or checkpoints are published. No independent external test; folds overlap and the previously exposed NA Train cohort motivated this method. No inferential significance claim.

## Recorded decision analysis

The complete Mac Studio run reproduced the joint-score improvements and 46 uniform selections. Retrospective Oracle35 analysis identifies 18/46 cases with improvement potential: 417 additional served visits in five cases and 332,447 seconds of aggregate route travel savings in 13 travel-only cases. Fixed NN-only achieved 15 wins, 30 ties and one loss against uniform. These are observed sweep comparisons, not achieved sequential-policy improvements. The [version log](../logs/v0.7.7.md) records the six rejected proposals, budget response, termination-state association, constrained probe-pair oracles and fold loadings. A two-arm probe uses half the total cap; incremental execution equivalence and restart costs must be checked before online use.
