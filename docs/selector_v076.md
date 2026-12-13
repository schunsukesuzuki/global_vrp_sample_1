# v0.7.6 — Case-block predictive interval calibration

## Research question

Can the v0.7.4 Bayesian regression's nominal 90% unserved-count prediction intervals achieve better out-of-sample coverage, at an acceptable interval width, when calibrated on independent case blocks? The motivating v0.7.5 development validation covered only 71/110 observed unserved-count outcomes (64.55%). That validation is already exposed and is NOT used for fitting, calibration, or method selection in this experiment. This release calibrates intervals only; it does not modify posterior scenario draws, the adaptive allocation rule, OR search, objective, or neural checkpoints. An improved coverage metric is not evidence of improved decision quality.

## Fixed protocol

Use the saved, completed v0.7.4 Selector Train sweep (46 NA Train cases; four arms and four budgets each). Audit source and artifact hashes, planned cohort, case identity, budget and objective consistency. No solver calls, no EU or validation inputs, no fresh neural training. The original fitted regression implementation remains byte-identical.

A deterministic SHA256 ordering using case ID and the frozen seed defines five outer test folds. Each outer training pool is independently split into 10 calibration cases and the remaining 26–27 fitting cases. Refit the existing Bayesian regression on fitting cases only. Predict on calibration cases using the existing posterior simulation. Score each whole case, rather than treating 16 correlated measurements as independent observations.

For case i with n_i visits, observed unserved count y_iau for arm a and budget level u, and raw posterior interval [L_iau,U_iau], use the nonconformity score:

$$
s_i=\max_{a,u}\frac{\max(L_{iau}-y_{iau},y_{iau}-U_{iau},0)}{n_i}.
$$

For m calibration cases and alpha=0.10, choose order statistic rank ceil((m+1)(1-alpha)), using one-based indexing. With m=10 this is the maximum score. Expand the raw interval:

$$
[L'_{iau},U'_{iau}]=[\max(0,L_{iau}-n_iq),\min(n_i,U_{iau}+n_iq)].
$$

The score is nonnegative: intervals can only widen or stay unchanged. Report marginal coverage over all observed arm/budget combinations, simultaneous coverage of all 16 outcomes per case, normalized mean width and upper/lower misses. The finite-sample split-conformal statement concerns a new exchangeable case block and a fixed fit independent of calibration; it is not an established guarantee for this dataset or geography. Outer folds share data and are descriptive; not independent trials. Frozen neural rankers were trained on all NA Train, so this is selector-level cross-fitting, not neural cross-fitting.

For a separately persisted candidate calibrated model, use a fixed 34-case fit / 12-case calibration split from all 46 NA Train cases (no reuse of outer test metrics to pick the split). Save model, calibration scores, IDs, quantile, metrics, source hashes and implementation hash. Do not refit the final model on its calibration cases. No runtime integration or allocation claims until a later protocol addresses calibrated scenario draws and cross-arm dependence.

## Execution on Mac Studio

Keep the existing MLX environments and original artifacts. Pull the new branch or main. Build the API image, then execute:

~~~bash
docker compose build api
docker compose run --rm api python -m pytest -q tests/test_selector_v076.py

docker compose run --rm api python -m app.selector_calibration \
  artifacts/neural_runs/ef48fb5a3f92 \
  --output artifacts/selector_calibration_v076/ef48fb5a3f92.json
~~~

The command must use Selector Train, not validation run 0ea587a52fb5. Output must be a new path outside the source run. No native worker is needed; NumPy/CPU only. The module refuses incomplete, incompatible, modified or leaked input. No result is written when input checks or fitting fail.

## Tests and limitations

Six synthetic tests passed in the development container (3.70 s), using the actual frozen Bayesian selector and portfolio source from the supplied archive, with unrelated solver imports stubbed locally. Tested source blobs match those committed. Full repository tests remain unreported. Mac Studio Docker subsequently passed all six tests (2.18 s), and the real 46-case calibration completed. Archive checks do not constitute fresh route replay or a malicious-tampering-proof signature.

## Recorded experiment results

The five-fold experiment improved marginal unserved-count coverage from 520/736 (70.65%) to 719/736 (97.69%) and simultaneous case coverage from 26/46 (56.52%) to 44/46 (95.65%). Mean normalized interval width grew from 19.67% to 33.75% (1.71533x). All 17 remaining misses were above the upper bound. The final 34/12 split produced q=0.18009478672985782. Pooled cross-fitted arm residual correlations were 0.927–0.996, and remained 0.936–0.997 after averaging across budgets by case. See the [versioned experiment log](../logs/v0.7.6.md) for fold metrics, limitations and proposed v0.7.7 protocol.

Review coverage AND width. A trivially wide interval may be unhelpful. The subsequent v0.7.7 can investigate dependence and calibrated joint predictive scenarios; v0.7.6 does not alter v0.7.4 runtime or its decisions.
