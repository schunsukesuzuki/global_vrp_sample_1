# v0.7.5 — Bayesian selector validation and decision diagnostics

## Scientific contract

This release adds independent, read-only diagnostics to the frozen v0.7.4 experiment. No change to the selector, OR kernel, objective, checkpoints, thresholds, training data or source hashes used by the v0.7.4 model loader. Existing trained models remain usable without a new training sweep. Application and worker intentionally continue to report v0.7.4; the diagnostics report is v0.7.5.

Hypothesis H7: problem-conditioned ex-ante allocation improves independently verified Objective B versus equal allocation at the same total replay cap. Compare seven policies (adaptive, uniform, NN-only, four standalone arms). Record ties and regressions without tuning thresholds. Correctness is not superiority. Reused NA development validation is not blind; no EU reads.

## Run on the existing Mac Studio

Preserve local artifacts, frozen data, environments, .env and SQLite. Do not reset or remove local changes. From the existing checkout, if clean and on main:

~~~bash
git fetch origin
git pull --ff-only origin main
~~~

Alternatively switch to v0.7.5 after checking local changes. Use the existing Docker/native worker environment. The new diagnostics itself uses the Python standard library; optional sensitivity also uses the existing NumPy/model environment.

In the existing neural experiment UI, select the same completed rollout model and completed v0.7.4 Selector Train run (historically ef48fb5a3f92), with exact matching backend, seed, Top-K and replay cap. The recorded example used MLX GPU, seed 42, K=4 and B=1,000,000. Run Selector Smoke (two smallest NA validation cases), then Selector Validation (all 11). If the original validation already completed with a verified gate, reuse it. The frozen v0.7.4 runtime performs the search and independent route replay. No retraining.

Replace VALIDATION_RUN_ID with the actual completed evaluation ID, not the training ID:

~~~bash
RUN_ID=VALIDATION_RUN_ID
python -m app.selector_diagnostics "artifacts/neural_runs/$RUN_ID" \
  --output "artifacts/selector_diagnostics_v075/$RUN_ID.json"
~~~

Optional separate report in the original NumPy environment:

~~~bash
python -m app.selector_diagnostics "artifacts/neural_runs/$RUN_ID" \
  --output "artifacts/selector_diagnostics_v075/sensitivity-$RUN_ID.json" \
  --sensitivity
~~~

Output must be a new path outside the source run directory. The module does not modify the experiment, model, journal or original summary. It rejects incomplete/provisional runs, incompatible protocols, inconsistent evidence and hash mismatches. Source evidence remains available for review.

## Metrics

Let $z_p=(U,V,T)$ if vehicle minimization is active, otherwise $(U,T)$. Use exact lexicographic order.

- Allocation and fallback: selected/proposed caps, OOD distance and threshold, proposal win/loss probability, reason and aggregate adaptive allocation.
- Regret: $z_{\rm obs}=\min_{\rm lex}\{z_p:p\text{ is one of the seven observed policies}\}$. Record the first differing metric $j$ and its signed difference $z_{{\rm adaptive},j}-z_{{\rm obs},j}$. No scalarization, global optimum claim or exhaustive 35-allocation oracle.
- Budget utilization: actual replay count / assigned cap. Equal cap is not equal runtime or FLOPs. Report algorithm and policy wall times separately.
- Predictive coverage: for each observed arm-budget combination and metric, $I=\mathbf{1}\{q_{.05}\le y\le q_{.95}\}$; report $\sum I/N$ by metric. Deduplicate objective observations by case/arm/budget; retain runtime repeats. The observation set is policy-selected, not an independent calibration set.
- Time-to-target: first recorded incumbent satisfying $z(t)\le_{\rm lex}z_{\rm uniform,final}$; right-censor at actual termination if not reached. Per-arm times, not portfolio wall time; identical objective values need not represent identical visits. No interpolation.
- Optional local sensitivity: perturb each continuous feature by $\pm0.5$ training SD, same posterior seed. Require exact reproduction of saved decision and matching local selector hash. Changes in allocations and proposal probabilities describe the prediction rule, not causal effects; perturbations may be off-manifold.

## Evidence and limitations

Cross-check dataset digest, planned cohort, train/eval separation, model SHA256, source manifest and frozen source copies, status/config/summary/result copies, pre-search decision, seven allocations, stored independent verification and recommendation, monotone traces. The module does not re-run the route verifier against raw matrices and cannot guarantee detection of a maliciously modified entire archive. The original evaluation performs independent replay.

Six synthetic evidence tests passed locally (report generation, lexicographic regret/censoring, altered decision, model hash, incomplete run, replay budget). Uploaded source blobs match the tested files. Full repository tests, optional sensitivity and Mac real-data integration were not executed. Full NA validation remains pending.

~~~bash
python -m pytest -q tests/test_selector_v075.py
~~~

Next: review full validation before changing calibration or thresholds. Plan v0.7.6 train-only calibration and case-grouped/neural cross-fitting; acquire untouched evaluation data for confirmatory claims.

[Previous selector protocol](selector_v074.md) · [Versioned log](../logs/v0.7.5.md) · [Implementation](../app/selector_diagnostics.py) · [Tests](../tests/test_selector_v075.py)
