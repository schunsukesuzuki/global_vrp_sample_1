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

Six synthetic evidence tests passed locally (report generation, lexicographic regret/censoring, altered decision, model hash, incomplete run, replay budget). Uploaded source blobs match the tested files. Full repository tests, optional sensitivity and Mac real-data integration were not executed. Full NA validation subsequently completed: see the recorded evidence below.

~~~bash
python -m pytest -q tests/test_selector_v075.py
~~~

## Full NA development-validation evidence — 2026-12-13

Run `0ea587a52fb5`, source Selector Train `ef48fb5a3f92`, rollout `c5281da12633`, MLX GPU, seed 42, Top-K 4, cap 1,000,000 replays/policy/case. All 11 cases VERIFIED, 9,669 visits. Re-analysis of the supplied evidence ZIP with the v0.7.5 diagnostics succeeded; no raw-matrix replay or new search.

| Policy | Served | Actual route evaluations | Aggregate algorithm seconds |
|---|---:|---:|---:|
| Unrestricted | 8,270 | 5,617,744 | 144.52 |
| Heuristic Top-K | 8,269 | 5,588,619 | 147.56 |
| Imitation Top-K | 8,371 | 5,617,387 | 268.19 |
| Rollout Top-K | 8,407 | 5,356,239 | 252.95 |
| Uniform | 8,395 | 6,938,166 | 243.82 |
| Adaptive | 8,395 | 6,938,166 | 246.08 |
| NN-only | 8,424 | 6,214,697 | 292.02 |

Every policy had the same 11,000,000 total cap. Adaptive proposed and selected uniform in all 11 cases; insufficient posterior advantage, not OOD. Adaptive vs uniform: 11 ties; best-of-seven observed regret: seven ties and four regressions. Three travel-time gaps (22,219 / 12,732 / 31,906 seconds), one unserved-count gap (29). NN-only served 154 more than unrestricted and 29 more than adaptive; not a wall-time improvement.

Observed marginal 90% interval coverage: unserved count 71/110 (64.55%), travel 99/110 (90%), runtime 146/154 (94.81%). All validation objective flags were false; no used-vehicle interval observations. Objective coverage combined 170/220 (77.27%). These are policy-selected observations, not independent calibration samples. Unserved count is the first lexicographic priority; this motivates v0.7.6 train-only calibration. Wider intervals alone do not establish improved allocation decisions. No EU evaluation or new generalization claim.

Source summary SHA256: `af984145f37d182dc6eb9abb1cfc1b9483b5d4cf85554571ef3548310dfcb28b`; source selector model SHA256: `88bdcb754255ac732af9112118f25284a4c47f12e17c812eb02c0fe256dc0ceb`. Evidence archive and licensed raw inputs are not redistributed.

Local integration: six v0.7.5 tests passed on Mac Studio Docker (0.04 s); smoke diagnostic completed for run `829b1f2b557d` (2 ties). Full validation archive independently analyzed with the existing diagnostics in the development environment. User-side full diagnostic CLI execution not yet reported.

Next: isolate predictive interval calibration before changing allocation thresholds. Plan v0.7.6 train-only calibration and case-grouped/neural cross-fitting; acquire untouched evaluation data for confirmatory claims.

[Previous selector protocol](selector_v074.md) · [Versioned log](../logs/v0.7.5.md) · [Implementation](../app/selector_diagnostics.py) · [Tests](../tests/test_selector_v075.py)
