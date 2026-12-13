# v0.8.5 Stage A.1 — Loss and conditional operator

Frozen Dataset v3, exact seven input digests, same all-new outer fit and evaluation IDs, both full and held-75%. No new cases or search. Preserve Stage A results. Fixed400 contrasts isolate loss/architecture (FiLM adds parameters); selected-step comparisons assess stopping separately.

R = original random ridge residual; S = original unweighted MSE; T = weighted MSE; U = weighted Huber; V = unweighted MSE + FiLM; W = weighted Huber + FiLM. Weights [4,1,1,1] normalized to mean one; Huber delta 1 in standardized residual units, twice conventional Huber (matches MSE near zero). Q baseline and target normalization unchanged, refit only on the relevant training partition. FiLM acts on graph node preactivation u=aW2: (1+c Gamma)*u+c Beta, then add budget term and tanh; Gamma/Beta zero initialized, L2 .01. All arms share initial field and ridge head. Readout refit minimizes same weighted loss with ridge .01/16, intercept unpenalized; Huber uses IRLS max 50 iterations, tolerance 1e-9, not guaranteed exact convergence. S and R match Stage A.

Inner validation: split only all-new fit groups deterministically by hash within group regime signature, approximately 20%, singleton strata retained in training. No reserved calibration/test/evaluation groups. Inner normalization/baseline fitted on inner train only. At steps 0,25,...,400 refit readout and score inner train/validation group-balanced clipped/rounded unserved MAE using only training budget levels. Earliest minimum selects the step count. Retrain from initial seed on full outer fit; report both selected-step and fixed400. This is checkpoint selection rather than stopping compute early. No external evaluation used to select steps. 5 folds x 2 modes x 5 variants x 2 training passes = 100 trajectories, 40,000 Adam updates (all run to 400 for fixed control). Report all contrasts, no cherry-picking. Primary fixed400 U-T (Huber), T-S (weights), V-S (FiLM); W-U tests FiLM with Huber, W-V joint loss change; selected vs fixed400 per condition. Compare both held cohorts separately; no blind claim or selection on exposed evaluation. R and S matched reference; fit alone insufficient. Save inner curves, per-regime MAE, predictions, learned parameters and latent fields. No Bayesian calibration/decisions yet.

## Run

```bash
git switch main
git pull --ff-only origin main
docker compose build api
docker compose run --rm api python -m pytest -q tests/test_dataset_v084.py tests/test_v3_sweep_v084.py tests/test_operator_scaling_v084.py tests/test_regime_residual_v085.py tests/test_loss_film_v085.py
docker compose run --rm api python -m app.loss_film_v085 \
  --training-dir artifacts/neural_runs/ef48fb5a3f92 \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --v2-sweep artifacts/expanded_sweep_v080/run01 \
  --v3-sweep artifacts/expanded_sweep_v084/run01 \
  --output artifacts/loss_film_v085/run01.json --check-only
```

Repeat without --check-only after PASS. Exclusive output. Completed: 41 selected tests passed (0.28 s), input gate PASS. Report SHA256 1896780d935edabd783f3495afc7a47bf9c57679cabc1ec3c13a1cc5f6b30f41. See [Stage A.1 audit](../logs/v0.8.5.md). U selected improves both held cohorts in both modes vs original R; fixed400 contrasts mixed. R/U differ in readout objective as well as kernel learning, so add a matched random weighted-Huber control before attributing benefit to learned representation. Stage A.2 external data expansion pending.
