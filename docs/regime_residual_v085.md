# v0.8.5 — Regime-conditioned residual response fit

## Stage A (preregistered before execution)

v084 showed the old/new regime tradeoff and persistent latent collapse. Fit actual measured four-target response curves rather than attempting to maximize latent dimension. Preserve the exact frozen v3 inputs, all-new nested fit sets (mean 151 groups), old OOF, reserved calibration groups, and separate new evaluation (27 unique groups, already exposed). Use both full and held-75% protocols. No new search.

P: pooled scalar ridge; Q: same scalar ridge plus known raw problem-type one-hot and its two budget interactions; R: Q plus fixed random graph residual kernel; S: Q plus trained graph residual kernel. All targets use fit-only group-weighted v083 target normalization. Q is frozen before forming in-sample standardized residual y-Q(x,c,b). R/S use the same initial graph kernel, same 16-dimensional query-conditioned architecture and identical final ridge residual head. No scalar bypass in the graph residual. S uses 400 Adam steps, lr .005, graph L2 .01, ridge .01 on residual readout (intercept unpenalized). Baseline ridge same .01. Fixed base seed 42 + fold. No outcome-driven tuning.

Primary contrast S-R on old OOF and separately mean fold new evaluation group-balanced normalized unserved MAE (lower better). Fit MAE and four-target standardized MSE are diagnostics: better training fit alone is insufficient. Q-P isolates added regime basis; R-Q tests random residual features; S-Q tests incremental trained residual. Report both cohorts, regimes, raw four-target MAE, residual and latent spectra. Held-75% never uses level 3 targets during fit. Point predictions use bounded rounded unserved counts for primary MAE; raw transformed four-target error retained. This is a different estimator from v084 Bayesian posterior medians; historical comparison descriptive only. No forced increase of PR. No Bayesian intervals or allocation claims in this stage. Stage B proposal: uncertainty modeling and reserved-group calibration after point-fit audit, with matched controls and no evaluation tuning.

## Run locally

```bash
git switch main
git pull --ff-only origin main
docker compose build api
docker compose run --rm api python -m pytest -q tests/test_dataset_v084.py tests/test_v3_sweep_v084.py tests/test_operator_scaling_v084.py tests/test_regime_residual_v085.py
docker compose run --rm api python -m app.regime_residual_v085 \
  --training-dir artifacts/neural_runs/ef48fb5a3f92 \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --v2-sweep artifacts/expanded_sweep_v080/run01 \
  --v3-sweep artifacts/expanded_sweep_v084/run01 \
  --output artifacts/regime_residual_v085/run01.json --check-only
```

Repeat without --check-only after PASS. Output is exclusive. Completed: 32 selected tests passed; input gate PASS; report SHA256 6cd5b3b82bd8460eb3293f2d74164614cba5927f1f15bf03fcb0ea732162fb3b. See [Stage A audit](../logs/v0.8.5.md). Primary S-R held-group hypothesis not supported; fit and new four-target MSE improve. Next: independent training sample expansion before changing loss/architecture.
