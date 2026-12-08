# v0.7 — safe upgrade and execution

## Preserve existing work
Do not replace or trash the project directory. Keep `artifacts/`, `data/`, `.env`, `.venv*`, `metal-resolved.txt`. The frozen manifest, original Fleet-v2 gzip cases and v0.4.3 run `598335b89638` must remain available. Stop the native worker with Ctrl-C before changing files, and stop Compose services. No need to re-profile or freeze again.

```bash
cd ~/Desktop/github/global_vrp_sample_1
ls -lh artifacts/fleet_selections/frozen_dataset.json
ls -lh artifacts/fleet_runs/598335b89638/config.json
docker compose stop
archive="$HOME/Downloads/Global_Logistics_Scientific_Harness_v0.7_neural_guided_search.zip"
stage="$(mktemp -d)"
unzip -q "$archive" -d "$stage" && rsync -av --exclude='.env' --exclude='.venv*' --exclude='artifacts/' --exclude='data/' --exclude='metal-resolved.txt' "$stage/logistics_scientific_harness_v0.7/" "$HOME/Desktop/github/global_vrp_sample_1/"
```

Native worker (separate terminal; use the previously working .venv-metal, no reinstall):

```bash
cd ~/Desktop/github/global_vrp_sample_1
.venv-metal/bin/python -c 'import jax, flax, optax, orbax.checkpoint; print(jax.__version__, flax.__version__, optax.__version__)'
JAX_PLATFORMS=cpu CHECKPOINT_DIR="$PWD/artifacts" bash scripts/start_native.sh
```

The trusted local `.env` must keep the same WORKER_TOKEN and NATIVE_URL as Docker. If `.env` sets CHECKPOINT_DIR, it must resolve to this project's artifacts directory. Do not expose the native worker port to untrusted networks; it binds on 0.0.0.0 to allow Docker host access. No E2B or MLX required. Leave both processes running during experiment.

In another terminal:

```bash
cd ~/Desktop/github/global_vrp_sample_1
docker compose up --build -d
curl -s http://localhost:8000/fleet/neural/readiness | python3 -m json.tool
```

Expect `dataset.ready: true`, `worker.ready: true`, `worker.backend: cpu`, `worker.version: 0.7`. Readiness does not verify all data hashes or teacher files; these are checked during actual runs. A 404 at the native health endpoint means old worker code is still running; restart it after updating. A shared artifacts error means CHECKPOINT_DIR differs from bind mount. If missing packages, use the existing environment's package manager to install compatible Flax/Optax/Orbax versions; do not upgrade JAX/Metal automatically. 

## UI section 00f
1. Controlled: mode evaluations, limit 10000, topk 1, steps 30, seed 42. Synthetic train/test reuse is deliberate plumbing validation, not generalization. Check five case statuses and training loss, not superiority or all oracle matches. Save ZIP.
2. Train: scope Train, steps 300, seed 42; review license. All 46 NA Train cases, verified historical assignments only. Budget/topk not used for training. Save ZIP and run ID. No validation/EU teacher reads.
3. Smoke: select the completed Train run, wall-clock 5 seconds, K=4, seed 42. Two smallest NA validation cases by metadata. Save ZIP. Do not retrain or tune on smoke without recording the change.
4. NA Validation: same trained run, wall-clock 5 seconds, K=4, seed 42. 11 cases, 4 arms. Then optional evaluations cap 100000 (3 matched arms) with same model/K/seed. A count cap is not equal actual work, and a 180s safety stop invalidates count comparison. Save ZIP. No EU evaluation in v0.7.

A PASS means valid independently verified solutions / successful fit, not neural superiority. Model training and one-time inference compilation are recorded separately; per-case ranking, feature generation and inference are timed in the neural arm. Case loading and support checks are common and outside search timing. The v0.6 classical arm retains its legacy search timer (final independent replay outside); report separately rather than calling it perfectly matched. Time limits are cooperative, not hard real-time deadlines. No need to run sections 00–00e or the legacy experiment. Do not restart worker/API during an active run; if interrupted, retain partial evidence and start a new run after checking the native process is idle. The API may retain a nonterminal status if the worker is killed abruptly; inspect `artifacts/neural_runs/<id>/dispatch_error.txt` and worker logs.
