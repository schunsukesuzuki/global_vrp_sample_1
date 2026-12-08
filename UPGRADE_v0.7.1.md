# v0.7.1 — Metal-first dynamic graph ranking

Stop the existing native worker (Ctrl+C in its own terminal; if necessary inspect `lsof -nP -iTCP:8100 -sTCP:LISTEN` and stop only the confirmed old worker). Stop Docker. Update the existing source with rsync, excluding `.env`, `.venv*`, `artifacts/`, `data/`, and `metal-resolved.txt`. Do not remove or replace the project directory. No reinstall or upgrade of the existing jax-metallib environment is required.

From the project root, before starting the worker:

```bash
.venv-metal/bin/python -m scripts.graph_metal_smoke
```

Runs actual graph training, repeated inference, parameter device checks, checkpoint save/restore, and CPU/MPS numerical comparisons in separate processes. This is a tiny safety test (not a proof of general numerical correctness). If it fails, stop and retain the traceback; do not switch silently to CPU. The CPU mode is available only by explicit `JAX_PLATFORMS=cpu` for diagnosis. `mps` is the platform registered by jax-metallib (not `metal`).

```bash
JAX_PLATFORMS=mps CHECKPOINT_DIR="$PWD/artifacts" bash scripts/start_native.sh
```

The launcher checks the selected backend before starting uvicorn. Default is mps. It sets the plugin's true-fp32 GEMM option by default. Leave this terminal running. In another terminal:

```bash
docker compose up --build -d
curl -s http://localhost:8100/health | python3 -m json.tool
curl -s http://localhost:8000/fleet/neural/readiness | python3 -m json.tool
```

Expect backend `mps`, version `0.7.1`, and ready true (dataset ready depends on the existing frozen manifest). OR, constraint verification, and feature extraction remain CPU. Do not run the legacy NN experiment for this graph protocol.

In 00f, choose evaluation count (not 5s wall clock). Suggested sequence: Controlled, 10,000, Top K=4, 30 steps, seed 42; require correctness and oracle_gate_pass. Train, NA Train, 2,000 steps, seed 42; select the resulting v0.7.1 trained model for Smoke (2 cases), then NA Validation (11 cases), both with 1,000,000 evaluations / arm / case, Top K=4 and seed 42. The actual number of evaluations may be smaller because eight starts remain the search ceiling. Evaluation mode has 1,800s/arm/case cooperative safety timeout, not a research SLA. A timeout is recorded and excluded from verified aggregates. Download evidence for every run. v0.7 checkpoints are intentionally incompatible, because the architecture and features changed. Do not re-freeze the data or use EU for tuning.

See `docs/graph_metal_v071.md` for scope and limitations.
