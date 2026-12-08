# v0.7.1.1 — MLX GPU / JAX CPU

Backend-only port of v0.7.1 Graph Transformer. MLX is the default graph worker; JAX CPU remains the reference. JAX MPS is disabled after the observed MPS result tensor error. Preserve all `artifacts/`, `data/`, `.env`, `.venv*`, and resolved dependency files. Stop the old native worker (Ctrl-C in its terminal), then stop Compose. No data re-profiling or freeze needed.

```bash
cd ~/Desktop/github/global_vrp_sample_1
docker compose stop
lsof -nP -iTCP:8100 -sTCP:LISTEN
archive="$HOME/Downloads/Global_Logistics_Scientific_Harness_v0.7.1.1_mlx_graph.zip"
stage="$(mktemp -d)"
unzip -q "$archive" -d "$stage" && rsync -av --exclude='.env' --exclude='.venv*' --exclude='artifacts/' --exclude='data/' --exclude='*-resolved.txt' "$stage/logistics_scientific_harness_v0.7.1.1/" "$PWD/"
```

Do not delete the project directory. Install MLX into a **new isolated environment**; do not run native_setup.sh or upgrade JAX. Existing `.venv-mlx` for LLM/VLM is untouched.

```bash
bash scripts/setup_mlx_graph.sh
.venv-mlx-graph/bin/python -u -m scripts.graph_mlx_smoke
```

The parity script calls the existing `.venv-metal/bin/python` in a JAX CPU subprocess and exports identical initial float32 parameters and synthetic inputs. It compares logits, loss, gradients, 3 Adam steps, then checkpoint replay. It fails on any mismatch; do not start training if it fails. Tolerances rtol 0.02, atol 0.0002 (updated weights 0.0003); this is a finite numerical smoke test, not proof of equivalence on all inputs. The Mac GPU must be available; no fallback. Setup records `mlx-graph-resolved.txt`.

```bash
unset JAX_PLATFORMS
GRAPH_BACKEND=mlx CHECKPOINT_DIR="$PWD/artifacts" bash scripts/start_native.sh
```

Leave the native worker running; in another terminal:

```bash
docker compose up --build -d
curl -s http://localhost:8000/fleet/neural/readiness | python3 -m json.tool
```

Expected worker version `0.7.1.1`, backend `mlx-gpu`, `ready: true`. Explicit reference mode (stop existing worker first): `GRAPH_BACKEND=jax-cpu JAX_PLATFORMS=cpu CHECKPOINT_DIR="$PWD/artifacts" bash scripts/start_native.sh`. Legacy `/train`, `/predict` endpoints are JAX-only and return HTTP 409 under MLX, so use 00f for this release. Existing JAX CPU graph checkpoints can be read in JAX mode only; MLX requires a new train run, and the UI filters by active backend. MLX checkpoint is float32 NPZ with parameters and Adam moments/step, hash-checked by existing manifest; resume training is not implemented.

00f experiment order, seed 42, evaluation count mode, K=4: Controlled 10,000 evaluations and 30 steps; Train 2,000 steps; Smoke 1,000,000 evaluations; NA Validation 1,000,000 evaluations. Select new MLX Train Run ID for Smoke and Validation. Download evidence ZIP after each. Oracle gate failure blocks Controlled completion. 30-minute per-arm safety limit and 8-start cap are unchanged. EU is untouched. No wall-clock performance requirement.

No Metal device was available during release creation. Run parity locally before experiments. No claim of numerical parity or speedup until measured.
