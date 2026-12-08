# v0.7.1.2 — MLX GELU gradient correction

User-provided Mac diagnostic: original GELU analytical gradient max error 0.24177207900249043; native mlx.nn.gelu_approx max error 1.2455841758018948e-07. Temporary substitution passed existing full parity (forward, loss, gradients, three Adam updates and checkpoint replay). Exact underlying NumPy dispatch mechanism not isolated. This release makes the substitution permanent and adds a nonzero-input analytical gradient smoke gate without loosening existing full-model tolerances. No change to Flax reference, OR, teacher data, model architecture, search budgets or frozen data. Earlier MLX checkpoints must be retrained; existing JAX checkpoints remain supported if compatible. Do not reinstall dependencies.

Stop old native worker (Ctrl-C), stop Docker, then update in place:

```bash
cd ~/Desktop/github/global_vrp_sample_1
docker compose stop
archive="$HOME/Downloads/Global_Logistics_Scientific_Harness_v0.7.1.2_mlx_gelu_fix.zip"
stage="$(mktemp -d)"
unzip -q "$archive" -d "$stage" && rsync -av --exclude='.env' --exclude='.venv*' --exclude='artifacts/' --exclude='data/' --exclude='*-resolved.txt' "$stage/logistics_scientific_harness_v0.7.1.2/" "$PWD/"
.venv-mlx-graph/bin/python -u -m scripts.graph_mlx_smoke
```

Only after smoke passes:

```bash
unset JAX_PLATFORMS
GRAPH_BACKEND=mlx CHECKPOINT_DIR="$PWD/artifacts" bash scripts/start_native.sh
```

Separate terminal: `docker compose up --build -d`, then check `/fleet/neural/readiness` for version 0.7.1.2 and backend mlx-gpu. Section 00f: Controlled (10,000 evaluations, K=4, 30 steps), Train (2,000 steps), Smoke (1,000,000 evaluations, K=4), NA Validation (same). Seed 42. Select new Train Run ID. Download evidence after each. EU remains excluded. Mac GPU and Docker not available to the release build environment; rerun tests on Mac. Keep all previous data/evidence.
