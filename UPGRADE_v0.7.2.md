# v0.7.2 — Counterfactual Rollout Learning

Preserve `.env`, `.venv*`, `artifacts/`, `data/`, and `*-resolved.txt`. Stop the native worker (Ctrl-C in its terminal), then stop Docker. Never delete the project. The existing v0.7.1.2 model `8665bfd2212d` and frozen manifest are needed for the new comparison. No dependency upgrades are required.

```bash
cd ~/Desktop/github/global_vrp_sample_1
docker compose stop
archive="$HOME/Downloads/Global_Logistics_Scientific_Harness_v0.7.2_counterfactual_rollout.zip"
stage="$(mktemp -d)"
unzip -q "$archive" -d "$stage" && rsync -av \
  --exclude='.env' --exclude='.venv*' --exclude='artifacts/' \
  --exclude='data/' --exclude='*-resolved.txt' \
  "$stage/logistics_scientific_harness_v0.7.2/" "$PWD/"
```

In the native terminal:

```bash
.venv-mlx-graph/bin/python -u -m scripts.graph_mlx_smoke
unset JAX_PLATFORMS
GRAPH_BACKEND=mlx CHECKPOINT_DIR="$PWD/artifacts" bash scripts/start_native.sh
```

In another terminal:

```bash
cd ~/Desktop/github/global_vrp_sample_1
docker compose up --build -d
curl -s http://localhost:8000/fleet/neural/readiness | python3 -m json.tool
```

Require version 0.7.2, backend mlx-gpu, dataset/worker ready. Open http://localhost:5173, section 00f. Use Evaluation count, seed 42, Top K 4. Accept public dataset terms for real cases. The model dropdown resets when scope changes; explicitly select the correct ID.

| Scope | Evaluation cap per arm | Training steps | Trained model |
|---|---:|---:|---|
| Rollout Controlled | 10000 | 30 | none |
| Rollout Train | ignored (teacher has fixed per-case cap) | 2000 | 8665bfd2212d (imitation parent) |
| Rollout Smoke | 1000000 | ignored | new Rollout Train ID |
| Rollout NA Validation | 1000000 | ignored | same Rollout Train ID |

Controlled tests five original exact oracles plus a distinct coverage-trap label/oracle gate. The trap verifies the label generator, not general model optimality. Train is from scratch with the same initialization seed and steps as the selected parent; it is not fine-tuning. Smoke and Validation automatically load the parent from the rollout model manifest and re-run it under the same OR kernel and budget. Keep all checkpoints. Download each evidence ZIP. Train can produce substantially fewer distinct pairs than historical imitation. Do not tune on the EU holdout; NA validation has already been examined, and results are exploratory.

Run `python -m pytest -q` in an environment with requirements installed for CPU regression tests. MLX/Flax-specific tests skip when dependencies or Metal are absent. Mac runtime, actual NN training and Docker build require local verification.
