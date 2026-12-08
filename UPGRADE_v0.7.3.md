# v0.7.3 — Verified Algorithm Portfolio

Stop native worker with Ctrl-C first. Preserve existing model runs `8665bfd2212d` (imitation), `c5281da12633` (rollout), frozen dataset, journal and environment. No new dependencies or training.

```bash
cd ~/Desktop/github/global_vrp_sample_1
docker compose stop
archive="$HOME/Downloads/Global_Logistics_Scientific_Harness_v0.7.3_algorithm_portfolio.zip"
stage="$(mktemp -d)"
unzip -q "$archive" -d "$stage" && rsync -av \
  --exclude='.env' --exclude='.venv*' --exclude='artifacts/' \
  --exclude='data/' --exclude='*-resolved.txt' \
  "$stage/logistics_scientific_harness_v0.7.3/" "$PWD/"
```

Native terminal:

```bash
.venv-mlx-graph/bin/python -u -m scripts.graph_mlx_smoke
unset JAX_PLATFORMS
GRAPH_BACKEND=mlx CHECKPOINT_DIR="$PWD/artifacts" bash scripts/start_native.sh
```

Another terminal:

```bash
cd ~/Desktop/github/global_vrp_sample_1
docker compose up --build -d
curl -s http://localhost:8000/fleet/neural/readiness | python3 -m json.tool
```

Confirm worker version 0.7.3, mlx-gpu, dataset/worker ready. Open http://localhost:5173, section 00f. Choose Portfolio Smoke first, then Portfolio NA Validation. Evaluation count, B=1000000, Seed=42, Top K=4, steps=2000 (ignored for evaluation), Trained model=`c5281da12633` (reselect after changing scope). Review and accept public data license for allowed use. Download each neural evidence ZIP. No EU, Train or Rollout Train needed. Portfolio runs both full and shared comparisons, maximum 5B route replays per case across the experiment. Safety timeout is still 30 minutes per arm; timeout results are provisional and excluded from complete scientific comparison.
