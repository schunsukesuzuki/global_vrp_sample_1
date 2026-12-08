# v0.7.4 — Bayesian Algorithm Selection

Use the existing project and artifacts. Stop the native process with Ctrl+C, then:

```bash
cd ~/Desktop/github/global_vrp_sample_1
docker compose stop
archive="$HOME/Downloads/Global_Logistics_Scientific_Harness_v0.7.4_bayesian_algorithm_selection.zip"
stage="$(mktemp -d)"
unzip -q "$archive" -d "$stage" && rsync -av \
  --exclude='.env' --exclude='.venv*' --exclude='artifacts/' \
  --exclude='data/' --exclude='*-resolved.txt' \
  "$stage/logistics_scientific_harness_v0.7.4/" "$PWD/"
```

Preserve both checkpoints (8665bfd2212d and c5281da12633) and frozen NA dataset. No new dependencies. Optional regression smoke before start:

```bash
.venv-mlx-graph/bin/python -u -m scripts.graph_mlx_smoke
unset JAX_PLATFORMS
GRAPH_BACKEND=mlx CHECKPOINT_DIR="$PWD/artifacts" bash scripts/start_native.sh
```

In a second terminal, in project directory:

```bash
docker compose up --build -d
curl -s http://localhost:8000/fleet/neural/readiness | python3 -m json.tool
```

Confirm native version 0.7.4 / mlx-gpu / ready and frozen dataset ready. Open http://localhost:5173, 00f. Review dataset license (noncommercial). Use Evaluation count, B=1000000, seed=42, Top K=4, Training steps=2000 (unused), Trained model=c5281da12633 (parent imitation is automatic).

1. Selector Train — NA Train budget sweep. This is the only new fit. It evaluates 46 x 4 arms x 4 budgets, may take substantially longer than earlier training, and stores independent verification, posterior parameters and grouped diagnostics. Download evidence. Note its run ID.
2. Selector Smoke — 2 NA Validation. Reselect trained model and select the newly completed Selector Train ID. Same B, seed and K. Download evidence.
3. Selector NA Validation — 11 cases. Reselect both models and use same settings. Download evidence. Do not change B or seed without refitting the selector. No EU reads or NN retraining. If blocked, export evidence and inspect per-case errors, do not silently discard cases.

Each evaluation compares 7 policies of total B, not 7 arms at B in the adaptive policy. The recommendation for the adaptive policy is independently replayed and its allocation is saved before any validation search. Gate PASS is correctness only. See docs/selector_v074.md for model assumptions and limitations.
