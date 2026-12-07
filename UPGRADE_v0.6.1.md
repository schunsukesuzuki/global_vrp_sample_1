# v0.6.1 — Objective-aware Local Search

This is a core algorithm revision, not a schema or objective change. Do not remove the current project, `artifacts/`, `data/`, `.env`, `.venv*` or `metal-resolved.txt`.

```bash
cd ~/Desktop/github/global_vrp_sample_1
ls -lh artifacts/fleet_selections/frozen_dataset.json
find artifacts/dataset_profiles/d3d77eef5831/fleet_cases -name '*.json.gz' | wc -l
docker compose stop
archive="$HOME/Downloads/Global_Logistics_Scientific_Harness_v0.6.1_local_search.zip"
stage="$(mktemp -d)"
unzip -q "$archive" -d "$stage" && rsync -av --exclude='.env' --exclude='.venv*' --exclude='artifacts/' --exclude='data/' --exclude='metal-resolved.txt' "$stage/logistics_scientific_harness_v0.6.1/" "$HOME/Desktop/github/global_vrp_sample_1/" && docker compose up --build -d
```

Open http://localhost:5173. Use **00e / Objective-aware Local Search · v0.6.1** only. No JAX/MLX/E2B. `curl -s http://localhost:8000/fleet/local/readiness | python3 -m json.tool` checks frozen NA readiness. Keep the original v0.6 run directory `artifacts/objective_runs/258786fbcdf8/` for historical comparison (optional; missing recorded explicitly). Do not rerun profile/selection/freeze.

Suggested first runs (per arm and case):

1. Controlled: Fixed route evaluation cap 10,000; seed 42. Expect five exact oracle matches.
2. Regression pb-0188: Fixed wall-clock cap 5 seconds; seed 42. Compare both fresh arms and separately the historical v0.6 scores [265,16,287915] and [284,16,293379]. No guarantee of reaching either historical score.
3. Regression: Fixed route evaluation cap 1,000,000; seed 42; 180 s safety stop per arm, may be slow. Route trial counts are not directly comparable to v0.6 insertion trials.
4. Only after reviewing regression evidence, NA Validation with wall cap 5 s and seed 42; then NA Development if justified. Repeat with seeds 42,43,44 to study variation. Multiple seeds multiply the budget; do not run all settings blindly. EU remains reserved.

Download **local search evidence ZIP** after each run. Correctness gate does not mean statistical superiority. No automatic acceptance or modification of the frozen dataset.
