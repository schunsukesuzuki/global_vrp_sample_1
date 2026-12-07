# Update v0.5 → v0.6 (do not replace project folder)

Preserve `.env`, `.venv*`, `artifacts/`, `data/`, `metal-resolved.txt`. In particular the v0.5 frozen manifest, profile d3d77eef5831 and run 598335b89638 must remain. Do not run `docker compose down -v` or trash the old project. Back up artifacts to a separate folder before upgrading; retain full fleet_cases, not just evidence ZIPs.

```bash
cd "$HOME/Desktop/github/global_vrp_sample_1"
find artifacts/dataset_profiles/d3d77eef5831/fleet_cases -name '*.json.gz' | wc -l
ls -lh artifacts/fleet_selections/frozen_dataset.json
ls -lh artifacts/fleet_runs/598335b89638/config.json
docker compose stop
archive="$HOME/Downloads/Global_Logistics_Scientific_Harness_v0.6_objective_b.zip"
stage="$(mktemp -d)"
unzip -q "$archive" -d "$stage" && rsync -av \
  --exclude='.env' --exclude='.venv*' --exclude='artifacts/' \
  --exclude='data/' --exclude='metal-resolved.txt' \
  "$stage/logistics_scientific_harness_v0.6/" ./
ls -lh artifacts/fleet_selections/frozen_dataset.json
docker compose up --build -d
curl -s http://localhost:8000/fleet/objective/readiness | python3 -m json.tool
```

Run 00d / Objective B: Controlled (5 cases), 5 seconds/arm/case, seed 42. All five candidate vectors must match the exhaustive oracle. Then run NA Validation (11 cases); optionally NA Development (57 cases including the one flagged training case). Do not change frozen manifest or run EU. Real-data license acknowledgement required. Download evidence ZIP after each run. No native worker, MLX, E2B, data download, or previous section rerun required.
