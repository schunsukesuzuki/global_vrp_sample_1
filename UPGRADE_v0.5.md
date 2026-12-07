# v0.5 update — preserve local evidence

Do NOT replace the project folder. Reuse the restored `artifacts/dataset_profiles/d3d77eef5831/fleet_cases/` (263 files) and all existing journal / fleet runs. No full re-profiling or legacy import. Stop native worker if running; it is not needed.

```bash
cd "$HOME/Desktop/github/global_vrp_sample_1"
find artifacts/dataset_profiles/d3d77eef5831/fleet_cases -name '*.json.gz' | wc -l
# Must report 263 in the original restored profile.
docker compose stop
archive="$HOME/Downloads/Global_Logistics_Scientific_Harness_v0.5_dataset_selection.zip"
stage="$(mktemp -d)"
unzip -q "$archive" -d "$stage" && \
rsync -av --exclude='.env' --exclude='.venv*' --exclude='artifacts/' --exclude='data/' --exclude='metal-resolved.txt' \
  "$stage/logistics_scientific_harness_v0.5/" ./
find artifacts/dataset_profiles/d3d77eef5831/fleet_cases -name '*.json.gz' | wc -l
docker compose up --build -d
curl -s http://localhost:8000/fleet/readiness | python3 -m json.tool
```

Use `http://localhost:5173` and hard reload if needed. In 00b choose All · 84 candidates / 5 sec / seed 42, accept license after checking permitted use, run if a qualifying complete run is not already stored. No JAX/MLX/E2B. After completion, use 00c → Refresh selection sources → select run → Audit and propose dataset. Review exclusions/blockers. If gate passes, enter reviewer and rationale, acknowledge exploratory EU, then Freeze dataset manifest. Download selection evidence ZIP. For analysis share the ZIP, not `.env` or credentials. Save complete `artifacts/` separately if moving the app; the ZIP is evidence only.

If blocked, inspect exact case reason. Do not drop a difficult case, alter an input or silently change splits. The smoke ZIP is not sufficient to complete the audit. The actual 84-case OR run and freeze have not been performed during release creation.
