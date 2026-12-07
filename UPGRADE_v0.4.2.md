# Upgrade v0.4.1 → v0.4.2

Stop any active run/profile first. Keep `.env`, `.venv-metal`, `data/`, and `artifacts/`. JAX/MLX/E2B are not needed for this stage. Stop native worker only if desired.

```bash
cd ~/Desktop/github/global_vrp_sample_1
docker compose down
archive="$HOME/Downloads/Global_Logistics_Scientific_Harness_v0.4.2_heterogeneous_fleet.zip"
stage="$(mktemp -d)"
unzip -q "$archive" -d "$stage" && \
rsync -av --exclude='.env' --exclude='.venv*' --exclude='artifacts/' \
  --exclude='data/' --exclude='metal-resolved.txt' \
  "$stage/logistics_scientific_harness_v0.4.2/" \
  "$HOME/Desktop/github/global_vrp_sample_1/"
```

After rsync succeeds:

```bash
cd ~/Desktop/github/global_vrp_sample_1
docker compose up --build -d
```

Open http://localhost:5173, check that **00 / Dataset profiling · v0.4.2** appears. Review the CC BY-NC 4.0 / ODbL terms and proceed only if your use is authorized. Leave the Git revision unchanged (`ab0f89e0b24c00d5888379c8bdf81e4626b3bf6c`) to compare with the uploaded v0.4.1 profile. Select **Run full dataset profile**. Do not run the optimization experiment for this validation. No changes to active dataset or Python native environment are needed.

Full dataset is fetched again because v0.4.1 profile evidence did not contain the original matrices. This is sequential, and saves one compressed fleet-v2 case per preserved row. No fixed storage/time estimate without actual data. Check `df -h .` before starting. If an interrupted profile is retained, do not delete its evidence unless you explicitly decide it is no longer required.

When complete, download **Download profile evidence ZIP** and inspect `fleet_schema_report.json`, `version_comparison.json`, `schema_audit.jsonl`, and `development_journal.jsonl`. The report ZIP intentionally excludes the large `fleet_cases/` directory; compressed normalized inputs remain in `artifacts/dataset_profiles/<profile_id>/fleet_cases/`. The audit records their SHA256 and file sizes. Existing profiles are unchanged and may still be viewed. Old candidate pools are labelled legacy; future B model candidates are separate and NOT solver-ready.
