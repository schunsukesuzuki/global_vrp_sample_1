# v0.4.3 upgrade — Heterogeneous OR baseline

Keep the previous local `artifacts/dataset_profiles/d3d77eef5831/fleet_cases/` directory: it contains the 560 MB of actual normalized case files omitted from the profile evidence ZIP. The new release contains only the candidate metadata/hashes and code, not the original data. No synthetic fallback.

```bash
cd ~/Desktop/github/global_vrp_sample_1
docker compose down
archive="$HOME/Downloads/Global_Logistics_Scientific_Harness_v0.4.3_fleet_or.zip"
stage="$(mktemp -d)"
unzip -q "$archive" -d "$stage" && rsync -av \
  --exclude='.env' --exclude='.venv*' --exclude='artifacts/' \
  --exclude='data/' --exclude='metal-resolved.txt' \
  "$stage/logistics_scientific_harness_v0.4.3/" \
  "$HOME/Desktop/github/global_vrp_sample_1/"
docker compose up --build -d
```

Open http://localhost:5173. Verify **00b / Heterogeneous OR baseline · v0.4.3**. If a stale frontend appears, reload the page. Do not delete `artifacts` or `data`.

1. Refresh Fleet-v2 readiness. Choose `d3d77eef5831` (84/84 files), if present. If the directory is missing, run the full pinned profile from 00 after reviewing the license, then refresh. No need to rerun the profiler when existing files are present.
2. Review the data license (including intended use such as recruitment demonstrations) and accept only if permitted. No cloud/agent calls occur.
3. Run `Smoke · 8 cases (region × size)` with 5 algorithm seconds per case and seed 42. Inspect coverage, verifier results and measured runtime. Then run `All · 84 candidates` with the same settings if appropriate. Every planned case, including unsupported, failed or timed-out cases, is recorded.
4. Download `Fleet OR evidence ZIP` and inspect `summary.json`, `case_results.jsonl` and the individual solution/verification files. No large input matrices are included; reproduce using the locally saved profile and recorded hashes.

Legacy Dataset Readiness is unrelated. Do not import a legacy dataset just to remove its warning. No JAX worker, MLX or E2B required.

The budget is a cooperative algorithm deadline; input hash/schema checks and independent replay are separately measured. An overrun is recorded, not hidden. No optimizer optimality proof or guarantee of useful coverage. This is an exploratory protocol, not a final holdout or trained model. See docs/fleet_or.md.
