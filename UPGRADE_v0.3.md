# Existing Mac Studio environment: upgrade to v0.3

1. Stop the native worker with Ctrl+C in its terminal. In the existing project run `docker compose down`.
2. Use the following commands with the ZIP downloaded into Downloads. The temp directory avoids depending on Finder's extraction folder name.

```bash
cd ~/Desktop/github/global_vrp_sample_1
archive="$HOME/Downloads/Global_Logistics_Scientific_Harness_v0.3_closed_loop.zip"
stage="$(mktemp -d)"
unzip -q "$archive" -d "$stage"
rsync -av --exclude='.env' --exclude='.venv*' --exclude='artifacts/' --exclude='data/' --exclude='metal-resolved.txt' "$stage/logistics_scientific_harness_v0.3/" ./
```

If the ZIP is stored elsewhere, change `archive` to its actual path. Do not use `--delete`. Verify `app/journal.py` exists. Preserve all existing `artifacts/` and `data/real/dataset.json`.

3. Start `docker compose up --build`. Open http://localhost:5173, refresh the browser and scroll to section 05. Past version entries appear even without a new run.
4. Start the existing CPU native worker in another terminal:

```bash
cd ~/Desktop/github/global_vrp_sample_1
JAX_PLATFORMS=cpu bash scripts/start_native.sh
```

Do not rerun native_setup.sh for this upgrade. No new data download is required if v0.2 data already exists. No new API key required for Demo/EARLI. Agent requires separately configured MLX/E2B and permission for external data processing.
