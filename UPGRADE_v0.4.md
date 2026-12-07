# v0.4 upgrade — Gate 0 (Problem Validity)

## Existing Mac installation

Stop any running experiment; stop the native worker with Ctrl+C in its terminal. From the project root run `docker compose down`. No need to delete images, volumes, datasets or artifacts. Do not rebuild the existing `.venv-metal`.

Download the v0.4 ZIP to Downloads. Run in a terminal:

```bash
archive="$HOME/Downloads/Global_Logistics_Scientific_Harness_v0.4_problem_validity.zip"
stage="$(mktemp -d)"
unzip -q "$archive" -d "$stage" && \
  test -f "$stage/logistics_scientific_harness_v0.4/compose.yaml" && \
  rsync -av --exclude='.env' --exclude='.venv*' --exclude='artifacts/' \
    --exclude='data/' --exclude='metal-resolved.txt' \
    "$stage/logistics_scientific_harness_v0.4/" "$HOME/Desktop/github/global_vrp_sample_1/"
cd "$HOME/Desktop/github/global_vrp_sample_1"
```

If `.env` is missing, copy `.env.example`, set a new unique `WORKER_TOKEN` and keep E2B disabled until authorized. Never reuse previously exposed keys. Do not run rsync with `--delete`.

```bash
docker compose up --build -d
```

Open http://localhost:5173 . Select **Gate 0 / Audit only** and run. No native worker, MLX or E2B is needed for this mode. An old v0.2/v0.3 dataset can be audited, but without the original cached gzip files its source will be SOURCE_UNVERIFIED and optimization will be blocked. Two previously observed cases are expected to fail the necessary conditions if the same data are present.

## Populate raw source cache and explicitly create a new cohort

Review the CC BY-NC 4.0 dataset terms and OSM attribution requirements before use (especially recruiting or employer use, which may require permission). If authorized, run on the Mac from the project root:

```bash
python3 -m scripts.import_routific --accept-noncommercial \
  --revision ab0f89e0b24c00d5888379c8bdf81e4626b3bf6c \
  --exclude-proven-infeasible
```

The pinned revision is the revision recorded in the user's v0.3 evidence. If unavailable, inspect the error; do not silently replace the source. Omit `--exclude-proven-infeasible` to inspect the original size-based cohort (subject to supported-source checks). The flag explicitly selects a **new** dataset, not a repair to old cases. It excludes only mathematical proof failures in addition to existing compatibility checks. A prior `dataset.json` is backed up by digest. Raw compressed files are cached by SHA256; every processed selection or exclusion is logged. If insufficient compatible cases are available, the importer fails and leaves the previous dataset untouched.

Refresh dataset in the UI. Select Gate 0 / Audit only again. If the original objective flag is true, the default blocks optimization: check the explicit acknowledgement only if a restricted all-visits-required/travel-only experiment is intended. It cannot bypass schema, raw-source or feasibility blockers. `PASS_NECESSARY_CHECKS` still does not prove a feasible route exists. A previously inspected or selection-filtered EU cohort is exploratory, not a fresh confirmatory holdout.

Only after Gate 0 passes, run OR-only first. To run EARLI subsequently, open another terminal and use:

```bash
cd "$HOME/Desktop/github/global_vrp_sample_1"
JAX_PLATFORMS=cpu bash scripts/start_native.sh
```

In a separate terminal confirm:

```bash
curl -s http://localhost:8100/health | python3 -m json.tool
docker compose exec api python -c 'import httpx; print(httpx.get("http://host.docker.internal:8100/health").json())'
```

Do not enable Metal for scientific calculations until its numerical gate passes. The v0.3 Mac environment showed input immutability failures. MLX/E2B remain optional and were not validated in this release.
