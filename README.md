# Global Logistics Scientific Harness v0.7.4 — Bayesian Algorithm Selection

Mac Studio 64GB / Apple Silicon. Docker Compose + JAX/Flax EARLI-inspired + PyVRP + closed-loop journal; optional MLX/E2B. No synthetic fallback, no automatic constraint relaxation. The legacy solver and NN are unchanged. Fleet-v2 has a separate constructive OR baseline and verifier.

## v0.7.4 — Bayesian problem-aware algorithm selection

See [UPGRADE_v0.7.4.md](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/UPGRADE_v0.7.4.md) and [docs/selector_v074.md](docs/selector_v074.md). Fit a CPU conjugate Bayesian model on 46 NA Train cases with four budget levels per arm. Compare adaptive allocation, equal four-arm allocation, equal NN-only allocation and four standalone arms at the same total cap. No NN retraining or EU evaluation.

## v0.7.3 — verified algorithm portfolio

See [UPGRADE_v0.7.3.md](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/UPGRADE_v0.7.3.md) and [docs/portfolio_v073.md](docs/portfolio_v073.md). Reuse both trained models, run four standalone and four shared-cap arms, independently verify and recommend a route plan. No retraining, new algorithm or EU evaluation.

## v0.7.2 — bounded counterfactual rollout preferences

See [UPGRADE_v0.7.2.md](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/UPGRADE_v0.7.2.md) and [docs/rollout_v072.md](docs/rollout_v072.md). Existing MLX GPU/JAX CPU graph architecture, objective, data and OR search remain unchanged. New Rollout scopes in 00f compare a freshly trained rollout-label model with the saved v0.7.1.2 imitation model and shared OR controls. No full-horizon value guarantee or policy-gradient RL.

## v0.7.1.2 — verified GELU gradient fix

See [UPGRADE_v0.7.1.2.md](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/UPGRADE_v0.7.1.2.md). Native MLX GELU replaces custom expression; full parity with the temporary substitution passed in user-provided Mac log. Re-run permanent release smoke. No dependency changes; retrain MLX checkpoints.

## v0.7.1.1 — historical MLX GPU / JAX CPU

See [UPGRADE_v0.7.1.1.md](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/UPGRADE_v0.7.1.1.md). Separate MLX environment, JAX CPU shared-weight reference and parity test, no JAX MPS. Same graph architecture, teacher protocol, OR and frozen dataset. MLX numerical verification requires the Mac.

## v0.7.1 — historical Metal-first dynamic graph ranking

See [UPGRADE_v0.7.1.md](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/UPGRADE_v0.7.1.md) and [docs/graph_metal_v071.md](docs/graph_metal_v071.md). MPS was the default in this historical release; superseded after runtime errors. Run numerical preflight before training. Historical v0.7 instructions below are retained for provenance only.

## v0.7 — historical learned vehicle candidate ranking

See [UPGRADE_v0.7.md](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/UPGRADE_v0.7.md) and [docs/neural_search.md](docs/neural_search.md). Section 00f uses the existing native JAX CPU worker and frozen Fleet-v2 dataset. Fit a sparse-summary Flax dual encoder using verified v0.4.3 NA Train assignments, then compare unrestricted, heuristic Top-K and neural Top-K under a shared cached-capacity insertion kernel; add the v0.6 classical arm for wall-clock comparisons. No RL, learned local search, dense graph attention, or EU case evaluation in this iteration. Native Flax/Optax/Orbax runtime and real-data performance require Mac verification.

## v0.6.1 — core OR search improvement

See [UPGRADE_v0.6.1.md](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/UPGRADE_v0.6.1.md) and [docs/local_search.md](docs/local_search.md). Use section 00e for controlled oracles, pb-0188 regression, counted-route and wall-clock paired comparison, multiple seeds, and monotone incumbent traces. The frozen NA cohort and Objective B are unchanged; EU is not used. Real-data performance pending.

## v0.6 — conditional lexicographic objective

See [UPGRADE_v0.6.md](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/UPGRADE_v0.6.md) and [docs/objective_b.md](docs/objective_b.md). Section 00d runs five synthetic oracle cases, then paired comparisons on frozen NA validation or NA development. Reuses the exact v0.5 manifest and source OR evidence. No EU routes are accessed. The old OR code remains byte-identical for provenance checks. No NN retraining, PyVRP change or global-optimality claim. Actual real-data run is pending on the Mac.

## v0.5 — selection and freeze

**[UPGRADE_v0.5.md](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/UPGRADE_v0.5.md)** and **[docs/fleet_selection.md](docs/fleet_selection.md)**. Reuse the v0.4.2 profile and run the unchanged OR baseline on all 84 candidates at 5 seconds/case, seed 42 (reuse a qualifying completed local run). The fixed metadata assignment is NA train 46 / NA validation 11 / EU exploratory holdout 27 before technical exclusions. Section 00c audits all OR evidence with independent replay and freezes one manifest only after human approval. No selection by achieved coverage, travel, or runtime. No NN, Objective B, PyVRP, legacy importer or fleet OR changes. EU is exposed and is not a blind test set. Historical release description: all-case OR and selection were subsequently completed on the Mac. The 8-case smoke run 9e8bdee979a3 is recorded retrospectively.

## v0.4.3 — verified heterogeneous OR baseline

**[UPGRADE_v0.4.3.md](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/UPGRADE_v0.4.3.md)** and **[docs/fleet_or.md](docs/fleet_or.md)**. Reuse saved profile `d3d77eef5831` with the 84 audited candidates (NA 57 / EU 27). No full re-download if files remain. New UI section `00b / Heterogeneous OR baseline` with separate readiness from legacy data, 8-case smoke or all 84, independent replay and persistent evidence. The CPU baseline is a bounded multi-start insertion heuristic, not PyVRP or an exact solver; provisional coverage then travel only. No NN/Objective B final implementation or holdout selection. The supplied smoke run reports 8/8 independently verified nonempty solutions (5 all served); all 84 not yet evaluated in supplied evidence.

## v0.4.2 — fleet-v2 representation audit

**[UPGRADE_v0.4.2.md](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/UPGRADE_v0.4.2.md)** and **[docs/fleet_schema.md](docs/fleet_schema.md)**. Full pinned-manifest re-profile with an independent roundtrip audit. Per-vehicle endpoints, capacity dimensions, shifts, visit demands, windows, precedence and original asymmetric matrix are preserved, including cases beyond 200 stops. The uploaded v0.4.1 profile `08978dad1ae5` is the fixed comparison baseline, paired by revision and raw gzip SHA256. No OR/NN implementation changes, no selected data split, no objective B implementation. Fleet-v2 artifacts were not solver inputs in v0.4.2. They are inputs to the separate v0.4.3 baseline, not the legacy solver. Report ZIP excludes potentially large case gzip files; they remain in the host artifacts directory. Actual 264-case re-profile must run on the Mac.

## v0.4.1 — profile before selecting datasets

**[UPGRADE_v0.4.1.md](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/UPGRADE_v0.4.1.md)**: preserve existing datasets, artifacts, `.env` and `.venv-metal`. Start Compose; choose **00 / Dataset profiling** and run a full pinned-manifest inventory after reviewing the license. No native worker required. Raw and converted constraint distribution, mathematical bounds, objective B draft and candidate pools are saved and reviewable. No dataset or solver change. See **[docs/dataset_profiling.md](docs/dataset_profiling.md)**. Actual full source inventory has not been run during release creation; test fixtures only.

## 1. v0.4 inherited Gate 0 / audit

See **[UPGRADE_v0.4.md](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/UPGRADE_v0.4.md)** for copy/paste commands that preserve `.env`, `.venv-metal`, real data, and `artifacts/`. Use the new **Gate 0 / Audit only** mode before launching the native worker. Review the objective warning, mathematical bounds, raw-source checks, dataset profiles and split checks. If any blocker is present, no OR, JAX, LLM or E2B execution occurs. Audit-only results can be exported and reviewed in the journal. The Run button can also record a missing dataset failure.

## 2. Real data and new source cache

Source: https://github.com/routific/route-quality-benchmark/tree/main/datasets/public-benchmark (Routific customer-derived, geomasked coordinates and modeled OSRM travel seconds, not GPS actuals). License CC BY-NC 4.0; OSM attribution under ODbL. Confirm the terms for your intended use, including recruitment/employer demonstration and any external processing. No original data are bundled. Prior normalized data alone cannot verify source conversion. Reimport using the v0.4 importer to cache raw gzip files. A new cohort may explicitly exclude mathematically proven infeasible cases:

```bash
python3 -m scripts.import_routific --accept-noncommercial \
  --revision ab0f89e0b24c00d5888379c8bdf81e4626b3bf6c \
  --exclude-proven-infeasible
```

Defaults remain 2 NA train / 2 NA validation / 2 geographic Europe holdout. The revision is pinned to the previous evidence. Selection by size/compatibility is not representative; full dataset-selection redesign is deferred. Original fleet-minimization is **not** reproduced. Acknowledge travel-only objective explicitly in the UI if appropriate; no override of mathematical or source blockers. Necessary conditions do not prove feasibility. No holdout optimization feedback is sent to the proposal loop, but already-inspected EU cases are exploratory. See **[docs/problem_validity.md](docs/problem_validity.md)** for the proof assumptions, statuses and artifact descriptions.

## 3. Native JAX worker (CPU default, Metal experimental)

Reuse your existing `.venv-metal` in the same project path. CPU has passed your previous smoke and integration run; your macOS 14.5 / jax-metallib 0.9.4.5 / JAX 0.9.2 exhibited an input-immutability failure on Metal. v0.2 retains jax-metallib as an optional backend but defaults to CPU. Do not enable MPS unless its full numerical gate passes in your environment. Fresh installation only: `bash scripts/native_setup.sh` (requires uv, may build jax-metallib). Existing env:

```bash
JAX_PLATFORMS=cpu .venv-metal/bin/python -m scripts.metal_smoke
JAX_PLATFORMS=cpu bash scripts/start_native.sh
```

Separate terminal: `curl -s http://localhost:8100/health | python3 -m json.tool`. In UI select `Real data / EARLI-inspired (CPU or Metal)`. The worker now receives only the actual NA training split via `/train` (new API; restart old worker!). EU is independently evaluated for EARLI even when not selected. EU results are not fed back into the proposal loop during that run. Inspecting EU and rerunning repeatedly undermines holdout independence. Learning is limited by the number of real training cases and episode budget. Original EARLI population GA is not reproduced: only the best feasible learned warm start goes to PyVRP ILS.

Optional experimental GPU validation: `JAX_PLATFORMS=mps .venv-metal/bin/python -m scripts.metal_smoke`; failure means do not use MPS. Native worker binds 0.0.0.0 to permit Docker connection; protect with firewall and strong unique WORKER_TOKEN.

## 4. Optional MLX/E2B (after real-data OR/EARLI validation)

Only if dataset terms permit your processing, explicitly set `ALLOW_PUBLIC_E2B=1`, `ALLOW_ROUTIFIC_E2B=1`, and a new `E2B_API_KEY` in `.env` (no spaces around `=`). Agent execution is cloud-based; the dataset can leave your Mac. Leave these flags disabled otherwise. Do not use private business data. LLM/VLM model identifiers are configurable.

```bash
uv venv --python 3.12 .venv-mlx
uv pip install --python .venv-mlx/bin/python mlx-openai-server
# separate terminals
bash scripts/start_mlx.sh llm
bash scripts/start_mlx.sh vlm
# after .env changes
docker compose up -d --build --force-recreate
```

Check /v1/models on localhost ports 8081/8082; match actual served model IDs. In UI choose Agent, budget 60–120 sec and 1–2 iterations. The agent changes only the initializer, not the frozen evaluator. E2B startup time counts toward optimization budget. MLX and E2B are unchanged integration paths from v0.1 except the new dataset permission flag, and remain unverified here.

## 5. Closed-loop development journal (new in v0.3)

The **05 / Closed-loop development journal** section is visible even before you start an experiment. Startup imports the two supplied v0.1/v0.2 evidence summaries once, and backfills any other completed local runs from existing status.json files. Imported events are labelled `retrospective_import` and do not pretend that an original hypothesis was observed. Original ZIPs remain separate; the imported summary contains hashes, not copies of raw data or checkpoints.

- SQLite: `artifacts/development_history.sqlite3`, with WAL sidecars while running. The Compose bind mount preserves the database across container rebuilds. Each event is committed separately; no update/delete API. This is an application-level append-only log, not a cryptographically tamper-proof or authenticated audit system.
- Version fingerprint and run config, protocol and dataset hashes, hypothesis, candidate and source diff hashes, per-case metrics/errors, deterministic gate, model proposal/review (Agent only), incumbent before/after, improvement vs same-run OR baseline, next direction, failure and interruption. A separate `loop_summary.json` is saved for each finished iteration. A restart marks unfinished runs interrupted instead of silently resuming.
- Human review: click **Review direction** on a version or loop decision, enter reviewer, verdict, rationale and optional next hypothesis. The review is a new event referencing the original event ID. It cannot alter the scientific decision. Click **Use hypothesis in next run** to populate a new run plan and parent run ID. The human hypothesis is recorded, not automatically applied as a code or Agent command; the operator must select appropriate settings or make a version change.
- Agent Mode: the next proposal receives previous NA results, the previous candidate, current incumbent, deterministic advice and the previous model's advisory review. All prompts/responses and invalid proposals are logged. EU outcomes are not provided as selection feedback. Fixed Demo/EARLI comparisons are not model-driven iterations.
- Exports: download full history `.md` / `.jsonl` in the UI or `curl -s 'http://localhost:8000/journal/export?format=md' -o development_history.md`. Each run's evidence ZIP includes its own history. Keep `artifacts/` on upgrades; use SQLite backup or stop the API before copying the database. Keep exports separately when sharing; logs may include generated code and model responses. Do not publish them without reviewing contents/license.
- v0.4 changes the importer/audit and preflight orchestration, not the solver, RL policy, objective or acceptance thresholds. Repeated EU cases are exploratory, not an independent confirmatory holdout. No objective improvement across different datasets can be inferred.
- Maintain `app/journal.py` VERSION and release purpose/change list for future version bumps; preserve existing artifacts and seed keys. See `docs/closed_loop_journal.md`.

## 6. Evidence, limitations, tests

Per-run evidence: dataset_manifest.json, training_inputs.json, validation_inputs.json, holdout_inputs.json, references.json, training.json, checkpoint/, each iteration's algorithm/diff/results/decision, independent EARLI EU results, spatial/VLM reports, AIOps. UI maps are coordinate-based schematics, not road geometry; no pretrained geospatial foundation model yet. Reference is exact for tiny cases or longer-budget heuristic, never a measured actual route. Fixed constraints gate; final selected vs baseline and separately EARLI on Europe. AWS/GCP delivery design remains in docs/aws.md and docs/gcp.md; not deployed.

`docker compose run --rm api python -m pytest -q tests`.

This generation environment could not fetch the real source files (network restriction), run Docker, or run PyVRP/JAX/MLX/E2B on your Mac. Converter tests use explicit fabricated schema fixtures; no real-data performance is claimed. Source schema/manifest/license were verified against the official public repository, but actual import success and compatible case counts must be confirmed on your Mac. See docs/validation.md and docs/real_data.md.
