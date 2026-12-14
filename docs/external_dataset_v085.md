# v0.8.5 Stage A.2 — External measured dataset expansion

## A.2a — pinned external inventory (completed, reviewed inventory only)

Source: [ORTEC EURO meets NeurIPS 2022 quickstart](https://github.com/ortec/euro-neurips-vrp-2022-quickstart/tree/77a1a24e6b30baf3aab8931c020302c3975ca77e), revision `77a1a24e6b30baf3aab8931c020302c3975ca77e`. [Competition description](https://ortec.github.io/euro-neurips-vrp-2022/), [official validation code](https://github.com/ortec/euro-neurips-vrp-2022-quickstart/blob/77a1a24e6b30baf3aab8931c020302c3975ca77e/tools.py), [data license](https://github.com/ortec/euro-neurips-vrp-2022-quickstart/blob/77a1a24e6b30baf3aab8931c020302c3975ca77e/instances/LICENSE). Data CC BY-NC 4.0; code MIT separately. Use only for permitted noncommercial research; keep source data and derived case/route/model artifacts local. Public 250 instance files (139,425,387 bytes); reserved 100 final, 10 qualification and 1 test file entry (may overlap). The metadata manifest pins every instance blob and license by Git blob SHA-1 and size. No reserved file content, solutions, or configs are read by this audit.

The source contains integer planar/anonymized coordinates, explicit asymmetric road travel duration in seconds, positive demand, service duration, time windows, depot, capacity and VEHICLES header. Do not assume coordinates are geodetic. Official static validator checks all customers, capacity and service-start/depot-return windows, minimizes driving duration, but does not check route count. The header vehicle count must not be silently treated as hard original fleet limit; if adopted as a fixed-fleet experiment it is a declared derived task, not original benchmark parity. Existing v3 solver permits partial coverage. Review coordinate sampling, fleet cap and objective contract before adapting. No fake coordinates or loss of source constraints.

Read-only parser checks exact pinned files, header/section schema, indices, matrix shape/domain, capacity/demand and windows; outputs aggregate diagnostics, raw and semantic SHA256, source-id and index-aligned/coordinate-permutation screening groups. Any source hash drift aborts; parser failures retained. Reserved group IDs and identical blobs screened. Cross-source duplicate review against all 258 admitted v3 cases and excluded source where relevant remains pending. No cohort admission or assignment, no solver execution. A.2a output is a review artifact, not a frozen dataset. The current v3 stays unchanged.

### Local execution (Mac Studio)

```bash
git switch main
git pull --ff-only origin main
docker compose build api
docker compose run --rm api python -m pytest -q tests/test_ortec_inventory_v085.py

mkdir -p artifacts/external_sources
git clone --no-checkout https://github.com/ortec/euro-neurips-vrp-2022-quickstart.git artifacts/external_sources/ortec2022
git -C artifacts/external_sources/ortec2022 checkout --detach 77a1a24e6b30baf3aab8931c020302c3975ca77e
git -C artifacts/external_sources/ortec2022 rev-parse HEAD

docker compose run --rm api python -m app.ortec_inventory_v085 \
  --source artifacts/external_sources/ortec2022 \
  --output artifacts/external_inventory_v085/run01.json
```

Clone only if destination absent; if already present verify revision and file pins rather than overwrite. Output must not exist. Inspect counts and blocked records, upload only the local audit report ZIP for review. No source data to commit. Local regression completed: 51 passed in 0.31 s. All 250 parsed; 1 reserved test blob match excluded, 249 review candidates / 243 provisional screened groups. See [audit log](../logs/v0.8.5.md) and [aggregate manifest](../external_inventory_manifest_v085.json). No new cohort admitted; A.2b is the next gate.

## Subsequent gates (prospective)

A.2b: review source semantics; source-preserving adapter with explicit planar-coordinate handling, separate exact vs derived fixed-fleet contract, compare against old data, screen duplicate groups; preassign train/evaluation before solving. Review any links with existing held groups, never reassign old v3 roles. Preserve source IDs/matrix/constraints; validate independent OR routes. No new case admitted until reviewed freeze. A.2c: pin measured source, 4 arms x 4 budgets, historical rankers and seed/cap; qualification for new adapter, then native sweep with evidence and replay. A.2d: compare nested additions at fixed P/Q baseline, R/S/T/U and **matched random weighted-Huber residual** (same residual objective/readout, step 0) and **graph-free weighted-Huber** (regime scalar residual correction with declared basis). Retain Stage A.1 checkpoint protocol; no tuning on held outcomes; reserve external evaluation and preserve old folds; multiple seeds prospective. Target train sizes 300/500/1000 contingent on eligible independent groups and further sources; ORTEC alone cannot reach 500 (183+250=433 even before exclusions/holdout). Report count and regime/source composition separately; size and source confounding acknowledged. No Bayesian or allocation claims until B/C/D.

A.2b implementation is now available: [Dataset v4 review and qualification protocol](dataset_v4_v085.md). Run regression and review first; do not freeze before reviewed qualification.

A.2b completed: Dataset v4 frozen and archive audited; 248 external cases admitted, 382 combined train cases / 373 screened groups. See [aggregate manifest](../dataset_v4_manifest_v085.json). Next A.2c native ranker qualification and matched measured responses.
