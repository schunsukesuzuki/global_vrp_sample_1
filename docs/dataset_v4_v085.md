# v0.8.5 Stage A.2b — derived task adapter and reviewed Dataset v4 freeze

Status: completed; local review, qualification and human freeze audited. Existing v1/v3 and the reviewed A.2a inventory are pinned by file SHA256. The old source audit is reconstructed and compared to the digest recorded in frozen v3. Historical geographic Fleet-v2 validation, graph encoder, native rankers, measurements and folds remain unchanged.

## Derived task, not the original ORTEC benchmark

The original static ORTEC task requires all customers served and minimizes driving duration. Its official validator does not enforce the VEHICLES header as a hard route limit. For the current response-learning experiment, explicitly define a distinct task: k available identical vehicles (header value), one closed depot route per used vehicle, preserved integer directed travel seconds, demands, service durations, capacity, customer service-start windows and depot departure/return window. Allow unserved visits; objective is lexicographic unserved count then travel duration. Vehicle count is measured, not minimized. No claim of original benchmark quality. Node IDs remain source one-based; solver visit index j maps to source node ID j+2. Planar x/y is retained in original units, never relabeled geographic degrees.

The adapter checks every mapped field against original parsed arrays. The planar graph input uses the same 12 features, 128-node cap and eight-neighbor directed adjacency as v081, with x/y ordering instead of latitude/longitude. The existing scalar feature transform is reused. The generic geographic validator deliberately rejects this separate schema; only the already validated adapter calls the low-level constructive OR routine. Qualification uses independent source-array replay plus generic objective evaluator/route replay; both must agree.

## Dependence review and pre-outcome split

Reproduce the A.2a audit, including pinned blobs; re-audit all 264 historical source records, including excluded cases, and record actual preserved/unassessable counts. Compare equal-size travel matrices via aligned SHA256, sorted edge-value SHA256, and 101 rank quantiles. The near screen is normalized L1 distance <= 0.01, computed as twice the sum of absolute differences divided by the sum of both vectors. It is a prospective conservative heuristic, not duplicate proof. Different-size, partial, geomasked, or reordered near variants may evade detection. Reserved files are not read. Combine within-source links from A.2a with additional matrix links; quarantine every external connected component touching known reserved records or any screened old-source match. Also quarantine components matching an unassessable old case by stop count (all if count unknown). Retain semantic aliases in the plan but admit only the lexicographically first equivalent case per group. Assign approximately 20% of eligible groups to external evaluation by fixed SHA ranking (seed 42), before solver outcomes. Preserve old v3 folds and roles, and construct nested v3 baseline / half external training groups / all external training groups per fold. Actual sample counts require the local review. Source, regime and size are confounded; not a blind test or proof of independent customers.

## First gate — run regression and review only

```bash
git switch main
git pull --ff-only origin main
docker compose build api
docker compose run --rm api python -m pytest -q \
  tests/test_dataset_v084.py tests/test_v3_sweep_v084.py \
  tests/test_operator_scaling_v084.py tests/test_regime_residual_v085.py \
  tests/test_loss_film_v085.py tests/test_ortec_inventory_v085.py \
  tests/test_ortec_dataset_v085.py

docker compose run --rm api python -m app.ortec_dataset_v085 review \
  --source artifacts/external_sources/ortec2022 \
  --inventory artifacts/external_inventory_v085/run01.json \
  --profile artifacts/dataset_profiles/d3d77eef5831 \
  --v1 artifacts/fleet_selections/frozen_dataset.json \
  --v3 artifacts/fleet_selections/frozen_dataset_v3.json \
  --output artifacts/dataset_v4_v085/review01.json
```

18 synthetic regression cases added; execution pending. Review rechecks input pins and original source, computes transform digests, link evidence and deterministic split. No OR solves, training or freeze. Inspect the plan, quarantine/alias counts, cross-source links, and group disjointness. Return the review JSON (or ZIP containing it) and printed SHA256 for review. Use new output paths for retries. No raw source files uploaded or committed.

## Subsequent gate — qualification (after review approval)

Use the same five input arguments as the review command with subcommand qualify, plus:

```text
--review artifacts/dataset_v4_v085/review01.json
--expected-sha REVIEWED_REVIEW_SHA256
--output artifacts/dataset_v4_v085/qualification01
```

Replace the SHA placeholder with the reviewed file digest. Qualification recomputes the review and runs constructive OR at 5-second nominal cap and seed 42 for every proposed train/evaluation case. It stores solution, score, result and proposal locally. This is compatibility/constraint evidence, not matched response measurements. An empty feasible partial-coverage route set or any invalid/blocked case prevents automatic admission; no silent exclusion. Verify the entire proposal before freeze.

## Final gate — explicit human approval

Use subcommand freeze, the same five source inputs, the review path and expected SHA above, and:

```text
--evidence artifacts/dataset_v4_v085/qualification01
--proposal-sha REVIEWED_PROPOSAL_SHA256
--reviewer HUMAN_REVIEWER
--rationale EXPLICIT_APPROVAL_RATIONALE
```

Replace placeholders; quote rationale if it contains spaces. Freeze rechecks input/implementation digests, proposal and every saved route hash, and independently replays all routes again. Exclusive creation of frozen_dataset_v4.json beside v3, no overwrite. No automatic freeze from review or qualification. The native ranker has not been qualified on this planar schema; A.2c must implement and verify that integration before any matched four-arm/four-budget sweep. A.2d matched weighted-Huber controls and scaling remain prospective. CC BY-NC 4.0 data: noncommercial local research only.

## Completed local execution and independent archive audit

69 tests passed in 0.36 s. Review selected 199 external train and 49 external evaluation cases (194/48 groups). All 248 verified; frozen Dataset v4 file SHA256 `3d10871a571bbeb3926a1749dd6844e07e4d2e8255eb40ab2015e030b8873dca`. See [audit](../logs/v0.8.5.md) and [aggregate manifest](../dataset_v4_manifest_v085.json). Do not rerun freeze on the existing file. A.2c native qualification/sweep pending. Qualification does not establish native compatibility.

A.2c implementation is available in [native sweep protocol](ortec_sweep_v085.md). Local qualification is required before measurement.
