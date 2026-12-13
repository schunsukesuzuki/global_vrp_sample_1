# v0.7.9 — Dataset reassessment and expansion audit

## Research contract

Reassess all 264 cases of the original pinned Routific source, retaining the frozen 84-case cohort and its 46/11/27 partition. Determine which exclusions reflect the existing contract and which require explicit changes. This audit uses no solver outcomes for selection, performs no search or training, and neither writes nor replaces a frozen dataset. All cases were previously inventoried; no independent test-set claim.

## Inputs and checks

Use the existing complete v0.4.2 Fleet-v2 profile (historical ID d3d77eef5831), or a complete reprofile of the exact pinned source revision. The CLI checks profile completeness, manifest digest, raw hashes against the committed 264-row baseline, normalized compressed artifact hashes and source canonical hashes, and the old frozen manifest digest and partitions. Existing old-cohort source hashes must match. This is a local integrity audit, not upstream authentication. Preserve all schema-invalid cases in the inventory. OR adapter support is only a static check, not proof of successful search or neural compatibility.

The report distinguishes old included cases, exact/name-free duplicate review, same-contract candidates, region-extension review and contract-extension review. Exclusion reasons are nonexclusive. Missing capacities, multiple windows, unknown fields, precedence and other unsupported conditions are not silently relaxed. Coarse descriptor matches are similarity-screening flags, not proof of duplicate customers. No new split is assigned.

For preserved cases, record deterministic graph descriptors from up to 64 visit locations: mean/median directed travel, median nearest sampled outgoing travel, normalized asymmetry, endpoint proximity, window coverage and finite window/shift durations. Sampling by sorted location index is not permutation invariant or an exhaustive neighborhood calculation. These descriptors are for inventory analysis, not trained embeddings.

## Execution

From the repository root:

~~~bash
git switch main
git pull --ff-only origin main
docker compose build api
docker compose run --rm api python -m pytest -q tests/test_dataset_v079.py
~~~

Mac Studio passed all seven tests in 0.04 s. To reuse the historic complete profile:

~~~bash
docker compose run --rm api python -m app.dataset_expansion \
  artifacts/dataset_profiles/d3d77eef5831 \
  --frozen artifacts/fleet_selections/frozen_dataset.json \
  --output artifacts/dataset_expansion_v079/d3d77eef5831.json
~~~

If the historic profile is unavailable/incomplete, use a new full profile of the same pinned revision, after confirming data license and stopping concurrent profiling:

~~~bash
docker compose run --rm api python -m scripts.profile_routific \
  --revision ab0f89e0b24c00d5888379c8bdf81e4626b3bf6c \
  --accept-noncommercial
~~~

Substitute the printed profile ID in both input and output paths. Do not overwrite existing outputs. CPU only. No GPU worker needed.

## Acceptance and next step

Check all 264 rows, old cohort preservation, exclusion counts and potential additional cases. Report shortage rather than weaken semantics to meet a target. The 70–100 training case goal is exploratory, not guaranteed. Any region/constraint extension requires a separate compatibility and independent verifier protocol, and EU reassignment requires a new separately versioned manifest with exposure disclosed. The original evaluation remains frozen. A separately acquired independent dataset is needed for confirmatory generalization. See [log](../logs/v0.7.9.md).

## Recorded audit results

The completed audit retains 84 old cases, identifies 38 region-only candidates and 142 contract-extension review cases, and finds no new strict NA/EU candidates. Four coarse similarity groups need local verification; two NA pairs span outer folds 2 and 4. A group-aware split and independent route verification are required before Dataset v2 freeze. The proposed 74/21/27 allocation is a target only. [Detailed results and provenance](../logs/v0.7.9.md).
