# Fleet dataset selection — protocol fleet-selection-v1 (v0.5)

## Source / scientific scope

Fixed v0.4.2 candidate pool `app/fleet_baseline_v042.json`: profile `d3d77eef5831`, pinned revision, 84 cases, 57 NA / 27 EU. The supplied v0.4.3 Smoke evidence `fleet_9e8bdee979a3.zip` reports 8 verified nonempty cases, 5 all-served; not an all-case run. Real normalized inputs reside on the user's machine. No new download, no data mutation, no legacy fallback.

## Assignment (before OR evidence)

- All NA cases are partitioned into train (46) and validation (11); EU (27) assigned to geographic holdout. Validation target is round(0.2 × NA count). Strata: raw problem type × size band × source minimize-vehicles flag. Allocate largest proportional deficit after floor allocations, leaving at least one training case in each stratum; singleton strata remain training. Rank cases by stable SHA256 of protocol ID, seed 42, case ID, raw hash. No outcome-based ordering or resampling. This is deterministic, not a claim that the two regions have identical distributions. 5/4/5 all-served-infeasibility proofs are retained in these planned partitions.
- Check unique case IDs, exact raw hashes, canonical source hashes across all 84. Duplicate detection does not establish independent customers or detect near-duplicates. Original anonymized data has limited grouping provenance. Train/tuning must not use EU; previous profiling and OR evaluation exposed the entire pool. EU is an **exploratory frozen geographic holdout**, not an untouched test set. A new externally independent dataset is needed for confirmatory generalization claims.
- Keep every size tier, even >200 stops. No performance-based size filtering. If a future policy cannot fit memory, document a new resource-scoped protocol separately; report noncoverage on the original cohort.

## Technical audit

Require a completed `all` OR run using unchanged v0.4.3 sources (frozen file hashes), 5 s/case and seed 42. Verify the exact baseline, all 84 result rows and per-case result copies, configuration and status consistency, source profile readiness, raw provenance, canonical source reconstruction and gzip hash. For supported inputs, replay saved routes through `fleet_verify.verify` (no new search) and compare complete verification records and objective metrics. Proven infeasibility of all-served does not imply partial solution invalid. Reject proof contradiction. A verified empty solution is included but not claimed to be useful. Budget overrun is descriptive, not exclusion.

Only independently confirmed unsupported source semantics can be excluded; record reason and original assignment. No rebalancing after exclusion. Other failures (missing files, solver error, verifier rejection, mismatch) block freeze; resolve the actual issue first. If any split becomes empty, block rather than silently change the protocol. All rows including exclusions and failures are retained. Current schema/solver support is not full support for every Routific field.

## Freeze

`00c / Fleet dataset selection`: select a qualifying local All run, Audit and propose dataset. Review audit and per-split distributions, then give reviewer/rationale and acknowledge non-blind EU. Freeze verifies proposal digest, rechecks current case/artifact and OR evidence hashes and persists `artifacts/fleet_selections/frozen_dataset.json` (single primary frozen manifest, self-digest). No UI/API overwrite. This is application-level immutability, not protection against arbitrary local filesystem edits. The Journal remains append-only at app level. Evidence ZIP includes assignment, audit and frozen manifest (if approved), not full normalized data. Keep the source profile and OR run on disk. Future Fleet-v2 consumers can use `app.fleet_selection.iter_split(root, split)` to stream and hash-check an explicit split; existing legacy solver does not use this manifest.

## Next

v0.6 Objective B (unserved first, fleet count if flag, travel last) to be implemented and assessed on same frozen protocol; current constructive OR still uses provisional coverage/travel only. Do not claim optimality or NN performance gains. Later v0.7 policy, v0.8 multiple seeds/time-to-target, v0.9 agentic feedback. Freeze here is about data, not architecture selection or algorithm validity.
