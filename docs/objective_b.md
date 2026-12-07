# Objective B — v0.6

## Contract

Independent scoring replays all routes using the Fleet-v2 verifier. A valid solution partitions visits exactly once into delivered and unserved. The objective vector is (unserved, used vehicles, travel seconds) if `source_objective.minimize_vehicles` is true, else (unserved, travel seconds). Python tuple comparisons enforce priority without arbitrary weights. This is the project's objective, not a claim of reproducing the original benchmark's precise scoring. Hard constraints are unchanged. An empty solution is feasible but not useful; coverage dominates all other components.

## Algorithm and experiment

The old `fleet_or.py` remains unchanged. `objective_solver.py` uses the same multi-start insertion with the same 8-start ceiling, sampled insertion positions and deadline. When fleet minimization is active it prioritizes feasible insertions into already-used vehicles and compares completed/partial incumbents by the full objective vector. Otherwise the search rule is unchanged. It is a heuristic, not an exact solver, not PyVRP, and may regress. The comparison isolates the objective change rather than simultaneously adding local search or neural policy. A deadline can introduce timing variation. Fresh paired arms get the same seed and budget; execution order alternates by case. Historical baseline solution/verification/result hashes are checked against the frozen manifest and independently replayed; these historical results are not given to either solver as a warm start. Scores are compared per case; raw travel across unequal coverage is not interpreted as improvement. Runtime, insertion trials, and deadline status are recorded separately.

## Controls

Five fabricated two-visit cases, exhaustive assignment/permutation oracle: fleet-first ([0,1,102] vs baseline [0,2,4]); travel-only ([0,4]); coverage-first ([0,2,4]); partial ([1,1,2]); empty ([2,0,0]). Candidate must match the oracle on these cases; no proof of optimality for other inputs. Synthetic controls are independent of frozen real data.

## Frozen cohort

All 84 were included by v0.5. The provided pre-freeze evidence identifies 46 NA train (one flagged), 11 NA validation (zero flagged), 27 EU exploratory holdout (three flagged). Freeze file lives on the Mac and is validated on execution. Scope `na_development` includes both NA splits, reported separately. No EU route access in this module. Metadata of frozen manifest necessarily includes EU IDs. The EU cohort is already exposed to previous OR exploratory analysis; not blind. No new split or dataset mutation. Exact matching hashes do not detect near-duplicates.

## Gate and artifacts

A verified pair is not a guarantee of improvement. `IMPROVED`, `TIED`, `REGRESSED` compare lexicographically; errors block the run gate, controlled oracle mismatches block, and no automatic tuning or acceptance occurs. Full cohort coverage is not required for route feasibility. Evidence is at `artifacts/objective_runs/<run_id>`; includes config, frozen source, frozen manifest copy, both solutions and independent verifications, historical verification, per-case records, summary and journal. Real input matrix files stay in the persistent profile. Journal is append-only at application level, not tamper-proof. Repeated runs create new IDs. CPU only. Multiple seeds, anytime comparisons, local search / PyVRP and neural training are future work.
