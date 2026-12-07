# Gate 0 — Problem Validity (v0.4)

## Scope / source

The contract is the existing homogeneous-fleet, virtual single-depot, delivery-only VRPTW reduction. All visits must be served once; minimize total travel seconds. Routific's Standard Solution supports `unserved` and the Standard Instance retains `minimize_vehicles`. See https://github.com/routific/route-quality-benchmark/blob/main/docs/standard-io-contract.md (public schema/contract). The original fleet-minimization objective is NOT implemented here; acknowledgement is needed for flagged cases. No vehicle, demand, horizon, time-window or travel-matrix values are relaxed to make the algorithm pass.

The original `.json.gz` is saved locally by SHA256. Gate 0 checks raw digest, revision/source URL, independent checks of fleet count, visit coordinate and service, matrix mapping including virtual depot, capacity ratios, shift and time-window mapping, and a replay of the converter. Unsupported source fields are blocked rather than silently discarded. Source replay checks local integrity and the supported reduction, not remote authenticity or the completeness of every possible source constraint. Actual upstream files are not distributed with this release. Imported data is CC BY-NC 4.0; preserve Routific and OSM attribution and review permissions.

## Necessary conditions, never sufficient

For K homogeneous vehicles, per-vehicle capacity Q, shift length H, nonnegative demand d_i, service s_i, directed nonnegative travel c_ij (0 = virtual depot), any feasible full-coverage solution must satisfy:

- d_i <= Q for each visit, sum(d_i) <= K Q.
- Each customer has an incoming and outgoing edge. Define L_in=sum_i min_{j!=i} c_ji, L_out=sum_i min_{j!=i} c_ij, over customers i. Total travel >= max(L_in,L_out). This remains valid for asymmetric matrices and zero-cost open depot legs. Do not sum both bounds.
- For K=1, a full route is a permutation cycle in the virtual-depot representation. The min-cost perfect assignment over all nodes with diagonal forbidden relaxes connectivity/subtour constraints; it is a valid travel lower bound. Implemented with an integer Hungarian algorithm (O(n^3), no solver dependency). For K>1 this bound is NOT used.
- Let L be the maximum of applicable travel bounds. L + sum(s_i) <= K H. Waiting can only increase actual time.
- Relaxed shortest-path distances from and to the virtual depot (through other nodes, ignoring service and constraints) give safe lower bounds on arrival and return; do not assume triangle inequality. For every visit i, max(D_from_i, early_i) <= late_i and max(D_from_i, early_i)+s_i+D_to_i <= H. A violated bound proves impossibility under the normalized contract.

A constructive witness is not required by Gate 0. No violations means FEASIBILITY_UNKNOWN, not feasible. The solver and independent solution verifier still run afterwards if authorized. No feasible result within budget does not prove infeasibility. No valid warm start is separately recorded. Unknown/capacity-free or single-vehicle learning cohort is profiled and warned about, not automatically changed in v0.4.

## Outcomes and actions

- SCHEMA_INVALID: invalid type, dimensions, ranges, or depot encoding; correct source conversion.
- SEMANTIC_MISMATCH: raw digest/fields/replay, region, revision or data-kind mismatch; reconcile with original.
- SOURCE_UNVERIFIED: missing raw gzip or source fingerprint; fetch/cache original, never substitute synthetic.
- OBJECTIVE_MISMATCH / OBJECTIVE_UNVERIFIED: explicit restricted objective acknowledgement required for true flag; missing flag cannot be acknowledged away.
- DATA_LEAKAGE: duplicate IDs/raw hashes; choose disjoint splits. Distinct IDs are not proof of different underlying customer accounts.
- PROVEN_INFEASIBLE: one or more numeric certificates under full-coverage constraints. All optimization blocked; review alternative requirements or explicitly select a new cohort; never quietly increase capacity or drop visits.
- FEASIBILITY_UNKNOWN: necessary bounds pass, source/semantic gates must also pass.
- PASS_NECESSARY_CHECKS / BLOCKED: dataset-level gate. Any blocker stops training/reference solver/E2B/MLX for the entire run. Audit mode never calls them, even if gate passes.
- NO_VALID_WARM_START / NO_FEASIBLE_SOLUTION / BUDGET_EXCEEDED / EXECUTION_ERROR: distinguish downstream failure modes, never confuse with proof.
- BASELINE_ESTABLISHED / FEASIBLE_NOT_IMPROVED / IMPROVED / GATE_FAILED: iteration decisions, using unchanged objective and budget gates.

## Durable evidence

`artifacts/<run_id>/preflight.json` is updated atomically after each case, then finalized. `gate0_inputs.json` freezes normalized inputs including blocked ones; `frozen_preflight.py` and `frozen_import_routific.py` freeze audit source. Source gzip files are retained under `data/real/raw/`, not copied into the per-run ZIP; digests and source URLs are retained. `import_audit.jsonl` copied into evidence when its digest matches. SQLite journal events: preflight_started, preflight_case (each case), preflight_decision, run_finished/run_failed. Human review attaches to Gate 0 decision; no approval can overwrite proofs. An audit-only pass has no solver score. Use `Download evidence ZIP` or history exports.

Retrospective replay on supplied run a7448fce6e05: pb-0187 has assignment lower bound 25,006 s plus service 9,000 s > shift 28,800 s. pb-0065 has 770 units > total fleet capacity 380; needs at least 3 such vehicles. Other four cases had no violated tested bound. These are diagnostics on exported normalized inputs, not independent raw-source verification or a new optimization experiment. The original raw cache was absent from the uploaded ZIP. Recorded as retrospective assessment in the seed history.

Not implemented in v0.4: new objective or optional visits, capacity-aware selection design, decoder redesign, anytime comparison, fully adaptive outer loop. Keep these for separate versioned hypotheses. Exclusions change the evaluation population; compare no scores across different cohorts, and use fresh EU cases for confirmatory tests.
