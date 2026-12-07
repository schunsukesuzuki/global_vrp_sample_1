# v0.2 Validation record

- Python compileall: passed for app, worker, scripts, tests.
- pytest: 12 passed, 1 skipped (PyVRP not installed). Includes fail-closed dataset loading, source split leakage rejection, exact matrix preservation, scalar capacity conversion, open-end matrix semantics, independent real-split orchestration with mock worker/solver, original verification tests. Fixtures are fabricated to validate schema/logic only, not real datasets or solver quality.
- Official Routific README, standard contract, schema and manifest verified via public web sources. GitHub binary download from generation environment failed; real source data not retrieved, actual compatible counts/import not verified.
- Docker / PyVRP / frontend build / native CPU or GPU / E2B / MLX integration not run here. Previous v0.1 CPU smoke + integration succeeded on user's Mac, but v0.2 must be tested separately. macOS 14.5 Metal backend observed input mutation; CPU default, optional MPS requires passing numerical tests.
- No performance claims; no deployment claims.


## v0.4 Gate 0
See [Problem Validity](problem_validity.md). Run `python -m pytest -q` with requirements installed. The new suite tests assignment lower bound against enumeration, asymmetric/nonmetric travel, source mismatch, explicit objective acknowledgement, leakage, blocked orchestration, audit-only and local importer/exclusion. Tests use fabricated fixtures only.

## v0.4.1
Tests include full inventory with fabricated raw gzip fixtures, partial downloads, unsupported types/fleets, optional vs mandatory visits candidate pools, raw/normalized demand mismatch, persistent per-case events, interruption and API download/review lifecycle. No real-source full profiling, actual Docker/Vite build, JAX/OR integration or live network test in this release.

## v0.4.2

46 passed, 1 skipped in local pytest (fixtures; PyVRP integration unavailable). New tests include mixed scalar/named quantities, partial capacity, capacity proof, preservation of unknown extensions and precedence, independent matrix/vehicle tampering, >200 visits, compressed artifact recovery, journal append, hash-paired baseline comparison. The actual 264 original gzip files were not supplied; no actual v0.4.2 coverage improvement has been measured. Docker/React build on Mac remains to be verified. OR, NN, E2B, MLX and Objective B execution remain unchanged.
