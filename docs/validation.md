# Validation and recorded evidence — v0.7.4

## Development results

Source: retrospective assessments in [app/history_seed.json](../app/history_seed.json). These summaries record prior local experiments; raw matrices, checkpoints and complete evidence archives are not bundled.

v0.7.2: 11 NA development-validation cases, 9,669 visits, seed 42, Top-K=4, cap 1,000,000 route replays per arm/case.

| Arm | Served | Unserved | Total runtime (s) |
|---|---:|---:|---:|
| Unrestricted | 8,270 | 1,399 | 143.5 |
| Heuristic Top-K | 8,269 | 1,400 | 149.0 |
| Imitation Top-K | 8,371 | 1,298 | 270.5 |
| Rollout Top-K | 8,407 | 1,262 | 261.1 |

All 11 cases verified. Rollout vs unrestricted: 8 improved, 1 tied, 2 regressed; vs imitation: 4 improved, 7 regressed. Comparisons use the lexicographic objective, not served count alone. Neural ranking increases runtime.

v0.7.3 portfolio on the same cases:

| Policy | Served | Total replay cap across cases | Actual replays |
|---|---:|---:|---:|
| Shared portfolio | 8,395 | 11,000,000 | 6,938,166 |
| Full portfolio | 8,424 | 44,000,000 | 22,179,989 |

Both portfolios verified all 11 cases. Shared improved all 11 against unrestricted at the same cap. Full chooses the best standalone solution by construction and has four times the cap; it is not a fair equal-budget superiority comparison.

## v0.7.4 evaluation plan

The Bayesian selector is implemented. It fits on 46 NA Train cases, compares seven policies at the same total replay cap on 11 NA validation cases, and records the allocation before search. No completed v0.7.4 performance result is asserted in this repository. See [selector protocol](selector_v074.md).

## Correctness and limitations

- Independent verification checks route constraints and exact lexicographic score. Controlled synthetic oracles test selected small cases; neither proves global optimality.
- The validation cases were already explored, and these results use one seed. Same cap does not mean identical work or runtime. Generalization, calibration and stronger baseline comparisons remain research questions.
- Raw data are licensed separately; full reproduction requires local inputs, frozen manifest and compatible trained checkpoints.
- Run `docker compose run --rm api python -m pytest -q tests` for the CPU-side suite. Native MLX/JAX parity and real-data integration need local checks. Historical test counts and limitations are preserved in the [archived validation notes](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/docs/validation.md).
