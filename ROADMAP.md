# Research roadmap and architecture

Retrospective synthesis as of 2026-12-13; future stages are proposed, not accepted commitments or implemented features. See [versioned logs](logs/README.md) for source-linked technical details.

## Architecture (v0.7.4 runtime + v0.7.5 diagnostics + v0.7.6 calibration + v0.7.7 dependence experiment + v0.7.8 sequential simulation + v0.7.9 dataset audit)

```mermaid
flowchart TD
    D[Licensed source] --> A[Source-preserving audit]
    A --> F[Frozen manifest]
    F --> P[Problem features]
    P --> B[Bayesian pre-search allocation]
    B --> O[Shared OR candidate construction]
    O <--> N[Static or dynamic neural ranking]
    O --> V[Independent constraint replay]
    V --> S[Lexicographic portfolio selection]
    S --> J[Evidence and human review journal]
    J --> U[React UI]
    J --> Q[Read-only validation diagnostics v0.7.5]
    J --> C[Train-only interval calibration v0.7.6]
    J --> R[Matched-marginal dependence experiment v0.7.7]
    J --> T[Offline sequential allocation v0.7.8]
    D --> E[Read-only dataset expansion audit v0.7.9]
```

FastAPI orchestrates; CPU owns OR, constraints, Bayesian regression and verification. Native MLX GPU or JAX CPU handles the graph ranker; legacy PyVRP/EARLI-inspired path is separate. No automatic code mutation or relaxation of source constraints. [Architecture source](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/61612e7e645e59f086ae2020c7963ac42948e7e6/docs/architecture.md).

## Milestones

| Stage | Scope | Evidence or next gate |
|---|---|---|
| v0.1–v0.3 | Legacy integration, real data, journal | Negative results and retrospective auditability |
| v0.4–v0.5 | Mathematical validity, source schema, independent OR, cohort freeze | 84 candidates; 46/11/27 frozen split |
| v0.6–v0.6.1 | Lexicographic objective and local search | Coverage priority, verified anytime traces |
| v0.7–v0.7.1.2 | Static/dynamic ranker, backend parity, GELU | Numerical correctness before claims |
| v0.7.2–v0.7.3 | Rollout preferences and portfolio | Verified development comparisons; not blind |
| v0.7.4 | Bayesian budget allocation | Training gate passed; grouped diagnostic ties and undercoverage; validation pending |
| [v0.7.5](logs/v0.7.5.md) | Frozen seven-policy comparison and diagnostics | Completed: 11 verified, adaptive tied uniform; unserved coverage 64.55% |
| [v0.7.6](logs/v0.7.6.md) | Train-only case-block predictive interval calibration | Completed: 46 case blocks; 97.69% marginal / 95.65% simultaneous coverage; width 33.75%. No change to allocation decisions |
| [v0.7.7](logs/v0.7.7.md) | Matched-marginal shared-factor copula | Completed: full CLI reproduced joint-score improvements; 46 uniform selections; 18 observed Oracle35 gaps |
| [v0.7.8](logs/v0.7.8.md) | Sequential allocation with explicit restart/continuation costs | Completed stored-sweep audit: restart fails to beat fixed NN-only; live resume audit pending |
| [v0.7.9](logs/v0.7.9.md) | Dataset reassessment and expansion audit | Completed: 7/7 tests, 264-case audit, 38 region-extension candidates; old freeze preserved |
| [v0.7.9.1](logs/v0.7.9.1.md) | Expanded benchmark | Completed: 14 tests, 38/38 verified, v2 frozen 74/21/27; group-aware plans checked; model CV pending |
| [v0.8.0](logs/v0.8.0.md) | Graph feature engineering | Completed: 20 tests, 448 additional observations, negative matched C/D result; all decisions uniform |
| [v0.8.1](logs/v0.8.1.md) | Graph representation learning | Completed: 26 tests; C/D reproduced, E improves, F worsens; effective dimensional collapse |
| [v0.8.2](logs/v0.8.2.md) | Encoder scaling and diversity controls | Completed: 32 tests; archive audited; primary hypothesis not supported; effective dimensional collapse persists |
| [v0.8.3](logs/v0.8.3.md) | Query-conditioned neural operator | Completed: 39 tests; full and held-budget audit; L aggregate unserved 6,328 vs NN-only 6,561; N primary hypothesis not supported |
| [v0.8.4](logs/v0.8.4.md) | Dataset expansion and matched retraining | Completed: 25 tests, 3,360 observations, 30 encoder fits, 120 heads; new-regime MAE improves, old OOF worsens, learned-vs-random negative; old held N PR 1.317 to 1.022 |
| [v0.8.5](logs/v0.8.5.md) | Regime residuals, loss/FiLM, uncertainty-aware operator | A/A.1 complete: 41 tests, selected U beats original R on both held cohorts/modes; no isolated kernel or external validation claim. A.2a inventory completed; A.2b–d adapter/freeze, measured expansion and matched controls pending; B/C/D uncertainty, calibration and decisions pending |
| Proposed later (v0.8 direction) | Multi-seed, neural cross-fitting, calibration, strong baselines, time-to-target | External independent test after protocol lock |
| Proposed later (v0.9 direction) | Human-governed agentic feedback | Evidence-linked hypotheses; immutable evaluator and source constraints |

## Common development rules

1. Define decision problem, feasible set and objective before selecting tools or models.
2. Register hypothesis, falsifier, comparison arms, seed, data split, compute budget and acceptance criteria before a new experiment.
3. Change one research factor where practical; disclose confounds, data exposure and retrospective origin.
4. Keep data provenance, independent verification, code/model hashes and run evidence; never fabricate missing measurements or silently drop failures.
5. Keep correctness, relative performance, runtime and generalization separate; do not equate replay count with FLOPs or elapsed time.
6. Do not tune on the frozen validation evaluation or treat previously exposed EU cases as blind. Preserve data license restrictions and local-only artifacts.
7. Require human review for a release decision; document negative results and unresolved questions.

[Research hypotheses](RESEARCH_HYPOTHESES.md) · [Versioned logs](logs/README.md)


v0.8.5 Stage A complete: fit improvement but primary held MAE hypothesis not supported. Stage A.1 subsequently completed; uncertainty/calibration follows matched scaling audit.

Revised v085 order: A.1 loss/FiLM and fit-internal checkpoint selection complete; A.2 independent external data expansion and matched random/graph-free weighted-Huber controls, then B uncertainty, C calibration, D decision replay.

A.2a external inventory completed: 51 tests, 250 parsed / 249 review candidates / 243 provisional screened groups; A.2b adapter/semantic review, cross-source linkage, independent route verification and freeze, A.2c measured sweep, A.2d matched controls/scaling pending. [Protocol](docs/external_dataset_v085.md).

A.2b implementation complete: planar adapter, pre-outcome dependence review, OR qualification and explicit replay-checked freeze. Next: local regression and review JSON, then reviewed qualification and human-approved freeze. [Protocol](docs/dataset_v4_v085.md).

A.2b completed and frozen archive audited: 248 external cases, 199 train/194 groups and 49 evaluation/48 groups; combined 382 train/373 groups. A.2c native planar ranker qualification and matched 3,968 observations next; A.2d matched controls thereafter.

A.2c implementation complete. Next gate: 84 selected regression tests, 248 input checks and 12 native smoke observations; reviewed qualification required before full sweep. [Protocol](docs/ortec_sweep_v085.md).
