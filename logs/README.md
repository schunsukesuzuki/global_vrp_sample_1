# Versioned research engineering log

Retrospective technical explanations, mathematical formulations, experiment protocols, evidence and unresolved questions for the Global Logistics Scientific Harness. The archived v0.7.4 branch retains its original upgrade instructions and historical logs. Subsequent releases add prospective research protocols, implementation evidence and limitations; no unrun results are asserted.

| Version | Research focus |
|---|---|
| [v0.1](v0.1.md) | Synthetic integration and legacy policy |
| [v0.2](v0.2.md) | Real-data transfer and feasibility failure |
| [v0.3](v0.3.md) | Closed-loop scientific journal |
| [v0.4](v0.4.md) | Gate 0: mathematical problem validity |
| [v0.4.1](v0.4.1.md) | Dataset profiling and objective proposal |
| [v0.4.2](v0.4.2.md) | Fleet-v2 source-preserving representation |
| [v0.4.3](v0.4.3.md) | Heterogeneous OR baseline and independent replay |
| [v0.5](v0.5.md) | Deterministic cohort selection and freeze |
| [v0.6](v0.6.md) | Conditional lexicographic Objective B |
| [v0.6.1](v0.6.1.md) | Coverage-first construction and local search |
| [v0.7](v0.7.md) | Static learned vehicle ranking |
| [v0.7.1](v0.7.1.md) | Dynamic ego-graph attention |
| [v0.7.1.1](v0.7.1.1.md) | Native MLX port and numerical parity |
| [v0.7.1.2](v0.7.1.2.md) | GELU gradient correction |
| [v0.7.2](v0.7.2.md) | Bounded counterfactual rollout preferences |
| [v0.7.3](v0.7.3.md) | Verified algorithm portfolio |
| [v0.7.4](v0.7.4.md) | Conjugate Bayesian problem-aware allocation |
| [v0.7.5](v0.7.5.md) | Bayesian selector validation and decision diagnostics |
| [v0.7.6](v0.7.6.md) | Case-block predictive interval calibration; 46-case results and residual dependence |
| [v0.7.7](v0.7.7.md) | Matched-marginal factor copula; reproduced joint-score results, oracle regret and sequential-allocation analysis |
| [v0.7.8](v0.7.8.md) | Offline sequential allocation, restart accounting and ideal-continuation sensitivity |
| [v0.7.9](v0.7.9.md) | Completed dataset audit; 38 region-extension candidates and group-split risk |

## How to interpret the evidence

- Historical notes: [archived README](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/34e877f363c3f4ee8fe75282d6dd23ff0aa5e912/README.md), [seeded journal](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/61612e7e645e59f086ae2020c7963ac42948e7e6/app/history_seed.json).
- Technical specifications: [docs/](https://github.com/schunsukesuzuki/global_vrp_sample_1/tree/61612e7e645e59f086ae2020c7963ac42948e7e6/docs), [current architecture](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/61612e7e645e59f086ae2020c7963ac42948e7e6/docs/architecture.md), [recorded validation](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/61612e7e645e59f086ae2020c7963ac42948e7e6/docs/validation.md).
- Early versions rely on retrospective imported summaries, not independently recovered snapshots. Local raw data, SQLite and checkpoints were not inspected. Current release source links are pinned to the reviewed commit; they do not imply the code was identical in early releases.
- Verified feasibility, relative objective improvement, predictive calibration and external generalization are separate claims. Negative results are retained. No commercial rights or production readiness is implied.

[Roadmap](../ROADMAP.md) · [Research hypotheses](../RESEARCH_HYPOTHESES.md)

| [v0.7.9.1](v0.7.9.1.md) | Expanded benchmark verified; Dataset v2 frozen; group-aware split plans |
| [v0.8.0](v0.8.0.md) | Completed graph feature ablation; negative result, expanded sweep and scaling/heterogeneity hypotheses |

| [v0.8.1](v0.8.1.md) | Completed representation comparison; dimensional collapse |

| [v0.8.2](v0.8.2.md) | Encoder scaling; archive audited; dimensional collapse and target-spectrum diagnostics |

| [v0.8.3](v0.8.3.md) | Completed operator and held-budget experiments; audited allocation gains and limitations |

| [v0.8.4](v0.8.4.md) | Dataset v3 frozen; Stage B 136 cases / 2,176 observations verified; target spectrum and sweep archive audited; Stage C/D complete: 25 tests, 30 fits, new/old tradeoff and persistent latent collapse; archive audit |


| [v0.8.5](v0.8.5.md) | Regime-conditioned response and learned graph residual fit; Stage A completed: fit improvement, held MAE negative, spectral audit; independent data expansion next |

Stage A.1 complete: 41 tests; selected weighted-Huber U improves old/new MAE vs original random R in both modes; mixed FiLM and fixed400 effects; audited. A.2 external expansion pending.

Stage A.2a complete: 51 tests, ORTEC 250 parsed, 80,117 customers, 1 reserved duplicate excluded, 249 candidates / 243 screened groups (provisional). [Aggregate audit](../external_inventory_manifest_v085.json). A.2b adapter and freeze pending.

[v0.8.5 neural operator — mathematical and implementation guide](../docs/neural_operator_v085_explained.md).

Stage A.2b implementation complete: review, qualification, explicit freeze, 18 synthetic regressions defined; local execution pending. [Dataset v4 protocol](../docs/dataset_v4_v085.md).

Stage A.2b completed: 69 tests, 248/248 qualifications, Dataset v4 freeze audited. [Aggregate manifest](../dataset_v4_manifest_v085.json). A.2c native matched sweep pending.

A.2c implementation complete; 15 new synthetic regressions, native qualification and 3,968 response observations pending. [Protocol](../docs/ortec_sweep_v085.md).
