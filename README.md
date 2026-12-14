# Global Logistics Scientific Harness

**AI-assisted research engineering for vehicle routing optimization · v0.8.5 (v0.7.4 core + research diagnostics)**

**Current research milestone:** v0.8.5 Stage A.1 completed; Stage A.2a external inventory audit completed — weighted Huber residual operator and fit-internal checkpoint selection. [Latest results and limitations](logs/v0.8.5.md) · [Experimental protocol](docs/loss_film_v085.md) · [Neural operator: mathematical and implementation guide](docs/neural_operator_v085_explained.md).

A full-stack research prototype for improving delivery planning under heterogeneous fleet, capacity and time-window constraints. It combines operations research (OR), neural ranking and Bayesian algorithm selection with a reproducible evaluation harness. The goal is to deliver more orders, use vehicles effectively and reduce travel time without relaxing hard constraints.

## Application preview

![Experiment configuration and completed selector training](docs/screenshots/01-experiment-configuration.jpg)

*Experiment configuration: native MLX GPU worker, frozen NA dataset, fixed replay budget and seed; selector training completed on all 46 cases.*

## What the application does

- **Decision support:** configure experiments in a React UI, compare candidate plans and inspect verification, metrics and development history.
- **Optimization:** combine classical constructive search with graph-based neural vehicle ranking and bounded counterfactual rollout training.
- **Scientific evaluation:** compare algorithms under a shared search budget, independently replay routes and retain failures as evidence.
- **AI-assisted development:** use specifications, controlled tests, evidence and human review to guide successive implementations. Optional sandboxed agent experiments are separate from the current Fleet-v2 solver.

## Recorded results

North American development validation: 11 cases, 9,669 visits, seed 42, replay cap of 1,000,000 per case and standalone arm (v0.7.2).

| Method | Served visits | Total measured runtime |
|---|---:|---:|
| Unrestricted OR | 8,270 | 143.5 s |
| Heuristic Top-K | 8,269 | 149.0 s |
| Neural imitation Top-K | 8,371 | 270.5 s |
| Neural rollout Top-K | 8,407 | 261.1 s |

Rollout served **137 additional visits** relative to unrestricted OR; all 11 cases passed independent verification. Neural inference increased runtime. Rollout improved 8, tied 1 and regressed on 2 cases versus unrestricted OR under the lexicographic objective.

The subsequent verified shared-budget portfolio (v0.7.3) served 8,395 visits and improved the objective on all 11 cases versus unrestricted OR at the same total replay cap. This motivates problem-aware allocation rather than relying on a single solver.

These are recorded development results, not blind-test or production performance guarantees. Equal replay caps do not imply equal actual work or wall time. **v0.7.4 training completed:** 46/46 NA training cases verified, 207.67 million route evaluations, and a Bayesian fit in 0.017 s after the budget sweep. Five-fold grouped selector diagnostics tied uniform allocation on all 46 cases; empirical coverage of nominal 90% marginal prediction intervals was 74.3%. These are training diagnostics, not evidence of adaptive superiority. Subsequent v0.7.5 full validation: adaptive tied uniform on all 11 cases; NN-only served 8,424 visits at the same cap; unserved-count marginal coverage 71/110 (64.55%). [Evidence and limitations](docs/validation.md).

![Bayesian selector training diagnostics and correctness gate](docs/screenshots/02-bayesian-training-diagnostics.jpg)

*Training diagnostics: correctness gate PASS; the grouped results and predictive interval coverage are reported alongside the computational budget.*

## Architecture

```mermaid
flowchart TD
    U[React UI: configure, compare, review] --> H[FastAPI scientific harness]
    D[Frozen dataset and constraints] --> H
    H --> B[Bayesian budget allocation - CPU]
    B --> O[Shared OR search kernel - CPU]
    H --> O
    N[Neural ranking - MLX GPU or JAX CPU] <--> O
    O --> V[Independent route verifier]
    V --> J[Evidence store and SQLite journal]
    J --> U
```

Docker Compose runs the UI and API; native Apple Silicon workers handle neural computation. See [architecture and responsibility boundaries](docs/architecture.md).

## Research and development workflow

```mermaid
flowchart LR
    A[Hypothesis] --> B[Specification and implementation]
    B --> C[Controlled experiment]
    C --> D[Independent verification]
    D --> E[Human review]
    E --> A
```

The [closed-loop journal](docs/closed_loop_journal.md) records configuration, hypotheses, metrics, code provenance, failures and review decisions. Correctness gates are separate from performance claims. The outer development loop is human-governed, not autonomous self-modification.

![Closed-loop development journal with event timeline](docs/screenshots/03-closed-loop-journal.jpg)

*Development journal: versioned experiment evidence, filters, export controls and human review of research direction.*

## Core methods

| Method | Role |
|---|---|
| [Classical OR](docs/fleet_or.md) | Feasible insertion and baseline search |
| [Objective B](docs/objective_b.md) | Lexicographic coverage, vehicle count when applicable, and travel time |
| [Local search](docs/local_search.md) | Improve incumbent solutions |
| [Neural ranking](docs/neural_search.md) | Prioritize vehicle candidates within the shared OR kernel |
| [Counterfactual rollout](docs/rollout_v072.md) | Learn finite-horizon preferences from verified continuations |
| [Verified portfolio](docs/portfolio_v073.md) | Compare and select independently verified solutions |
| [Bayesian selector](docs/selector_v074.md) | Allocate a fixed search budget across four arms before search |

The selector models observed algorithm performance with conjugate Bayesian regression, evaluates 35 possible allocations and falls back to uniform allocation when its safeguards are triggered.

## v0.7.5 — validation and decision diagnostics

The new read-only [diagnostics protocol](docs/selector_v075.md) audits completed Selector Smoke/Validation evidence: budget allocation and fallback, observed predictive coverage, lexicographic regret, replay utilization, per-arm time-to-target and optional frozen-model feature sensitivity. Existing runtime, checkpoints and selector hashes remain unchanged (UI/API retain v0.7.4). Six synthetic tests passed on Mac Studio Docker; smoke and full validation evidence verified. See the recorded results in the technical log. See [version log](logs/v0.7.5.md) for execution instructions and limits.

## v0.7.6 — predictive calibration

[Case-block split conformal calibration](docs/selector_v076.md) uses the existing NA Train sweep and nested case-level cross-fitting to evaluate unserved-count interval coverage and width. CPU-only; no new neural training or search. The original runtime and allocation rule are unchanged. All six tests passed on Mac Studio Docker (2.18 s). The completed 46-case selector-level cross-fitting experiment improved marginal unserved-count coverage from 70.65% to 97.69% and simultaneous case coverage from 56.52% to 95.65%, at a normalized interval-width cost of 19.67% to 33.75%. Cross-fitted arm residual correlations (0.927–0.996) motivate joint modeling. These are internal selector-level results, not external generalization or adaptive allocation gains. [Experiment evidence](logs/v0.7.6.md).

## v0.7.7 — correlated predictive scenarios

[Matched-marginal shared-factor copula](docs/selector_v077.md): preserve each arm's full posterior trajectory distribution and change only cross-arm alignment. The completed 46-case Mac Studio experiment improved energy score from 0.07453 to 0.07157 and cross-arm variogram from 0.04238 to 0.03100; raw marginal coverage was unchanged. All 46 selected allocations still tied uniform. The v0.7.6/v0.7.7 Docker regression run passed all 12 tests (2.74 s). The observed Oracle35 gap spans 18 cases (417 additional served visits across five; 332,447 seconds of route travel savings across 13 travel-only gaps). These are hindsight bounds, not achieved adaptive gains. Fixed NN-only achieved 15 wins, 30 ties and one loss against uniform and is a strong baseline for sequential allocation. [Evidence and limits](logs/v0.7.7.md).

## v0.7.8 — offline sequential budget allocation

[Sequential scenario allocation](docs/selector_v078.md) evaluates intermediate observation conditioning under explicit restart costs and a separate ideal-continuation assumption. Reproduced stored-sweep results: no sequential variant beats fixed NN-only under restart costs; ideal continuation reduces aggregate unserved by seven for conditioned variants but is not yet verified as executable. 18 local tests passed; supplied Mac Studio CLI report audited (276 policy histories, no nominal cap violations). [Evidence](logs/v0.7.8.md).

## v0.7.9 — dataset reassessment

[Read-only dataset expansion audit](docs/dataset_expansion_v079.md) reviews the pinned 264-case inventory and preserves the existing 84-case frozen cohort. All seven tests passed on Mac Studio (0.04 s); 264-case audit completed: 84 old cases, 38 region-extension candidates, 142 contract-extension review cases, zero strict new NA/EU candidates, four coarse similarity groups requiring review. No expanded cohort has been frozen. [Version log](logs/v0.7.9.md).

## v0.7.9.1 — expanded benchmark

[Group-aware expansion protocol](docs/expanded_benchmark_v0791.md): conservative similarity grouping, deterministic split plans, 38 new OR compatibility runs with independent verification, and explicit separate Dataset v2 freeze. Mac Studio: 14 tests passed, 38/38 new cases independently verified, Dataset v2 frozen (122 cases / 118 groups; train 74 / 71 groups). Four closely related pairs share identical constraints with small travel-matrix differences. Group-aware split plans verified; model CV and new training sweeps pending. [Final evidence](logs/v0.7.9.1.md).

## v0.8.0 — graph feature ablation

[Matched feature experiment](docs/graph_features_v080.md): 10 scalar vs 19 scalar/graph descriptors, frozen group folds and separate 28-case sweep. Completed: 20 tests passed, 448 new verified observations, 1,184 combined observations. Graph augmentation did not improve group-balanced MAE (11.648% to 12.273%) or allocation; all decisions uniform. Heterogeneity, small effective sample and shared-regression capacity are plausible limitations, not established causes. [Final evidence](logs/v0.8.0.md). No neural retraining.

## Getting started

Prerequisites: Docker Compose; Apple Silicon macOS and Python 3.12/uv for native neural experiments.

```bash
git clone https://github.com/schunsukesuzuki/global_vrp_sample_1.git
cd global_vrp_sample_1
cp .env.example .env
# Set a strong, unique WORKER_TOKEN in .env before starting.
docker compose up --build -d
```

Open http://localhost:5173. The UI and API run locally; no API keys are needed for the classical path. Real-data experiments require separately acquired licensed data; raw inputs and trained checkpoints are not bundled. Start with **00 / Dataset profiling**, then the fleet baseline and dataset freeze. Native graph experiments require additional setup and readiness checks. See [setup and data workflow](docs/real_data.md) and [v0.7.4 execution protocol](docs/selector_v074.md).

Run CPU-side tests with:

```bash
docker compose run --rm api python -m pytest -q tests
```

## Data, scope and limitations

The [Routific public benchmark](https://github.com/routific/route-quality-benchmark) provides anonymized customer-derived planning inputs and modeled OSRM travel times, not measured GPS routes. The frozen research cohort comprises 46 NA training, 11 NA development-validation and 27 Europe exploratory cases. The benchmark dataset is © Routific, CC BY-NC 4.0; street network data © OpenStreetMap contributors, ODbL. Confirm permission for the intended use, including recruitment demonstrations, external processing and redistribution.

This is a research prototype, not a deployed logistics product. The heuristics do not guarantee global optimality. Reused validation is not blind; the latest selector protocol does not evaluate Europe. Native workers must be protected by a firewall/private network. Cloud architecture notes are proposals only.

[Technical documentation](docs/) · [Archived v0.7.4 upgrade notes](https://github.com/schunsukesuzuki/global_vrp_sample_1/tree/v0.7.4)

## Versioned research notes

[Technical log by release](logs/README.md) · [Research roadmap](ROADMAP.md) · [Research hypotheses and falsification register](RESEARCH_HYPOTHESES.md). Historical explanatory notes and prospective release logs; existing experiment evidence and protocols remain unchanged.

## v0.8.1 — Graph representation learning

[Protocol](docs/graph_representation_v081.md): fold-local six-dimensional directed graph encoder, matched scalar/handcrafted/random/learned comparison. Completed: 26 tests, learned embedding worsened group MAE and exhibited effective dimensional collapse. [Results](logs/v0.8.1.md).

## v0.8.2 — Graph encoder scaling

[Protocol](docs/graph_scaling_v082.md): 2,000 updates, 32 hidden / 16 latent wide model, matched diversity and random controls; no new routing. Mac Studio: 32 tests passed, eight conditions reported. More updates and width did not improve group MAE; diversity penalty modestly improved H to I, still below scalar performance. H/I reduce unserved from 8,740 to 8,470 with no observed regressions against uniform, but fixed NN-only remains stronger. [Aggregate results](logs/v0.8.2.md); detailed JSON audit complete: dimensional collapse persists; see versioned log.

## v0.8.3 — Query-conditioned graph neural operator

[Protocol](docs/neural_operator_v083.md): budget-conditioned node kernel, scalar/random/learned controls, held-75%-budget interpolation; fixed 74-case cohort. Completed: 39 tests passed; learned operator primary hypothesis not supported. Scalar random operator reduces aggregate unserved to 6,328 vs fixed NN-only 6,561 (case-level advantage not robust), and achieves 10.384% held-budget group MAE. [Detailed audit](logs/v0.8.3.md). Dataset expansion/retraining follows this stage.

## v0.8.4 — Dataset expansion and retraining

[Protocol](docs/dataset_v3_v084.md) · [Stage A–D archive audit](logs/v0.8.4.md). Completed Dataset v3 freeze: 258 cases, 183 Train (179 screened groups), 27 new evaluation; existing v2 preserved, reviewed inner-fold repair. 18 selected tests passed; native MLX sweep PASS, 136 additions, 2,176 new observations, 3,360 total. Unserved target PR 1.1053 to 1.2607; four-target PR 3.9158 to 3.9795. Imitation strong on expanded VRPTW cohort; aggregate and per-regime results are descriptive, not learned-selector gains. Stage C/D completed: 25 tests, 30 encoder fits, 120 heads. New evaluation MAE improves all four models; old OOF worsens. Learned N does not beat random M; old held latent PR falls from 1.317 to 1.022. L's aggregate decision gain concentrated in two cases. Regime conditioning, residual targets and uncertainty-aware readout are proposed next. New evaluation already exposed; no blind-test claim.

## v0.8.5 — Regime-conditioned residual response fit

[Protocol](docs/regime_residual_v085.md) · [Log](logs/v0.8.5.md). Stage A completed (32 tests). Learned S lowers fit MAE 8.373% to 7.503% vs R, but old/new held MAE worsens. New four-target MSE improves; old latent PR remains below random. Next: additional independent real-derived training cases; uncertainty and allocation evaluation deferred.

Stage A.1 [loss/FiLM ablation](docs/loss_film_v085.md) completed (41 tests). Selected weighted-Huber learned U lowers full held MAE vs original random R from 12.850% to 12.123% old and 10.795% to 10.229% new; improves held-75% in both cohorts. FiLM gains inconsistent; objective/readout/kernel effects not fully isolated against R. Exposed exploratory cohorts, single seed. Stage A.2 external expansion and matched weighted-Huber controls next.

Stage A.2 [external data expansion](docs/external_dataset_v085.md): A.2a completed (51 tests); 250 public cases parsed, 80,117 customers, 1 reserved test duplicate excluded, 249 review candidates / 243 provisional screened groups. [Audit manifest](external_inventory_manifest_v085.json). A.2b subsequently completed.

Stage A.2b [Dataset v4 review and qualification](docs/dataset_v4_v085.md) implementation and local validation complete. Separate planar finite-fleet derived task, conservative dependence screening, nested group roles, independent route replay and explicit freeze. Dataset v4 admitted; matched response measurements pending.

Stage A.2b completed: 69 tests, 248/248 OR qualifications verified and Dataset v4 frozen (506 total cases, 382 train / 373 screened groups). [Aggregate audit](dataset_v4_manifest_v085.json). A.2c native planar ranker qualification and matched sweep next; A.2d retraining pending.

Stage A.2c [native qualification and matched response sweep](docs/ortec_sweep_v085.md) implementation complete; 15 new synthetic regression cases, local execution pending. Preserve frozen rankers and v4 roles; qualify before generating 3,968 new observations.
