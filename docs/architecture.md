# Architecture and responsibility boundaries — v0.7.4

The current Fleet-v2 research path is separate from the legacy single-depot PyVRP/EARLI-inspired experiment.

```mermaid
flowchart TD
    UI[React UI] --> API[FastAPI orchestration]
    SRC[Licensed benchmark] --> P[Source-preserving profiling and audit]
    P --> F[Frozen manifest]
    F --> API
    API --> S[Bayesian selector - CPU]
    S --> O[Shared OR kernel - CPU]
    API --> O
    O <--> N[Native neural worker - MLX GPU or JAX CPU]
    O --> V[Independent route replay and objective verification]
    V --> E[Local evidence and SQLite journal]
    E --> UI
```

| Component | Responsibility |
|---|---|
| React | Readiness, experiment controls, per-case comparisons, decisions and journal |
| FastAPI | Run orchestration, provenance, source/constraint gates, artifact export |
| Fleet-v2 | Preserve heterogeneous vehicles, individual endpoints and shifts, named capacity dimensions, source matrix and constraint metadata |
| OR search | Capacity-checked constructive insertion, candidate ranking/fallback and route elimination where enabled |
| Neural worker | Local ego-graph attention, imitation and bounded rollout ranking; MLX GPU or JAX CPU |
| Bayesian selector | CPU conjugate regression, pre-search allocation, uncertainty safeguards |
| Verifier | Independent replay, hard constraints, served/unserved partition and lexicographic score |
| Journal | Application-level append-only evidence, human reviews and next hypotheses |

Preserving a source field does not mean the solver supports it. Unsupported extensions, precedence or multiple windows are excluded from the current candidate pool rather than silently relaxed. See [Fleet-v2 schema](fleet_schema.md), [selection protocol](fleet_selection.md) and [Objective B](objective_b.md).

## Execution boundaries

- Current Fleet-v2 experiments use a shared constructive OR kernel, not PyVRP. Neural guidance prioritizes candidates; OR checks feasibility. Current imitation/rollout ranking is not policy-gradient RL.
- JAX CPU and native MLX GPU are separate environments. JAX MPS is disabled for v0.7.4. Backend parity requires local numerical checks; same replay budget does not mean same runtime.
- Frozen datasets, models and protocol hashes are checked; the selector fits on NA Train and decides allocation before validation search. The verifier rejects invalid candidates. The development validation set is reused, not blind.
- The optional legacy agent path uses LLM/VLM advice and E2B for isolated initializer code under explicit data-permission flags. It cannot automatically modify the frozen evaluator or Fleet-v2 solver. See the [legacy architecture](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/v0.7.4/docs/architecture.md).
- UI/API bind localhost. Native worker/MLX servers bind all interfaces for Docker connectivity; restrict access with a firewall/private network. Artifacts remain local; the journal is not tamper-proof. [AWS](aws.md) and [GCP](gcp.md) are undeployed designs.

## References

[EARLI](https://github.com/NVlabs/EARLI) (legacy inspired adaptation, not a reproduction), [PyVRP](https://pyvrp.org/), [MLX](https://github.com/ml-explore/mlx), [JAX](https://github.com/jax-ml/jax), [E2B](https://e2b.dev/), [Routific benchmark](https://github.com/routific/route-quality-benchmark).
