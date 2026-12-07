# Architecture / responsibility boundaries

```mermaid
flowchart TD
  A[Fixed requirements + frozen dataset] --> H[Compose FastAPI harness]
  H --> O[CPU PyVRP ILS]
  H --> V[Independent verifier and exact tiny oracle]
  H --> J[macOS JAX / Flax (CPU default; optional jax-metallib)]
  H --> M[macOS MLX LLM/VLM]
  M --> H
  H --> S[E2B: isolated candidate code, public data only]
  S --> H
  J --> H
  O --> H
  V --> H
  H --> R[Manifest, snapshots, diffs, metrics, Orbax checkpoint]
  R --> F[React UI and downloadable ZIP]
  R --> C[AIOps recommendations / cloud migration]
```

## Research contract
- Static single-depot delivery VRPTW; fixed fleet and one capacity dimension; all visits mandatory. Objective total matrix travel seconds, not distance or profit. Coordinates for geographic features and visualization. No inventory, multi-depot, dynamic traffic, heterogeneous vehicles or pickup/delivery modeled.
- RL policy: 2 edge-biased self-attention blocks, width 64, state-conditioned decoder; action masking for visit coverage, capacity, time windows, depot return. REINFORCE with moving reward baseline, Adam. Training on a disjoint imported real NA split; learned candidates are sampled and the cheapest feasible initial solution is passed to PyVRP ILS. Original EARLI uses a population GA (cuOpt); this is an inspired adaptation, not a reproduction or performance claim.
- Baselines OR-only and greedy multi-start + OR. No global optimality claims. Tiny 5-customer fixture enumerates all permutations and partitions for exact label; large cases get longer-budget heuristic reference, not exact labels. Budget includes all per-instance candidate generation, sandbox creation/transfer and solver, with explicit small measurement tolerance; excludes offline training, review and reference computation. JIT compilation is included; repeated seeds and warm/cold measurements are needed for rigorous comparison. User can vary seed. Budget overrun cannot be accepted. Solver setup and process overhead may overrun wall-clock limit; measured after return, not an OS hard deadline.
- NA validation selects strict lower mean travel only if all hard constraints and budget pass; EU evaluation after selection, never feeds proposal model within that run. Re-running while inspecting EU can leak test information; freeze final study externally. All UI experiments require real customer-derived inputs with separate NA training and validation and Europe holdout; synthetic cases only in smoke/unit tests. EU EARLI is evaluated independently after selection. See docs/real_data.md. Agent can replace the *initializer* with a pure Python heuristic in E2B; cannot change frozen evaluator/OR core, native model, or requirements automatically. This is an intentional scope restriction. Changes to NN architecture or requirements need human review and a new study.
- All generated code executes only remotely in E2B; no local exec, no secrets sent, outbound internet disabled. E2B can still return arbitrary untrusted output. Strict shape and independent constraint checks; no external claims of correctness based on model text. Agent prompt uses public validation summaries and previous candidate source, no EU metrics. An accepted agent initializer is executed on public EU cases in E2B only after selection. Local LLM/VLM explanation is advisory, deterministic R1–R8 gates decide adoption.
- Spatial layer: learned edge-aware geographic policy plus explicit spatial descriptors and schematic route plot for VLM; no separate pretrained satellite/geospatial foundation model. No road polylines. For a future GeoFM, supply licensed imagery/road-network embeddings with versioned inputs, test ablation, then integrate into node features.
- GPU management: JAX and MLX native processes share 64GB unified memory. Harness dispatches training, prediction, LLM proposal, review, VLM sequentially; no simultaneous requests from one run. This does not automatically unload resident model weights or impose a device memory quota. Use one experiment at a time, limit contexts, monitor Activity Monitor, restart workers or use smaller models if pressure rises. For full memory scheduler implement process supervision and measured memory-based admission control.
- Research artifacts are local; no production hardening or immutable cloud storage. App is localhost-only demo; native worker and MLX servers bind all interfaces for Docker connectivity, use firewall/private network; token for JAX worker, no public access. Agent model output is data, never rendered as HTML or executed locally.

## Primary references
- EARLI: https://github.com/NVlabs/EARLI
- PyVRP 0.14: https://pyvrp.org/stable/api/pyvrp.html
- Metal: https://pypi.org/project/jax-metallib/ and https://github.com/erfanzar/jax-metallib
- MLX serving: https://github.com/cubist38/mlx-openai-server
- E2B: https://e2b.dev/resources/run-ai-generated-code-safely
- Public benchmark: https://github.com/routific/route-quality-benchmark (code Apache-2.0, public dataset CC BY-NC 4.0; OSRM / © OpenStreetMap contributors). Real dataset not redistributed; check licensing for intended demonstration and commercial usage.
