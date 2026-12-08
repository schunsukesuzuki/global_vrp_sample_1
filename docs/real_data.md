# Data provenance and setup — v0.7.4

## Dataset

[Routific public benchmark](https://github.com/routific/route-quality-benchmark/tree/main/datasets/public-benchmark): anonymized customer-derived planning inputs, modeled OSRM travel seconds and geomasked coordinates. Not actual GPS traces, measured travel durations, exact addresses or optimal route labels.

Dataset © Routific, CC BY-NC 4.0; street network data © OpenStreetMap contributors, ODbL. Confirm permission for the intended use (including recruitment/employer demonstrations, commercial use, external processing and redistribution). Raw inputs and trained checkpoints are not bundled. Some historical aggregate evidence is included.

The profiling protocol inspects the 264-row source manifest. The Fleet-v2 representation preserves source vehicle endpoints, shifts, demand/capacity dimensions, asymmetric travel matrices and constraint metadata. Unsupported semantics block candidate designation. See [schema](fleet_schema.md) and [profiling](dataset_profiling.md).

| Frozen cohort | Cases |
|---|---:|
| NA Train | 46 |
| NA Development Validation | 11 |
| Europe exploratory | 27 |
| Total | 84 |

Instance-level identity and hashes are checked; customer-level independence is unknown. Europe is exploratory, not a fresh blind holdout. The latest selector does not evaluate Europe.

## Local setup and workflow

From a fresh checkout, copy `.env.example` to `.env`, set a strong unique worker token, and start Docker Compose. Open http://localhost:5173.

1. **00 / Dataset profiling:** confirm the license permits your use; run full profiling with the pinned source revision.
2. **00b / Fleet OR:** run all 84 eligible candidates, 5 seconds/case, seed 42.
3. **00c / Selection:** audit the qualifying OR run and freeze the manifest after human review. Do not silently remove difficult cases.
4. **00d–00f:** run objective, local-search and neural experiments as appropriate. For v0.7.4 use the neural section and follow the [selector protocol](selector_v074.md).

On Apple Silicon, set up the native environments (requires uv and Python 3.12):

```bash
JAX_PLATFORMS=cpu bash scripts/native_setup.sh
bash scripts/setup_mlx_graph.sh
.venv-mlx-graph/bin/python -u -m scripts.graph_mlx_smoke
unset JAX_PLATFORMS
GRAPH_BACKEND=mlx bash scripts/start_native.sh
```

Do not proceed if the numerical smoke fails. JAX CPU reference mode is available with `GRAPH_BACKEND=jax-cpu`; JAX MPS is not supported. Check `http://localhost:8000/fleet/neural/readiness`. Train compatible imitation and rollout checkpoints before the portfolio/selector experiments; keep the same frozen split, backend and relevant settings. The [archived upgrade instructions](https://github.com/schunsukesuzuki/global_vrp_sample_1/tree/v0.7.4) describe the original staged experiments; their local paths and existing artifacts are specific to that environment.

Keep external agent processing disabled unless separately authorized. Never publish raw inputs, evidence ZIPs or generated logs without reviewing the license and contents. UI maps are schematic, not actual road geometry.

Source references: [standard IO contract](https://github.com/routific/route-quality-benchmark/blob/main/docs/standard-io-contract.md), [schema](https://github.com/routific/route-quality-benchmark/blob/main/schema/instance.schema.json), [methodology](https://github.com/routific/route-quality-benchmark/blob/main/docs/methodology.md).
