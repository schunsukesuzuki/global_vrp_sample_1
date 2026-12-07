# Validation record (generation environment)

- Python `compileall`: passed for app, worker, scripts, tests.
- `python -m pytest -q tests`: 6 passed, 1 skipped.
  - verifier accepts feasible routes and rejects missing/duplicate/invalid visits, capacity and time-window violations
  - exact enumeration on tiny case
  - LLM proposal schema parsing
  - Routific converter on a fabricated schema fixture (not actual dataset)
  - harness integration using a clearly identified fake solver, real verifier, saved evidence, GeoJSON, PNG and AIOps output
  - PyVRP adapter test skipped: PyVRP is not installed and dependency retrieval did not succeed in this environment
- Compose YAML parsed successfully; shell scripts supplied. Docker engine unavailable; no image build or Compose startup test. Frontend dependencies unavailable; React build untested.
- Apple Silicon / Metal, Flax/Optax policy training and Orbax restoration, MLX model inference, E2B credentials and sandbox network, real dataset import, and actual AWS/GCP deployments were not run. No performance results claimed.
- The first real verification on Mac should be `bash scripts/native_setup.sh`, then `docker compose run --rm api python -m pytest -q tests`, then demo, Metal mode, Agent mode. Do not interpret a successful mock integration as optimization performance.
