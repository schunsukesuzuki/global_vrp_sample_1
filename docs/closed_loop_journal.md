# Closed-loop R&D journal — v0.3

## Goal
Capture the *decision process*, not merely the winning algorithm. A human can judge whether a hypothesis followed from available evidence, whether the experiment could falsify it, and whether the next action is justified. Keep negative results and interrupted work.

## Two loops
1. **Within run:** fixed comparison or Agent proposal → freeze code/requirements → evaluate each NA case → deterministic scientific gate → model advice (Agent mode) → retain incumbent or adopt strict improvement → record next direction → next proposal. Per-case errors are preserved; no invalid candidate becomes incumbent. EU holdout is evaluated after selection and is not fed to the next proposal in that run.
2. **Across versions:** release/source fingerprint → run/parent ID → observed results → human review → optional next hypothesis pre-registration → new run or manually implemented release. Changes to algorithms, data conversion, evaluation or infrastructure should be explicitly identified in release notes. This is a human-governed outer loop, not an autonomous application-rewriting agent. Human notes do not silently mutate the algorithm, requirements or evaluation.

## Event model
SQLite event table: sequence, event key (optional idempotency key), recorded UTC, app version, run ID, iteration, kind, origin, JSON payload. Each insert commits independently. `recorded_at` is registration time, not an inferred historical occurrence time. The API never updates/deletes events. No external authentication, multi-worker support or tamper-proof guarantee; use local single-process Compose. Version fingerprints include source/configuration files but never `.env` or credentials. Preserve database and evidence artifacts across upgrades. For consistent database backups use SQLite backup or stop API before copying database and associated sidecars. Existing legacy runs without a known version use `legacy-unknown`; no fictional plan is supplied.

| Stage | Evidence |
|---|---|
| Before run | version, build hash, parent, user hypothesis, config, fixed requirements and split hashes |
| Before loop | hypothesis, falsification condition, incumbent |
| Proposal | prompt, raw model response, model, parsed algorithm, diff/source hashes |
| Evaluation | case start/result, warm start info, constraints, budget, reference gap, errors |
| Decision | gate, score, comparison against incumbent and OR, retained candidate, next direction |
| Review | model advisory response or error; human verdict/rationale/next hypothesis referencing event ID |
| Terminal | selected result, holdout metrics, AIOps, failure/interrupt reason |

`loop_summary.json` is the per-iteration projection. SQLite is authoritative for the timeline, including failed attempts. Full code/diff and checkpoints stay in the run artifact folder. Human feedback stays separate from scientific decision, even if the reviewer disagrees. Subsequent human reviews are appended, not overwritten. Historical evidence summaries from supplied v0.1/v0.2 archives are registered with archive SHA256 and clear retrospective origin. Original archive data and models are not re-bundled.

## Scientific caveats
Do not compare raw scores across changed datasets or budgets. A zero improvement does not mean no effect on time-to-target. A reused EU holdout is no longer a fresh test set. v0.2 case pb-0065 failed feasibility under imported constraints; whether original source fleet semantics differ is unresolved. v0.3 only adds history/decision auditability and per-case error retention; it does not fix the converter, add a feasibility gate, or improve the model. The journal stores human-supplied hypotheses without enforcing them automatically. Model reviews are advice, not independent evidence.

## Operations
UI polls /journal; select version, run and all stages/decisions. Export all history via /journal/export?format=md or jsonl; /journal?run_id=... filters to one run. /journal/reviews appends a human review. The original run ZIP endpoint adds development_journal.md and development_journal.jsonl. Never delete artifacts/ when overlaying a release. API restart marks nonterminal status interrupted; no auto-resume. Production-scale implementation would need auth, pagination/retention, remote immutable evidence storage and multi-worker concurrency design.
