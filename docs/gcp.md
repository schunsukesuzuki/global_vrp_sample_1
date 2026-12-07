# GCP deployment design (not deployed)

| Boundary | Service | Contract |
|---|---|---|
| UI | Cloud Storage + HTTPS load balancer / Firebase Hosting | static Vite dist |
| API | Cloud Run service | authenticated request; durable job status, not background process inside request |
| Orchestration | Workflows + Pub/Sub / Eventarc | versioned run IDs, retries and event-driven tasks |
| JAX training | Vertex AI Custom Training / GKE GPU | CUDA JAX or TPU-compatible operations; separately qualify device backend |
| OR | Cloud Run Jobs / Batch CPU | same matrix, PyVRP version and independent validator |
| LLM/VLM | Vertex AI Gemini or open-model custom endpoint | implement provider-specific request mapping; not assumed to be OpenAI identical |
| Candidate isolation | E2B only approved public data; private sandbox otherwise | no credentials or production network |
| Evidence | Cloud Storage versioned bucket + retention policy | manifests, code, checkpoint, route, evaluation evidence |
| Run state | Firestore | transactional lease/state, idempotent job submissions |
| AIOps | Cloud Monitoring, Cloud Trace, OpenTelemetry, Vertex model monitoring as applicable | latency, constraints, drift and resource use |

Delivery: push platform-specific containers to Artifact Registry; provision service accounts and private networking; use Secret Manager and workload identity. Refactor local files to GCS storage adapters and local threads to Workflows/Jobs. Compare CPU/GPU on frozen fixtures. Use canary and signed accepted manifest; rollback if a hard constraint, quality threshold, or latency SLO is violated. No production IaC or GCP credentials included.
