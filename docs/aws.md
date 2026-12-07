# AWS deployment design (not deployed)

| Boundary | Service | Contract |
|---|---|---|
| UI | S3 + CloudFront (private origin) | static Vite dist; API via authenticated origin |
| API | ECS Fargate + ALB | FastAPI jobs API; replace in-memory thread with persistent run status |
| Orchestration | Step Functions + EventBridge | run ID, immutable spec/data/seed hash; retry idempotently |
| JAX training | AWS Batch GPU / EKS GPU | same Flax/Optax policy with CUDA-compatible pinned JAX; no Metal |
| OR | AWS Batch CPU | same PyVRP build and independent evaluator |
| LLM/VLM | Bedrock Converse / self-hosted open weights on GPU | implement chat adapter; Bedrock is not identical to OpenAI HTTP endpoint |
| Candidate isolation | E2B with public/approved data only; private sandbox for sensitive data | no cloud credentials in generated code |
| Evidence | S3 versioned + Object Lock, KMS | manifests, checkpoints, diffs, metrics, report; separate evaluator role |
| Run state | DynamoDB | conditional writes by run ID; durable state and leases |
| AIOps | CloudWatch / X-Ray / OpenTelemetry | queue delay, gate failures, drift, latency, GPU/CPU budget |

Delivery: build architecture-specific image (ECR); create IAM roles restricted to run prefix, secrets in Secrets Manager; provision private networking and service endpoints; add Batch job definitions, Step Functions tasks for train/evaluate/holdout/report; replace disk artifact operations with S3 adapter and durable status store. Enforce least privilege; no Docker socket, no unrestricted candidate execution. Test on frozen fixture with CPU and GPU; record compilation separately and compare numerical tolerance; deploy canary; roll back to accepted manifest and previous model version. Fail closed on missing evidence or feasibility checks. No production IaC or AWS credentials included.
