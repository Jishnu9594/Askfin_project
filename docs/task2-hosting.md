# Task 2 — Hosting Qwen for AskFfin on AWS

**Assumption:** self-host Qwen3-32B-Instruct AWQ 4-bit, 8k context, via an OpenAI-compatible API for bursty consumer chat. Prices are an `us-east-1` on-demand estimate; confirm with load test and current AWS quote.

## Architecture

```
Customer → CloudFront + WAF → ALB (2 AZs)
                              ├─ ECS/EKS: vLLM Qwen3-32B AWQ (g6e.2xlarge, AZ-a) ─┐
                              └─ ECS/EKS: vLLM Qwen3-32B AWQ (g6e.2xlarge, AZ-b) ─┤
                                                                                ▼
                                          LiteLLM gateway ─ Redis cache ─ OpenTelemetry/Langfuse
                                                │                           CloudWatch/Prometheus + DCGM
                                                └─ fallback: 2nd-region vLLM → Qwen3-8B AWQ → extractive policy
```

- **Inference:** vLLM with AWQ 4-bit weights, continuous batching, PagedAttention and prefix caching. Two baseline replicas (one per AZ) stay warm and survive AZ loss; autoscale to six on queue depth, KV-cache use and p95 time-to-first-token; scale in slowly.
- **Peaks:** pre-warm before campaigns; per-session concurrency limits; 429 + retry hints for low-priority traffic; Redis cache for repeated policy questions. Do not autoscale on GPU utilisation alone.
- **Fallback:** gateway timeouts, retries with jitter and circuit breaker; order: healthy replica/AZ → second-region vLLM → Qwen3-8B AWQ on `g6e.xlarge` → deterministic extractive policy/refusal. Policy questions fail closed to the exact clause, never a guess.
- **Monitoring/security:** vLLM queue depth, KV cache, TTFT, inter-token and e2e latency, tokens/s, 5xx/429; DCGM GPU memory/temperature/throttling; groundedness, refusal, fallback and cache-hit rates. Alert on SLO burn (p95 TTFT <1.5s, availability 99.9%, errors <0.5%) and run a groundedness/refusal canary each release. Private subnets, no public GPU ports, Secrets Manager/KMS, WAF limits, PII-redacted logs/traces.

## Monthly cost (on-demand, 730 h)

| Item | Assumption | Monthly |
|---|---|---:|
| Baseline GPU | 2 × `g6e.2xlarge` @ $2.242/h | $3,273 |
| Burst GPU | 4 × 100 h @ $2.242/h | $897 |
| ALB/WAF/CDN | moderate traffic | $80 |
| NAT, EBS, S3, logs | HA baseline | $250 |
| Redis + observability | managed cache/traces | $250 |
| **Total** | | **≈ $4,750** |

A 1-year Compute Savings Plan usually cuts baseline compute ~30–40%; Spot lowers burst further. One baseline + five burst reduces the fixed floor. Validate concurrency with a load test; at ~$4.8k/month, break-even is roughly 1–2 support agents or a small conversion lift.
