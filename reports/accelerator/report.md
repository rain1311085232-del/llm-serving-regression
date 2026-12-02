# Mixed prompt lengths and batch-token budget

**Evidence: MEASURED**

vLLM 0.21-based build · Single DCU accelerator, FP16, standard GPU worker · HuggingFaceTB/SmolLM2-135M-Instruct @ `ee72e5415c002e8fc0566a191a07c0b2b708875a`

Baseline: max_num_batched_tokens=128. Candidate: max_num_batched_tokens=512.

Candidate gates: short-request P95 TTFT ≤ 500 ms, errors ≤ 0%, output tokens/s ≥ 95% of the paired baseline, at least 64 successful short requests per run.

| Offered req/s | Pair | Short n B→C | Short P95 ms B→C | Output tok/s B→C | Errors % B→C | Decision |
|---:|---:|---:|---:|---:|---:|:---|
| 8 | 1 | 72 → 72 | 413.7 → 115.4 | 121.7 → 121.8 | 0.0 → 0.0 | PASS (all gates satisfied) |
| 8 | 2 | 72 → 72 | 409.9 → 125.7 | 121.8 → 121.9 | 0.0 → 0.0 | PASS (all gates satisfied) |
| 32 | 1 | 72 → 72 | 5306.7 → 4078.0 | 172.1 → 202.9 | 0.0 → 0.0 | FAIL (short-request P95 TTFT) |
| 32 | 2 | 72 → 72 | 5257.7 → 4107.0 | 173.3 → 202.0 | 0.0 → 0.0 | FAIL (short-request P95 TTFT) |

## Decisions by load

- **8 req/s: PASS.** Candidate median of run P95s: 120.5 ms.
- **32 req/s: FAIL.** Candidate median of run P95s: 4092.5 ms.

P95 uses nearest rank over successful short requests within each run. Errors use all attempted requests. Output tokens/s uses the full benchmark duration. The reported median summarizes run-level P95s. Mixed pair decisions are inconclusive.
