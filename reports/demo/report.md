# Mixed prompts: example acceptance report

**Evidence: ILLUSTRATIVE FIXTURE**

Synthetic timing fixture · No model server · illustrative-model @ `fixture`

Baseline: batch budget = 128. Candidate: batch budget = 512.

Candidate gates: short-request P95 TTFT ≤ 250 ms, errors ≤ 0%, output tokens/s ≥ 95% of the paired baseline, at least 20 successful short requests per run.

| Offered req/s | Pair | Short n B→C | Short P95 ms B→C | Output tok/s B→C | Errors % B→C | Decision |
|---:|---:|---:|---:|---:|---:|:---|
| 2 | 1 | 24 → 24 | 41.2 → 47.0 | 31.5 → 31.5 | 0.0 → 0.0 | PASS (all gates satisfied) |
| 2 | 2 | 24 → 24 | 41.2 → 45.4 | 31.5 → 31.5 | 0.0 → 0.0 | PASS (all gates satisfied) |
| 6 | 1 | 24 → 24 | 185.3 → 114.4 | 91.7 → 91.7 | 0.0 → 0.0 | PASS (all gates satisfied) |
| 6 | 2 | 24 → 24 | 187.8 → 115.9 | 91.7 → 91.7 | 0.0 → 0.0 | PASS (all gates satisfied) |
| 10 | 1 | 24 → 24 | 332.2 → 292.7 | 148.4 → 148.4 | 0.0 → 0.0 | FAIL (short-request P95 TTFT) |
| 10 | 2 | 24 → 24 | 330.7 → 282.8 | 148.4 → 148.4 | 0.0 → 0.0 | FAIL (short-request P95 TTFT) |

## Decisions by load

- **2 req/s: PASS.** Candidate median of run P95s: 46.2 ms.
- **6 req/s: PASS.** Candidate median of run P95s: 115.1 ms.
- **10 req/s: FAIL.** Candidate median of run P95s: 287.7 ms.

P95 uses nearest rank over successful short requests within each run. Errors use all attempted requests. Output tokens/s uses the full benchmark duration. The reported median summarizes run-level P95s. Mixed pair decisions are inconclusive.
