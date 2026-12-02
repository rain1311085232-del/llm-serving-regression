"""Generate a labeled report and optional chart inputs without a model server."""

import argparse
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from regression import digest, report, run_path, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=False)
    study = options.output / "study.json"
    runs = options.output / "runs"
    write_json(study, {
        "schema": 1, "title": "Mixed prompts: example acceptance report",
        "evidence": "fixture", "model": "illustrative-model", "revision": "fixture",
        "engine": "Synthetic timing fixture", "hardware": "No model server",
        "variants": {"baseline": "batch budget = 128", "candidate": "batch budget = 512"},
        "rates": [2, 6, 10], "requests": 32, "repeats": 2, "seed": 17,
        "short_max_tokens": 96, "long_min_tokens": 128,
        "gates": {"min_short_samples": 20, "short_p95_ms": 250,
                  "error_pct": 0, "min_output_tps_ratio": 0.95},
    })
    study_hash = digest(study)
    random_source = random.Random(17)
    for rate, baseline_ms, candidate_ms in [(2, 35, 40), (6, 160, 100), (10, 290, 250)]:
        for repeat in (1, 2):
            for variant, latency in (("baseline", baseline_ms), ("candidate", candidate_ms)):
                rows = [
                    [32 if index % 4 else 375, 16, round(latency * random_source.uniform(0.6, 1.2), 3), False]
                    for index in range(32)
                ]
                write_json(run_path(runs, rate, variant, repeat), {
                    "study_sha256": study_hash, "workload_sha256": "illustrative-fixture-v1",
                    "variant": variant, "rate": rate, "repeat": repeat,
                    "duration_s": 32 / rate + 0.25, "requests": rows,
                })
    result = options.output / "report.md"
    report(study, runs, result)
    print(result)


if __name__ == "__main__":
    main()
