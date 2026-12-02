"""Capture detailed vLLM benchmarks and evaluate paired serving changes."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tempfile


VARIANTS = ("baseline", "candidate")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, minimum):
    return type(value) in (int, float) and math.isfinite(value) and value >= minimum


def p95(values):
    """Nearest rank within one run, with no percentile pooling."""
    return sorted(values)[math.ceil(len(values) * 0.95) - 1] if values else None


def study_config(path):
    plan = read_json(path)
    require(plan["schema"] == 1, "unsupported study schema")
    require(plan["evidence"] in ("measured", "fixture"), "invalid evidence type")
    for key in ("title", "model", "revision", "engine", "hardware"):
        require(isinstance(plan[key], str) and plan[key].strip(), f"missing {key}")
        require("\n" not in plan[key] and "|" not in plan[key], f"invalid {key}")
    require(set(plan["variants"]) == set(VARIANTS), "expected baseline and candidate")
    require(plan["variants"]["baseline"] != plan["variants"]["candidate"],
            "baseline and candidate must differ")
    rates = plan["rates"]
    require(rates and all(finite(rate, 0) and rate > 0 for rate in rates),
            "rates must be finite and positive")
    require(len(rates) == len(set(rates)), "duplicate rates")
    for key in ("requests", "repeats", "short_max_tokens", "long_min_tokens"):
        require(type(plan[key]) is int and plan[key] > 0, f"invalid {key}")
    require(plan["short_max_tokens"] < plan["long_min_tokens"], "overlapping cohorts")
    require(type(plan["seed"]) is int and 0 <= plan["seed"] < 2**32, "invalid seed")
    gates = plan["gates"]
    require(type(gates["min_short_samples"]) is int and 1 <= gates["min_short_samples"] <= plan["requests"],
            "invalid minimum number of short requests")
    require(finite(gates["short_p95_ms"], 0) and gates["short_p95_ms"] > 0, "invalid latency limit")
    require(finite(gates["error_pct"], 0) and gates["error_pct"] <= 100, "invalid error limit")
    require(finite(gates["min_output_tps_ratio"], 0), "invalid throughput ratio")
    return plan


def run_path(directory, rate, variant, repeat):
    return directory / f"rps-{float(rate)}" / f"{variant}-{repeat}.json"


def workload(path, requests, seed):
    """Use varied synthetic incident notes to avoid repeating complete prefixes."""
    require(requests >= 8, "workload needs at least eight requests")
    rng = random.Random(seed)
    nouns = ["gateway", "router", "agent", "switch", "service", "worker"]
    actions = ["retried", "dropped", "queued", "parsed", "logged", "forwarded"]
    rows = []
    for index in range(requests):
        note = f"Case {rng.randrange(100000, 10000000)}. "
        if index % 4 == 0:
            for _ in range(64):
                note += f"The {rng.choice(nouns)} {rng.choice(actions)} {rng.randrange(2, 99)} events. "
        else:
            note += f"The {rng.choice(nouns)} {rng.choice(actions)} an event after restart. "
        note += "Provide a brief status summary."
        rows.append(json.dumps({"prompt": note, "output_tokens": 16}))
    rng.shuffle(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(rows) + "\n")


def normalize(raw, plan, rate):
    require(raw["model_id"] == plan["model"], "benchmark model differs from study")
    require(raw["request_rate"] == rate, "benchmark rate differs from study")
    require(raw["backend"] == "openai" and raw["burstiness"] == 1.0
            and raw["max_concurrency"] is None and "ramp_up_strategy" not in raw,
            "benchmark traffic settings differ from study")
    fields = ("input_lens", "output_lens", "ttfts", "errors")
    require(all(len(raw[key]) == plan["requests"] for key in fields),
            "detailed result does not contain the expected request count")
    require(all(isinstance(error, str) for error in raw["errors"]), "invalid vLLM errors array")
    requests = [
        [prompt_tokens, tokens, seconds * 1000 if not error else None, bool(error)]
        for prompt_tokens, tokens, seconds, error in zip(*(raw[key] for key in fields))
    ]
    require(sum(not row[3] for row in requests) == raw["completed"],
            "vLLM completion count disagrees with request errors")
    return {"duration_s": raw["duration"], "requests": requests}


def capture(plan_path, dataset, directory, variant, rate, repeat, base_url, executable, tokenizer):
    plan = study_config(plan_path)
    plan_hash = digest(plan_path)
    require(plan["evidence"] == "measured", "capture requires a measured study")
    require(rate in plan["rates"] and 1 <= repeat <= plan["repeats"], "run is outside study")
    dataset_hash = digest(dataset)
    with dataset.open(encoding="utf-8") as handle:
        output_lengths = [json.loads(line)["output_tokens"] for line in handle if line.strip()]
    require(len(output_lengths) == plan["requests"], "workload line count differs from the study")
    require(all(type(length) is int and length > 0 for length in output_lengths),
            "each prompt must specify a positive output token count")
    destination = run_path(directory, rate, variant, repeat)
    require(not destination.exists(), f"run already recorded: {destination}")
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        subprocess.run([
            executable, "bench", "serve", "--backend", "openai", "--endpoint", "/v1/completions",
            "--base-url", base_url, "--model", plan["model"], "--tokenizer", str(tokenizer),
            "--dataset-name", "custom",
            "--dataset-path", str(dataset), "--num-prompts", str(plan["requests"]),
            "--no-oversample", "--skip-chat-template", "--disable-shuffle", "--custom-output-len", "-1",
            "--seed", str(plan["seed"]), "--request-rate", str(rate), "--burstiness", "1",
            "--num-warmups", "4", "--ignore-eos", "--temperature", "0", "--disable-tqdm",
            "--save-result", "--save-detailed",
            "--result-dir", temporary, "--result-filename", "result.json",
        ], check=True)
        raw = read_json(Path(temporary) / "result.json")
    require(digest(dataset) == dataset_hash, "workload changed during capture")
    require(digest(plan_path) == plan_hash, "study changed during capture")
    result = normalize(raw, plan, rate)
    require(all(failed or tokens == expected
                for (_, tokens, _, failed), expected in zip(result["requests"], output_lengths)),
            "successful responses must match the requested output-token counts")
    result.update({"study_sha256": plan_hash, "workload_sha256": dataset_hash,
                   "variant": variant, "rate": rate, "repeat": repeat})
    summarize(result, plan)
    write_json(destination, result)
    return destination


@dataclass(frozen=True)
class Metrics:
    short_p95_ms: float | None
    short_samples: int
    error_pct: float
    output_tps: float


def summarize(run, plan):
    rows = run["requests"]
    duration = run["duration_s"]
    require(len(rows) == plan["requests"], "incomplete request array")
    require(finite(duration, 0) and duration > 0, "invalid benchmark duration")
    short, long, errors, tokens, latencies = 0, 0, 0, 0, []
    for prompt_tokens, output_tokens, ttft_ms, failed in rows:
        require(type(prompt_tokens) is int and prompt_tokens > 0, "invalid prompt length")
        require(type(output_tokens) is int and output_tokens >= 0 and type(failed) is bool,
                "invalid output count or failure status")
        is_short = prompt_tokens <= plan["short_max_tokens"]
        if is_short:
            short += 1
        elif prompt_tokens >= plan["long_min_tokens"]:
            long += 1
        else:
            raise ValueError("a prompt falls outside the declared short and long cohorts")
        if failed:
            require(output_tokens == 0 and ttft_ms is None, "failure contains successful measurements")
            errors += 1
        else:
            require(output_tokens > 0 and finite(ttft_ms, 0) and ttft_ms > 0,
                    "a successful request has no streaming TTFT or output tokens")
            tokens += output_tokens
            if is_short:
                latencies.append(ttft_ms)
    require(short and long, "study requires both prompt cohorts")
    return Metrics(p95(latencies), len(latencies), errors * 100 / len(rows), tokens / duration)


def gate(baseline, candidate, limits):
    if candidate.error_pct > limits["error_pct"]:
        return "FAIL", "error rate"
    if candidate.short_samples < limits["min_short_samples"] or baseline.short_samples < limits["min_short_samples"]:
        return "INCONCLUSIVE", "too few successful short requests"
    if baseline.error_pct > limits["error_pct"]:
        return "INCONCLUSIVE", "baseline error rate"
    if candidate.short_p95_ms > limits["short_p95_ms"]:
        return "FAIL", "short-request P95 TTFT"
    if candidate.output_tps < baseline.output_tps * limits["min_output_tps_ratio"]:
        return "FAIL", "output throughput"
    return "PASS", "all gates satisfied"


def read_pairs(plan_path, directory):
    plan, plan_hash = study_config(plan_path), digest(plan_path)
    workload_hash, prompt_lens = None, None
    for rate in sorted(plan["rates"]):
        pairs = []
        for repeat in range(1, plan["repeats"] + 1):
            metrics = []
            for variant in VARIANTS:
                path = run_path(directory, rate, variant, repeat)
                run = read_json(path)
                expected = (plan_hash, rate, variant, repeat)
                actual = tuple(run[key] for key in ("study_sha256", "rate", "variant", "repeat"))
                require(actual == expected, f"run metadata mismatch: {path.name}")
                if workload_hash is None:
                    workload_hash = run["workload_sha256"]
                    prompt_lens = [row[0] for row in run["requests"]]
                require(run["workload_sha256"] == workload_hash, "workload fingerprint mismatch")
                require([row[0] for row in run["requests"]] == prompt_lens,
                        "prompt lengths or ordering changed")
                metrics.append(summarize(run, plan))
            status, reason = gate(*metrics, plan["gates"])
            pairs.append((repeat, *metrics, status, reason))
        yield rate, pairs


def display_metric(value):
    return "—" if value is None else f"{value:.1f}"


def report(plan_path, directory, output):
    plan = study_config(plan_path)
    label = "ILLUSTRATIVE FIXTURE" if plan["evidence"] == "fixture" else "MEASURED"
    baseline, candidate = (plan["variants"][name] for name in VARIANTS)
    limits = plan["gates"]
    lines = [
        f"# {plan['title']}", "", f"**Evidence: {label}**", "",
        f"{plan['engine']} · {plan['hardware']} · {plan['model']} @ `{plan['revision']}`",
        "", f"Baseline: {baseline}. Candidate: {candidate}.",
        "", f"Candidate gates: short-request P95 TTFT ≤ {limits['short_p95_ms']} ms, "
        f"errors ≤ {limits['error_pct']}%, output tokens/s ≥ {limits['min_output_tps_ratio']:.0%} "
        f"of the paired baseline, at least {limits['min_short_samples']} successful short requests per run.",
        "", "| Offered req/s | Pair | Short n B→C | Short P95 ms B→C | Output tok/s B→C | Errors % B→C | Decision |",
        "|---:|---:|---:|---:|---:|---:|:---|",
    ]
    decisions = []
    passed = True
    for rate, pairs in read_pairs(plan_path, directory):
        statuses = set()
        for repeat, before, after, status, reason in pairs:
            statuses.add(status)
            lines.append(
                f"| {rate:g} | {repeat} | {before.short_samples} → {after.short_samples} | "
                f"{display_metric(before.short_p95_ms)} → {display_metric(after.short_p95_ms)} | "
                f"{before.output_tps:.1f} → {after.output_tps:.1f} | "
                f"{before.error_pct:.1f} → {after.error_pct:.1f} | {status} ({reason}) |"
            )
        decision = statuses.pop() if len(statuses) == 1 else "INCONCLUSIVE"
        passed = passed and decision == "PASS"
        observed = [after.short_p95_ms for _, _, after, _, _ in pairs if after.short_p95_ms is not None]
        decisions.append(f"- **{rate:g} req/s: {decision}.** Candidate median of run P95s: "
                         f"{display_metric(median(observed) if observed else None)} ms.")
    lines.extend(["", "## Decisions by load", "", *decisions, "",
                  "P95 uses nearest rank over successful short requests within each run. "
                  "Errors use all attempted requests. Output tokens/s uses the full benchmark duration. "
                  "The reported median summarizes run-level P95s. Mixed pair decisions are inconclusive.", ""])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    generator = subcommands.add_parser("workload")
    generator.add_argument("--output", type=Path, required=True)
    generator.add_argument("--requests", type=int, default=96)
    generator.add_argument("--seed", type=int, default=17)
    collector = subcommands.add_parser("capture")
    reviewer = subcommands.add_parser("report")
    for command in (collector, reviewer):
        command.add_argument("--study", type=Path, required=True)
        command.add_argument("--runs", type=Path, required=True)
    collector.add_argument("--dataset", type=Path, required=True)
    collector.add_argument("--variant", choices=VARIANTS, required=True)
    collector.add_argument("--rate", type=float, required=True)
    collector.add_argument("--repeat", type=int, required=True)
    collector.add_argument("--base-url", default="http://127.0.0.1:8000")
    collector.add_argument("--vllm", default="vllm")
    collector.add_argument("--tokenizer", type=Path, required=True,
                           help="local tokenizer snapshot for the model revision in the study")
    reviewer.add_argument("--output", type=Path, required=True)
    reviewer.add_argument("--check", action="store_true",
                          help="exit 1 when any load point fails or is inconclusive")
    options = parser.parse_args()
    try:
        if options.command == "workload":
            workload(options.output, options.requests, options.seed)
        elif options.command == "capture":
            print(capture(options.study, options.dataset, options.runs, options.variant,
                          options.rate, options.repeat, options.base_url, options.vllm, options.tokenizer))
        else:
            passed = report(options.study, options.runs, options.output)
            print(options.output)
            if options.check and not passed:
                return 1
    except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
