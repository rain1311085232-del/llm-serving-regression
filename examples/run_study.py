"""Run a serving experiment on one model snapshot and a loopback port."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from regression import capture, report, require, study_config, workload


def healthy(endpoint):
    try:
        with urlopen(endpoint + "/health", timeout=1) as response:
            return response.status == 200
    except (URLError, TimeoutError):
        return False


def wait_for_server(process, endpoint, log):
    deadline = time.monotonic() + 180
    while process.poll() is None and time.monotonic() < deadline:
        if healthy(endpoint):
            return
        time.sleep(1)
    raise RuntimeError(f"vLLM did not become ready. See {log}")


def run(options):
    plan = study_config(options.study)
    endpoint = f"http://127.0.0.1:{options.port}"
    require(not healthy(endpoint), f"already serving on {endpoint}")
    require((options.model / "config.json").is_file(), "expected a local model snapshot directory")
    options.output.mkdir(parents=True, exist_ok=False)
    data_file = options.output / "workload.jsonl"
    run_dir = options.output / "runs"
    workload(data_file, plan["requests"], plan["seed"])
    for repeat in range(1, plan["repeats"] + 1):
        order = ("baseline", "candidate") if repeat % 2 else ("candidate", "baseline")
        for variant in order:
            log = options.output / f"{variant}-{repeat}.log"
            server = plan["server"]
            command = [
                options.vllm, "serve", str(options.model), "--served-model-name", plan["model"],
                "--host", "127.0.0.1", "--port", str(options.port), *server["args"],
                server["variable"], str(server[variant]),
            ]
            environment = dict(os.environ, HF_HUB_OFFLINE="1")
            with log.open("x", encoding="utf-8") as handle:
                process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, env=environment)
                try:
                    wait_for_server(process, endpoint, log)
                    for rate in plan["rates"]:
                        path = capture(options.study, data_file, run_dir, variant, rate, repeat,
                                       endpoint, options.vllm, options.model)
                        print(path, flush=True)
                finally:
                    process.terminate()
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    report(options.study, run_dir, options.output / "report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="local copy of the pinned model snapshot")
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--vllm", default="vllm")
    options = parser.parse_args()
    try:
        run(options)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
