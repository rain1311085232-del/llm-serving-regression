"""Render the short-request latency comparison from validated run data."""

import argparse
from pathlib import Path
from statistics import median

from regression import read_pairs, study_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plan = study_config(options.study)
    results = list(read_pairs(options.study, options.runs))
    rates = [rate for rate, _ in results]
    gate_ms = plan["gates"]["short_p95_ms"]
    observed_ms = [metrics.short_p95_ms for _, pairs in results for pair in pairs for metrics in pair[1:3]
                   if metrics.short_p95_ms is not None]
    figure, axes = plt.subplots(figsize=(8.6, 4.8), layout="constrained")
    axes.set_title("Short requests under mixed prompt lengths", loc="left", fontweight="bold")
    axes.set_ylabel("P95 time to first token (ms)")
    axes.set_xlabel("Offered requests per second")
    axes.set_xticks(rates)
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(axis="y", color="#d9e3ee", linewidth=0.7)
    for index, (variant, color) in enumerate(zip(("baseline", "candidate"), ("#315c9a", "#c65b31")), 1):
        points = [[pair[index].short_p95_ms for pair in pairs if pair[index].short_p95_ms is not None]
                  for _, pairs in results]
        center = [median(values) if values else float("nan") for values in points]
        axes.plot(rates, center, "o-", color=color, label=plan["variants"][variant])
        for rate, values in zip(rates, points):
            if values:
                axes.vlines(rate, min(values), max(values), color=color, alpha=0.65, linewidth=2.5)
    axes.axhline(gate_ms, linestyle="--", color="#54616f", label="Latency gate")
    if observed_ms and max(gate_ms, max(observed_ms)) > 12 * min(gate_ms, min(observed_ms)):
        axes.set_yscale("log")
        axes.set_ylabel("P95 time to first token (ms, log scale)")
    else:
        axes.set_ylim(bottom=0)
    axes.legend(loc="upper left", frameon=False)
    evidence = "Measured" if plan["evidence"] == "measured" else "Illustrative fixture"
    figure.supxlabel(f"{evidence} · {plan['engine']} · dots = median, bars = min–max across runs",
                     fontsize=9, color="#54616f")
    options.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(options.output, dpi=160, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
