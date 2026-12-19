#!/usr/bin/env python3
"""Launch or resume the complete evolutionary-discovery experiment."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from counterfactual import run_counterfactual
from distillation import distill_and_evaluate
from evolution import evolve_all, final_evaluation
from experiment import (
    CONFIG,
    ORIGINAL_ENVIRONMENTS,
    RESULTS,
    atomic_json,
    benchmark_workers,
    prepare_baselines,
    prepare_maps,
    validate_original,
)
from policy import initial_population


def require_original_data():
    missing = []
    for seed in (0, 499, 500, 999):
        directory = ORIGINAL_ENVIRONMENTS / f"seed_{seed}"
        if seed < 500 and not (directory / "map.png").exists():
            missing.append(str(directory / "map.png"))
        if not (directory / "source_baseline_metrics.json").exists():
            missing.append(str(directory / "source_baseline_metrics.json"))
    if missing:
        raise RuntimeError("missing original reference files: " + ", ".join(missing))


def selected_workers(override=None):
    if override:
        return int(override)
    path = RESULTS / "audit" / "worker_benchmark.json"
    if path.exists():
        return int(json.loads(path.read_text())["selected_workers"])
    return int(CONFIG["execution"]["default_workers"])


def run_preflight(worker_override=None):
    require_original_data()
    checks = validate_original()
    population = initial_population(int(CONFIG["evolution"]["seeds"][0]), int(CONFIG["evolution"]["population"]))
    if worker_override:
        benchmark = {"selected_workers": int(worker_override), "override": True}
        atomic_json(RESULTS / "audit" / "worker_benchmark.json", benchmark)
    else:
        benchmark = benchmark_workers(population, CONFIG["execution"]["worker_candidates"])
    manifest = {
        "started_unix": time.time(),
        "host": platform.node(),
        "python": sys.version,
        "numpy": np.__version__,
        "selected_workers": benchmark["selected_workers"],
        "validated_original_scenarios": len(checks),
        "config": CONFIG,
    }
    atomic_json(RESULTS / "audit" / "run_manifest.json", manifest)
    return int(benchmark["selected_workers"])


def pilot(workers):
    print(f"selected workers={workers}", flush=True)
    print(json.dumps(prepare_maps(workers), indent=2), flush=True)
    print(json.dumps(prepare_baselines(workers), indent=2), flush=True)
    summary = run_counterfactual(workers)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def status():
    paths = {
        "manifest": RESULTS / "audit" / "run_manifest.json",
        "worker_benchmark": RESULTS / "audit" / "worker_benchmark.json",
        "baseline_summary": RESULTS / "baselines" / "summary.json",
        "counterfactual_summary": RESULTS / "counterfactual" / "summary.json",
        "evolution_summary": RESULTS / "evolution" / "runs_summary.json",
        "final_summary": RESULTS / "final" / "summary.json",
        "distillation_summary": RESULTS / "distillation" / "summary.json",
    }
    output = {}
    for name, path in paths.items():
        output[name] = json.loads(path.read_text()) if path.exists() else None
    print(json.dumps(output, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["preflight", "maps", "baselines", "counterfactual", "pilot", "evolution", "final", "distill", "all", "status"],
        default="all",
    )
    parser.add_argument("--workers", type=int, default=None, help="Explicitly override the measured worker count")
    args = parser.parse_args()
    if args.phase == "status":
        status()
        return
    require_original_data()
    workers = selected_workers(args.workers)
    if args.phase in {"preflight", "pilot", "all"}:
        workers = run_preflight(args.workers)
        if args.phase == "preflight":
            return
    if args.phase == "maps":
        print(json.dumps(prepare_maps(workers), indent=2))
        return
    if args.phase == "baselines":
        prepare_maps(workers)
        print(json.dumps(prepare_baselines(workers), indent=2))
        return
    if args.phase == "counterfactual":
        summary = run_counterfactual(workers)
        print(json.dumps(summary, indent=2))
        return
    if args.phase in {"pilot", "all"}:
        summary = pilot(workers)
        if args.phase == "pilot":
            return
        if not summary["proceed_to_evolution"]:
            print("Counterfactual go/no-go criterion failed; evolution was not started.", flush=True)
            return
    if args.phase == "evolution":
        print(json.dumps(evolve_all(workers), indent=2))
        return
    if args.phase == "final":
        print(json.dumps(final_evaluation(workers), indent=2))
        return
    if args.phase == "distill":
        print(json.dumps(distill_and_evaluate(workers), indent=2))
        return
    if args.phase == "all":
        print(json.dumps(evolve_all(workers), indent=2), flush=True)
        print(json.dumps(final_evaluation(workers), indent=2), flush=True)
        print(json.dumps(distill_and_evaluate(workers), indent=2), flush=True)


if __name__ == "__main__":
    main()
