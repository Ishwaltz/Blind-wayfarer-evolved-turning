"""Shared scenario, map, evaluation and ranking operations."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from PIL import Image

from controllers import AdaptiveForestPledgeAgent, ForestPledgeAgent
from policy import ConstantSelector, RecurrentPolicy
from simulator_core import FastSimulation


ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "configs/earlier_search.json").read_text())
DATA = ROOT / "data/earlier"
MAPS = DATA / "maps"
ORIGINAL_ENVIRONMENTS = DATA / "original_environments"
RESULTS = ROOT / "results/reruns/earlier_search"
HORIZON = int(CONFIG["horizon_control_cycles"])
CONTROL_HZ = int(CONFIG["control_frequency_hz"])
METRES_PER_PIXEL = float(CONFIG["metres_per_pixel"])


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
        handle.flush()


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open() as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise RuntimeError(f"invalid JSON at {path}:{number}") from error
    return rows


def split_layouts(split):
    spec = CONFIG["splits"][split]
    return range(int(spec["start_layout"]), int(spec["start_layout"]) + int(spec["layouts"]))


def scenarios(split):
    return [(split, layout, trial) for layout in split_layouts(split) for trial in range(2)]


def scenario_key(split, layout, trial):
    return f"{split}:{int(layout)}:{int(trial)}"


def map_path(split, layout, trial):
    if split == "original_test":
        # Layout maps are identical between the two saved noise trials.
        return ORIGINAL_ENVIRONMENTS / f"seed_{int(layout)}" / "map.png"
    return MAPS / f"layout_{int(layout):05d}" / "map.png"


def source_metrics_path(layout, trial):
    seed = int(layout) + 500 * int(trial)
    return ORIGINAL_ENVIRONMENTS / f"seed_{seed}" / "source_baseline_metrics.json"


def noise_seed(layout, trial):
    return 100000 + 2 * int(layout) + int(trial)


def generate_map(layout):
    """Generate one public Blind-Wayfarer wall layout deterministically."""
    destination = MAPS / f"layout_{int(layout):05d}"
    image_path = destination / "map.png"
    metadata_path = destination / "metadata.json"
    if image_path.exists() and metadata_path.exists():
        return str(image_path)
    destination.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import maze_generator

    random.seed(int(layout))
    np.random.seed(int(layout))
    maze_generator.plot_recursive_lines()
    figure = plt.gcf()
    temporary = image_path.with_suffix(".tmp.png")
    figure.savefig(temporary)
    plt.close(figure)
    with Image.open(temporary) as image:
        if image.size != (1000, 1000):
            raise RuntimeError(f"layout {layout} has unexpected size {image.size}")
        digest = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
    temporary.replace(image_path)
    atomic_json(metadata_path, {"layout": int(layout), "environment_seed": int(layout), "rgb_sha256": digest})
    return str(image_path)


def prepare_maps(workers):
    required = []
    for split in ("training", "validation", "new_test"):
        required.extend(split_layouts(split))
    missing = [layout for layout in required if not (MAPS / f"layout_{layout:05d}" / "metadata.json").exists()]
    if not missing:
        return {"maps": len(required), "generated": 0}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(generate_map, layout): layout for layout in missing}
        for count, future in enumerate(as_completed(futures), 1):
            future.result()
            if count % 100 == 0 or count == len(futures):
                print(f"maps {count}/{len(futures)}", flush=True)
    return {"maps": len(required), "generated": len(missing)}


def run_episode(split, layout, trial, selector=None, record_decisions=False):
    seed = noise_seed(layout, trial)
    random.seed(seed)
    np.random.seed(seed)
    simulation = FastSimulation(map_path(split, layout, trial))
    if selector is None:
        agent = ForestPledgeAgent(simulation)
    else:
        agent = AdaptiveForestPledgeAgent(simulation, selector, record_decisions=record_decisions)
    termination = "iteration_limit"
    iterations = 0
    for iteration in range(HORIZON):
        agent.step()
        iterations = iteration + 1
        if simulation.robot_y < 0:
            termination = "destination_line"
            break
        if simulation.robot_x < 0 or simulation.robot_x > simulation.WIDTH or simulation.robot_y > simulation.HEIGHT:
            termination = "boundary_exit"
            break
        if simulation.get_path_length() > 20000:
            termination = "path_cap"
            break
    success = termination in {"destination_line", "boundary_exit"}
    boundary_adjustment = max(0, int(simulation.robot_y)) if termination == "boundary_exit" else 0
    result = {
        "split": split,
        "layout": int(layout),
        "trial": int(trial),
        "noise_seed": seed,
        "success": bool(success),
        "termination": termination,
        "control_cycles": iterations,
        "simulated_time_s": iterations / CONTROL_HZ,
        "raw_path_px": float(simulation.path_length),
        "path_length_m": (int(simulation.path_length) + boundary_adjustment) * METRES_PER_PIXEL if success else None,
        "final_x": float(simulation.robot_x),
        "final_y": float(simulation.robot_y),
        "final_angle": float(simulation.robot_angle),
        "recovery_pivots": int(getattr(agent, "pivot_count", 0)),
    }
    return result, getattr(agent, "decisions", [])


def baseline_worker(scenario):
    split, layout, trial = scenario
    result, _ = run_episode(split, layout, trial)
    if split == "original_test":
        expected = json.loads(source_metrics_path(layout, trial).read_text())
        exact = (
            result["termination"] == expected["termination"]
            and result["control_cycles"] == int(expected["iterations"])
            and abs(result["raw_path_px"] - float(expected["raw_travel_px"])) < 1e-9
        )
        if not exact:
            raise AssertionError(
                f"original mismatch layout={layout} trial={trial}: {result} versus {expected}"
            )
        result["source_exact_match"] = True
    return result


def baseline_path(split):
    return RESULTS / "baselines" / f"{split}.jsonl"


def load_baselines(split=None):
    chosen = [split] if split else list(CONFIG["splits"])
    rows = []
    for name in chosen:
        rows.extend(read_jsonl(baseline_path(name)))
    return {scenario_key(row["split"], row["layout"], row["trial"]): row for row in rows}


def prepare_baselines(workers):
    summary = {}
    for split in CONFIG["splits"]:
        path = baseline_path(split)
        existing = load_baselines(split)
        pending = [item for item in scenarios(split) if scenario_key(*item) not in existing]
        started = time.perf_counter()
        if pending:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(baseline_worker, item): item for item in pending}
                for count, future in enumerate(as_completed(futures), 1):
                    append_jsonl(path, future.result())
                    if count % 200 == 0 or count == len(futures):
                        print(f"baseline {split} {count}/{len(futures)}", flush=True)
        rows = list(load_baselines(split).values())
        summary[split] = {
            "scenarios": len(rows),
            "successes": sum(row["success"] for row in rows),
            "elapsed_s": time.perf_counter() - started,
        }
    atomic_json(RESULTS / "baselines" / "summary.json", summary)
    return summary


def validate_original(sample_count=40):
    checks = []
    candidates = scenarios("original_test")
    indices = np.linspace(0, len(candidates) - 1, sample_count, dtype=int)
    for index in indices:
        split, layout, trial = candidates[int(index)]
        baseline = baseline_worker((split, layout, trial))
        constant, decisions = run_episode(split, layout, trial, ConstantSelector(30), record_decisions=True)
        fields = ("success", "termination", "control_cycles", "raw_path_px", "final_x", "final_y", "final_angle")
        if any(abs(baseline[field] - constant[field]) > 1e-9 if isinstance(baseline[field], float) else baseline[field] != constant[field] for field in fields):
            raise AssertionError((baseline, constant))
        checks.append({"layout": layout, "trial": trial, "exact": True, "recovery_pivots": len(decisions)})
    atomic_json(RESULTS / "audit" / "simulator_validation.json", checks)
    return checks


_WORKER_GENOMES = None


def population_initializer(genomes):
    global _WORKER_GENOMES
    _WORKER_GENOMES = np.asarray(genomes, dtype=np.float32)


def population_worker(scenario):
    split, layout, trial = scenario
    output = np.zeros((len(_WORKER_GENOMES), 4), dtype=np.float64)
    for index, genome in enumerate(_WORKER_GENOMES):
        result, _ = run_episode(split, layout, trial, RecurrentPolicy(genome))
        output[index] = (
            float(result["success"]),
            float(result["control_cycles"]),
            float(result["raw_path_px"]),
            float(result["recovery_pivots"]),
        )
    return int(layout), int(trial), output


def evaluate_population(genomes, scenario_batch, workers):
    records = {}
    with ProcessPoolExecutor(
        max_workers=workers, initializer=population_initializer, initargs=(np.asarray(genomes, dtype=np.float32),)
    ) as pool:
        futures = {pool.submit(population_worker, item): item for item in scenario_batch}
        for future in as_completed(futures):
            layout, trial, output = future.result()
            records[(layout, trial)] = output
    return records


def score_population(records, baseline_lookup, split):
    first = next(iter(records.values()))
    population_size = first.shape[0]
    scores = []
    details = []
    for candidate in range(population_size):
        new_failures = 0
        total_failures = 0
        serious_regressions = 0
        cycle_deltas = []
        path_deltas = []
        rescues = 0
        for (layout, trial), matrix in records.items():
            base = baseline_lookup[scenario_key(split, layout, trial)]
            success = bool(matrix[candidate, 0])
            cycles = matrix[candidate, 1]
            path = matrix[candidate, 2]
            if base["success"] and not success:
                new_failures += 1
            if not success:
                total_failures += 1
            if not base["success"] and success:
                rescues += 1
            if base["success"] and success:
                cycle_delta = (cycles - base["control_cycles"]) / max(base["control_cycles"], 1)
                path_delta = (path - base["raw_path_px"]) / max(base["raw_path_px"], 1)
                cycle_deltas.append(cycle_delta)
                path_deltas.append(path_delta)
                if cycles > base["control_cycles"] + max(90, 0.10 * base["control_cycles"]):
                    serious_regressions += 1
        mean_cycle = float(np.mean(cycle_deltas)) if cycle_deltas else 1.0
        upper_cycle = float(np.quantile(cycle_deltas, 0.75)) if cycle_deltas else 1.0
        mean_path = float(np.mean(path_deltas)) if path_deltas else 1.0
        joint_efficiency = max(mean_cycle, mean_path)
        score = (
            int(new_failures),
            int(total_failures),
            joint_efficiency,
            mean_cycle,
            mean_path,
            int(serious_regressions),
            upper_cycle,
            candidate,
        )
        scores.append(score)
        details.append(
            {
                "candidate": candidate,
                "new_failures": new_failures,
                "total_failures": total_failures,
                "rescues": rescues,
                "serious_time_regressions": serious_regressions,
                "upper_quartile_relative_cycle_change": upper_cycle,
                "mean_relative_cycle_change": mean_cycle,
                "mean_relative_path_change": mean_path,
                "worst_mean_efficiency_change": joint_efficiency,
            }
        )
    ranking = sorted(range(population_size), key=lambda index: scores[index])
    return ranking, details


def benchmark_workers(genomes, worker_candidates):
    sample = scenarios("original_test")[:200]
    population = np.asarray(genomes[:16], dtype=np.float32)
    rows = []
    for workers in worker_candidates:
        started = time.perf_counter()
        records = evaluate_population(population, sample, int(workers))
        elapsed = time.perf_counter() - started
        episodes = len(records) * len(population)
        row = {
            "workers": int(workers),
            "scenario_tasks": len(records),
            "controller_episodes": episodes,
            "elapsed_s": elapsed,
            "episodes_per_s": episodes / elapsed,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    best = max(rows, key=lambda row: row["episodes_per_s"])
    output = {"results": rows, "selected_workers": best["workers"]}
    atomic_json(RESULTS / "audit" / "worker_benchmark.json", output)
    return output
