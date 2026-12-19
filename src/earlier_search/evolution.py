"""Resumable lexicographic neuroevolution and held-out evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiment import (
    CONFIG,
    RESULTS,
    atomic_json,
    evaluate_population,
    load_baselines,
    scenario_key,
    score_population,
    scenarios,
    split_layouts,
)
from policy import initial_population, next_population


def generation_batch(run_seed, generation):
    layouts = np.asarray(list(split_layouts("training")), dtype=np.int32)
    count = int(CONFIG["evolution"]["training_layouts_per_generation"])
    rng = np.random.default_rng(int(run_seed) * 1_000_003 + int(generation) * 97 + 19)
    chosen = sorted(rng.choice(layouts, size=count, replace=False).tolist())
    return [("training", int(layout), trial) for layout in chosen for trial in range(2)]


def sigma_for_generation(generation):
    settings = CONFIG["evolution"]
    total = max(int(settings["generations"]) - 1, 1)
    fraction = generation / total
    return float(settings["mutation_sigma_start"]) * (1 - fraction) + float(settings["mutation_sigma_end"]) * fraction


def checkpoint_paths(run_index):
    directory = RESULTS / "evolution" / f"run_{run_index + 1}"
    return directory, directory / "checkpoint.npz", directory / "state.json"


def save_checkpoint(path, population, next_generation):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, population=np.asarray(population, dtype=np.float32), next_generation=int(next_generation))
    temporary.replace(path)


def validation_score(genomes, workers, baselines):
    records = evaluate_population(genomes, scenarios("validation"), workers)
    ranking, details = score_population(records, baselines, "validation")
    return ranking, details


def evolve_one(run_index, workers):
    settings = CONFIG["evolution"]
    run_seed = int(settings["seeds"][run_index])
    directory, checkpoint_path, state_path = checkpoint_paths(run_index)
    generations_dir = directory / "generations"
    generations_dir.mkdir(parents=True, exist_ok=True)
    # Keep the final-test outcomes out of the evolutionary process entirely.
    baselines = {}
    baselines.update(load_baselines("training"))
    baselines.update(load_baselines("validation"))
    if checkpoint_path.exists():
        saved = np.load(checkpoint_path)
        population = saved["population"].astype(np.float32)
        start_generation = int(saved["next_generation"])
    else:
        population = initial_population(run_seed, int(settings["population"]))
        start_generation = 0
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "run_index": run_index,
        "seed": run_seed,
        "best_validation_score": None,
        "best_validation_generation": None,
        "best_validation_genome": None,
    }

    for generation in range(start_generation, int(settings["generations"])):
        batch = generation_batch(run_seed, generation)
        print(f"evolution run={run_index + 1} generation={generation + 1}/{settings['generations']} batch={len(batch)}", flush=True)
        records = evaluate_population(population, batch, workers)
        ranking, training_details = score_population(records, baselines, "training")
        generation_report = {
            "run": run_index + 1,
            "seed": run_seed,
            "generation": generation + 1,
            "sigma": sigma_for_generation(generation),
            "training_layouts": sorted({item[1] for item in batch}),
            "training_ranking": ranking,
            "training_details": training_details,
        }

        interval = int(settings["validation_interval_generations"])
        if (generation + 1) % interval == 0 or generation + 1 == int(settings["generations"]):
            count = int(settings["validation_candidates"])
            candidate_indices = ranking[:count]
            candidate_genomes = population[candidate_indices]
            validation_ranking, validation_details = validation_score(candidate_genomes, workers, baselines)
            local_best = validation_ranking[0]
            chosen_population_index = int(candidate_indices[local_best])
            chosen_detail = validation_details[local_best]
            score = [
                chosen_detail["new_failures"],
                chosen_detail["total_failures"],
                chosen_detail["worst_mean_efficiency_change"],
                chosen_detail["mean_relative_cycle_change"],
                chosen_detail["mean_relative_path_change"],
                chosen_detail["serious_time_regressions"],
                chosen_detail["upper_quartile_relative_cycle_change"],
            ]
            generation_report["validation"] = {
                "population_indices": [int(index) for index in candidate_indices],
                "ranking": validation_ranking,
                "details": validation_details,
                "selected_population_index": chosen_population_index,
                "selected_score": score,
            }
            if state["best_validation_score"] is None or tuple(score) < tuple(state["best_validation_score"]):
                best_path = directory / "best_validation_genome.npy"
                np.save(best_path, population[chosen_population_index])
                state.update(
                    {
                        "best_validation_score": score,
                        "best_validation_generation": generation + 1,
                        "best_validation_genome": str(best_path.relative_to(RESULTS)),
                    }
                )
            print(
                f"validation run={run_index + 1} generation={generation + 1} score={score}",
                flush=True,
            )

        atomic_json(generations_dir / f"generation_{generation + 1:03d}.json", generation_report)
        if generation + 1 < int(settings["generations"]):
            mutation_rng = np.random.default_rng(run_seed * 10_000_019 + generation)
            population = next_population(
                population,
                ranking,
                mutation_rng,
                int(settings["parents"]),
                sigma_for_generation(generation),
            )
        state["next_generation"] = generation + 1
        atomic_json(state_path, state)
        save_checkpoint(checkpoint_path, population, generation + 1)
    return state


def evolve_all(workers):
    states = []
    for run_index in range(int(CONFIG["evolution"]["independent_runs"])):
        states.append(evolve_one(run_index, workers))
    atomic_json(RESULTS / "evolution" / "runs_summary.json", states)
    return states


def bootstrap_layout_interval(rows, field, replicates=20000, seed=81427):
    grouped = {}
    for row in rows:
        if row[field] is not None:
            grouped.setdefault(int(row["layout"]), []).append(float(row[field]))
    values = np.asarray([np.mean(grouped[layout]) for layout in sorted(grouped)], dtype=np.float64)
    if not len(values):
        return [None, None]
    rng = np.random.default_rng(seed)
    estimates = np.empty(replicates)
    for index in range(replicates):
        estimates[index] = np.mean(rng.choice(values, size=len(values), replace=True))
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def summarize_single_policy(records, split, baselines):
    rows = []
    for (layout, trial), matrix in sorted(records.items()):
        result = matrix[0]
        baseline = baselines[scenario_key(split, layout, trial)]
        success = bool(result[0])
        joint = success and baseline["success"]
        rows.append(
            {
                "split": split,
                "layout": layout,
                "trial": trial,
                "baseline_success": baseline["success"],
                "policy_success": success,
                "new_failure": bool(baseline["success"] and not success),
                "rescue": bool(not baseline["success"] and success),
                "cycle_change": float(result[1] - baseline["control_cycles"]) if joint else None,
                "path_change_px": float(result[2] - baseline["raw_path_px"]) if joint else None,
                "policy_cycles": int(result[1]),
                "policy_path_px": float(result[2]),
            }
        )
    summary = {
        "split": split,
        "scenarios": len(rows),
        "baseline_successes": sum(row["baseline_success"] for row in rows),
        "policy_successes": sum(row["policy_success"] for row in rows),
        "new_failures": sum(row["new_failure"] for row in rows),
        "rescues": sum(row["rescue"] for row in rows),
        "mean_cycle_change": float(np.mean([row["cycle_change"] for row in rows if row["cycle_change"] is not None])),
        "cycle_change_layout_clustered_95_interval": bootstrap_layout_interval(rows, "cycle_change"),
        "mean_path_change_px": float(np.mean([row["path_change_px"] for row in rows if row["path_change_px"] is not None])),
        "path_change_layout_clustered_95_interval_px": bootstrap_layout_interval(rows, "path_change_px", seed=81439),
    }
    return summary, rows


def final_evaluation(workers):
    states = json.loads((RESULTS / "evolution" / "runs_summary.json").read_text())
    eligible = [state for state in states if state.get("best_validation_score") is not None]
    if not eligible:
        raise RuntimeError("no validated evolutionary policy exists")
    selected = min(eligible, key=lambda state: tuple(state["best_validation_score"]))
    genome = np.load(RESULTS / selected["best_validation_genome"])
    baselines = load_baselines()
    output = {
        "selected_run": selected["run_index"] + 1,
        "selected_generation": selected["best_validation_generation"],
        "validation_score": selected["best_validation_score"],
        "tests": {},
    }
    for split in ("new_test", "original_test"):
        records = evaluate_population(genome.reshape(1, -1), scenarios(split), workers)
        summary, rows = summarize_single_policy(records, split, baselines)
        output["tests"][split] = summary
        path = RESULTS / "final" / f"{split}_paired.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        temporary.replace(path)
    atomic_json(RESULTS / "final" / "summary.json", output)
    return output
