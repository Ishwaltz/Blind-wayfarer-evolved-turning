"""Distil the selected recurrent policy into a small finite decision rule."""

from __future__ import annotations

import json
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

from evolution import summarize_single_policy
from experiment import CONFIG, RESULTS, atomic_json, load_baselines, run_episode, scenarios
from policy import RecurrentPolicy


FEATURE_NAMES = [
    "sin_target_error",
    "cos_target_error",
    "sin_heading_change",
    "cos_heading_change",
    "log_forward_cycles",
    "blocked_left",
    "blocked_right",
    "blocked_front",
    "previous_angle_scaled",
    "progress_to_12_cycles",
    "sin_turn_counter",
    "cos_turn_counter",
    "first_pivot_in_recovery",
]

_GENOME = None
_TREE = None


def genome_initializer(genome):
    global _GENOME
    _GENOME = np.asarray(genome, dtype=np.float32)


def decision_worker(scenario):
    split, layout, trial = scenario
    _, decisions = run_episode(split, layout, trial, RecurrentPolicy(_GENOME), record_decisions=True)
    return (
        np.asarray([row["observation"] for row in decisions], dtype=np.float32),
        np.asarray([row["selected_angle"] for row in decisions], dtype=np.int16),
    )


def collect_decisions(genome, scenario_list, workers):
    observations = []
    actions = []
    with ProcessPoolExecutor(max_workers=workers, initializer=genome_initializer, initargs=(genome,)) as pool:
        futures = [pool.submit(decision_worker, scenario) for scenario in scenario_list]
        for count, future in enumerate(as_completed(futures), 1):
            x, y = future.result()
            if len(y):
                observations.append(x)
                actions.append(y)
            if count % 500 == 0 or count == len(futures):
                print(f"distillation decisions {count}/{len(futures)}", flush=True)
    if not observations:
        raise RuntimeError("selected policy produced no recovery decisions")
    return np.concatenate(observations), np.concatenate(actions)


class TreeSelector:
    def __init__(self, tree):
        self.tree = tree

    def choose(self, observation):
        return int(self.tree.predict(np.asarray(observation, dtype=np.float32).reshape(1, -1))[0])


def tree_initializer(tree):
    global _TREE
    _TREE = tree


def tree_worker(scenario):
    split, layout, trial = scenario
    result, _ = run_episode(split, layout, trial, TreeSelector(_TREE))
    matrix = np.asarray(
        [[result["success"], result["control_cycles"], result["raw_path_px"], result["recovery_pivots"]]],
        dtype=np.float64,
    )
    return layout, trial, matrix


def evaluate_tree(tree, scenario_list, workers):
    output = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=tree_initializer, initargs=(tree,)) as pool:
        futures = [pool.submit(tree_worker, scenario) for scenario in scenario_list]
        for future in as_completed(futures):
            layout, trial, matrix = future.result()
            output[(layout, trial)] = matrix
    return output


def selected_genome():
    states = json.loads((RESULTS / "evolution" / "runs_summary.json").read_text())
    eligible = [state for state in states if state.get("best_validation_score") is not None]
    chosen = min(eligible, key=lambda state: tuple(state["best_validation_score"]))
    return np.load(RESULTS / chosen["best_validation_genome"]), chosen


def distill_and_evaluate(workers):
    genome, source = selected_genome()
    x_train, y_train = collect_decisions(genome, scenarios("training"), workers)
    x_validation, y_validation = collect_decisions(genome, scenarios("validation"), workers)
    tree = DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=max(100, len(y_train) // 250),
        class_weight="balanced",
        random_state=61031,
    )
    tree.fit(x_train, y_train)
    train_fidelity = float(np.mean(tree.predict(x_train) == y_train))
    validation_fidelity = float(np.mean(tree.predict(x_validation) == y_validation))
    directory = RESULTS / "distillation"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "rule_model.pkl").open("wb") as handle:
        pickle.dump(tree, handle)
    rules = export_text(tree, feature_names=FEATURE_NAMES)
    (directory / "rule.txt").write_text(rules)

    baselines = load_baselines()
    tests = {}
    for split in ("new_test", "original_test"):
        records = evaluate_tree(tree, scenarios(split), workers)
        summary, rows = summarize_single_policy(records, split, baselines)
        tests[split] = summary
        with (directory / f"{split}_paired.jsonl").open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    summary = {
        "source_run": source["run_index"] + 1,
        "source_generation": source["best_validation_generation"],
        "tree_depth": int(tree.get_depth()),
        "tree_leaves": int(tree.get_n_leaves()),
        "training_decisions": int(len(y_train)),
        "validation_decisions": int(len(y_validation)),
        "training_action_fidelity": train_fidelity,
        "validation_action_fidelity": validation_fidelity,
        "rules": rules,
        "tests": tests,
    }
    atomic_json(directory / "summary.json", summary)
    return summary
