"""Single-turn counterfactual audit before full neuroevolution."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

from experiment import (
    CONFIG,
    RESULTS,
    append_jsonl,
    atomic_json,
    read_jsonl,
    run_episode,
)
from policy import ACTIONS, ConstantSelector, ScheduledSelector


EVENTS_PATH = RESULTS / "counterfactual" / "events.jsonl"
BRANCHES_PATH = RESULTS / "counterfactual" / "branches.jsonl"
EVENT_MARKERS = RESULTS / "counterfactual" / "event_layout_markers"


def collect_layout_events(layout):
    candidates = []
    for trial in range(2):
        result, decisions = run_episode("training", layout, trial, ConstantSelector(30), record_decisions=True)
        for decision in decisions:
            candidates.append(
                {
                    "event_id": f"l{layout:05d}_t{trial}_p{decision['pivot_index']:05d}",
                    "layout": int(layout),
                    "trial": int(trial),
                    "pivot_index": int(decision["pivot_index"]),
                    "observation": decision["observation"],
                    "baseline_success": result["success"],
                    "baseline_cycles": result["control_cycles"],
                    "baseline_path_px": result["raw_path_px"],
                }
            )
    limit = int(CONFIG["counterfactual"]["max_events_per_layout"])
    if len(candidates) <= limit:
        return candidates
    rng = np.random.default_rng(881_003 + int(layout))
    selected = sorted(rng.choice(len(candidates), size=limit, replace=False).tolist())
    return [candidates[index] for index in selected]


def collect_events(workers):
    existing = {row["event_id"]: row for row in read_jsonl(EVENTS_PATH)}
    EVENT_MARKERS.mkdir(parents=True, exist_ok=True)
    completed_layouts = {
        int(path.stem.split("_")[-1]) for path in EVENT_MARKERS.glob("layout_*.done")
    }
    layouts = list(range(
        int(CONFIG["splits"]["training"]["start_layout"]),
        int(CONFIG["splits"]["training"]["start_layout"]) + int(CONFIG["splits"]["training"]["layouts"]),
    ))
    pending = [layout for layout in layouts if layout not in completed_layouts]
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(collect_layout_events, layout): layout for layout in pending}
            for count, future in enumerate(as_completed(futures), 1):
                for event in future.result():
                    if event["event_id"] not in existing:
                        append_jsonl(EVENTS_PATH, event)
                        existing[event["event_id"]] = event
                layout = futures[future]
                (EVENT_MARKERS / f"layout_{layout}.done").write_text("complete\n")
                if count % 100 == 0 or count == len(futures):
                    print(f"counterfactual events layouts {count}/{len(futures)}", flush=True)
    maximum = int(CONFIG["counterfactual"]["max_events"])
    events = sorted(existing.values(), key=lambda row: row["event_id"])[:maximum]
    return events


def branch_event(event):
    outcomes = {}
    for angle in ACTIONS:
        result, _ = run_episode(
            "training",
            event["layout"],
            event["trial"],
            ScheduledSelector(event["pivot_index"], int(angle)),
        )
        outcomes[str(int(angle))] = {
            "success": result["success"],
            "termination": result["termination"],
            "control_cycles": result["control_cycles"],
            "raw_path_px": result["raw_path_px"],
        }
    baseline = outcomes["30"]
    if (
        baseline["success"] != event["baseline_success"]
        or baseline["control_cycles"] != event["baseline_cycles"]
        or abs(baseline["raw_path_px"] - event["baseline_path_px"]) > 1e-9
    ):
        raise AssertionError((event, baseline))
    return {"event_id": event["event_id"], "layout": event["layout"], "outcomes": outcomes}


def run_branches(events, workers):
    existing = {row["event_id"]: row for row in read_jsonl(BRANCHES_PATH)}
    pending = [event for event in events if event["event_id"] not in existing]
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(branch_event, event): event["event_id"] for event in pending}
            for count, future in enumerate(as_completed(futures), 1):
                row = future.result()
                append_jsonl(BRANCHES_PATH, row)
                existing[row["event_id"]] = row
                if count % 100 == 0 or count == len(futures):
                    print(f"counterfactual branches {count}/{len(futures)}", flush=True)
    return existing


def outcome_cost(outcome):
    return (0 if outcome["success"] else 1, outcome["control_cycles"], outcome["raw_path_px"])


def layout_bootstrap_interval(rows, replicates, seed=92011):
    grouped = {}
    for layout, delta in rows:
        grouped.setdefault(int(layout), []).append(float(delta))
    layout_ids = np.asarray(sorted(grouped))
    layout_means = np.asarray([np.mean(grouped[int(layout)]) for layout in layout_ids])
    if len(layout_means) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    samples = np.empty(replicates)
    for index in range(replicates):
        samples[index] = np.mean(rng.choice(layout_means, size=len(layout_means), replace=True))
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def analyze(events, branches):
    event_lookup = {event["event_id"]: event for event in events}
    usable = [event for event in events if event["event_id"] in branches]
    train = [event for event in usable if event["layout"] % 5 != 0]
    held_out = [event for event in usable if event["layout"] % 5 == 0]

    def best_action(event):
        outcomes = branches[event["event_id"]]["outcomes"]
        return min((int(angle) for angle in ACTIONS), key=lambda angle: outcome_cost(outcomes[str(angle)]))

    x_train = np.asarray([event["observation"] for event in train], dtype=np.float32)
    y_train = np.asarray([best_action(event) for event in train], dtype=np.int16)
    tree = DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=max(20, len(train) // 100),
        class_weight="balanced",
        random_state=99117,
    )
    tree.fit(x_train, y_train)

    oracle_deltas = []
    tree_deltas = []
    tree_new_failures = 0
    meaningful = 0
    for event in held_out:
        outcomes = branches[event["event_id"]]["outcomes"]
        baseline = outcomes["30"]
        oracle_angle = best_action(event)
        oracle = outcomes[str(oracle_angle)]
        if baseline["success"] and oracle["success"]:
            delta = oracle["control_cycles"] - baseline["control_cycles"]
            oracle_deltas.append((event["layout"], delta))
            threshold = float(CONFIG["counterfactual"]["meaningful_cycle_reduction_fraction"])
            if oracle_angle != 30 and oracle["control_cycles"] <= baseline["control_cycles"] * (1.0 - threshold):
                meaningful += 1
        predicted = int(tree.predict(np.asarray(event["observation"], dtype=np.float32).reshape(1, -1))[0])
        selected = outcomes[str(predicted)]
        if baseline["success"] and not selected["success"]:
            tree_new_failures += 1
        if baseline["success"] and selected["success"]:
            tree_deltas.append((event["layout"], selected["control_cycles"] - baseline["control_cycles"]))

    replicates = int(CONFIG["counterfactual"]["bootstrap_replicates"])
    oracle_ci = layout_bootstrap_interval(oracle_deltas, replicates)
    tree_ci = layout_bootstrap_interval(tree_deltas, replicates, seed=92027)
    meaningful_fraction = meaningful / max(len(held_out), 1)
    go = (
        meaningful_fraction >= float(CONFIG["counterfactual"]["minimum_oracle_benefit_fraction"])
        and oracle_ci[1] is not None
        and oracle_ci[1] < 0
    )
    summary = {
        "events": len(usable),
        "training_events": len(train),
        "held_out_layout_events": len(held_out),
        "meaningful_safe_non30_oracle_fraction": meaningful_fraction,
        "oracle_mean_cycle_change": float(np.mean([value for _, value in oracle_deltas])) if oracle_deltas else None,
        "oracle_layout_clustered_95_interval": oracle_ci,
        "simple_tree_new_failures": tree_new_failures,
        "simple_tree_mean_cycle_change": float(np.mean([value for _, value in tree_deltas])) if tree_deltas else None,
        "simple_tree_layout_clustered_95_interval": tree_ci,
        "tree_rules": export_text(tree),
        "proceed_to_evolution": bool(go),
        "go_no_go_rule": "Proceed when at least 5% of held-out events have a safe non-30 action reducing cycles by at least 5%, and the oracle layout-clustered interval is below zero.",
    }
    atomic_json(RESULTS / "counterfactual" / "summary.json", summary)
    return summary


def run_counterfactual(workers):
    events = collect_events(workers)
    branches = run_branches(events, workers)
    return analyze(events, branches)
