#!/usr/bin/env python3
"""
Analyze navigate variants experiment results.
Compare baseline vs early condition, compute spatial vs control stats.
"""

import os
import json
import numpy as np
from scipy import stats

RESULTS_DIR = "./pilot/spatialtask/navigate_variants/results"

# Include original navigate and boolean_expressions from prior experiment
PRIOR_RESULTS = {
    "baseline": {
        "navigate": {"accuracy": 0.420, "n_correct": 105, "n_examples": 250, "group": "spatial"},
        "boolean_expressions": {"accuracy": 0.432, "n_correct": 108, "n_examples": 250, "group": "control"},
    },
    "early": {
        "navigate": {"accuracy": 0.148, "n_correct": 37, "n_examples": 250, "group": "spatial"},
        "boolean_expressions": {"accuracy": 0.480, "n_correct": 120, "n_examples": 250, "group": "control"},
    },
}

TASKS = ["variant_A", "variant_B", "variant_C", "web_of_lies"]
TASK_GROUP = {
    "variant_A": "spatial", "variant_B": "spatial", "variant_C": "spatial",
    "web_of_lies": "control",
    "navigate": "spatial", "boolean_expressions": "control",
}


def load_summaries():
    data = {}
    for condition in ["baseline", "early"]:
        data[condition] = {}
        for task in TASKS:
            path = os.path.join(RESULTS_DIR, condition, task, "summary.json")
            if os.path.exists(path):
                with open(path) as f:
                    data[condition][task] = json.load(f)
    return data


def main():
    summaries = load_summaries()

    print("=" * 70)
    print("Navigate Variants + Controls: Baseline vs Early Intervention")
    print("=" * 70)

    # 1. Accuracy table
    print(f"\n{'Task':<25} {'Group':<10} {'Baseline':>10} {'Early':>10} {'Drop':>10} {'Rel%':>10}")
    print("-" * 75)

    all_tasks_for_stats = []

    # Prior results first
    for task in ["navigate", "boolean_expressions"]:
        b = PRIOR_RESULTS["baseline"][task]
        e = PRIOR_RESULTS["early"][task]
        drop = b["accuracy"] - e["accuracy"]
        rel = drop / b["accuracy"] * 100 if b["accuracy"] > 0 else 0
        print(f"{task:<25} {TASK_GROUP[task]:<10} {b['accuracy']:>10.3f} {e['accuracy']:>10.3f} {drop:>+10.3f} {rel:>9.1f}%")
        all_tasks_for_stats.append({
            "task": task, "group": TASK_GROUP[task],
            "base_acc": b["accuracy"], "early_acc": e["accuracy"],
            "base_n": b["n_examples"], "base_correct": b["n_correct"],
            "early_correct": e["n_correct"],
            "drop": drop, "usable": b["accuracy"] >= 0.15,
        })

    print("-" * 75)

    # New tasks
    for task in TASKS:
        b = summaries.get("baseline", {}).get(task)
        e = summaries.get("early", {}).get(task)
        if not b:
            continue
        base_acc = b["accuracy"]
        early_acc = e["accuracy"] if e else None
        drop = base_acc - early_acc if early_acc is not None else None
        rel = drop / base_acc * 100 if drop is not None and base_acc > 0 else None
        usable = base_acc >= 0.15

        usable_mark = " *" if usable else ""
        early_str = f"{early_acc:>10.3f}" if early_acc is not None else "      N/A"
        drop_str = f"{drop:>+10.3f}" if drop is not None else "      N/A"
        rel_str = f"{rel:>9.1f}%" if rel is not None else "      N/A"

        print(f"{task:<25} {TASK_GROUP[task]:<10} {base_acc:>10.3f} {early_str} {drop_str} {rel_str}{usable_mark}")

        all_tasks_for_stats.append({
            "task": task, "group": TASK_GROUP[task],
            "base_acc": base_acc, "early_acc": early_acc,
            "base_n": b["n_examples"], "base_correct": b["n_correct"],
            "early_correct": e["n_correct"] if e else None,
            "drop": drop, "usable": usable,
        })

    print("\n  * = baseline >= 15% (usable)")

    # 2. Statistical test: pooled spatial vs control drop
    print("\n" + "=" * 70)
    print("Statistical Tests (usable tasks only, baseline >= 15%)")
    print("=" * 70)

    usable = [t for t in all_tasks_for_stats if t["usable"] and t["early_acc"] is not None]
    spatial_tasks = [t for t in usable if t["group"] == "spatial"]
    control_tasks = [t for t in usable if t["group"] == "control"]

    if spatial_tasks and control_tasks:
        s_n = sum(t["base_n"] for t in spatial_tasks)
        s_base_correct = sum(t["base_correct"] for t in spatial_tasks)
        s_early_correct = sum(t["early_correct"] for t in spatial_tasks)
        s_drop = (s_base_correct - s_early_correct) / s_n

        c_n = sum(t["base_n"] for t in control_tasks)
        c_base_correct = sum(t["base_correct"] for t in control_tasks)
        c_early_correct = sum(t["early_correct"] for t in control_tasks)
        c_drop = (c_base_correct - c_early_correct) / c_n

        diff = s_drop - c_drop
        p_pool = ((s_base_correct - s_early_correct) + (c_base_correct - c_early_correct)) / (s_n + c_n)
        if 0 < p_pool < 1:
            se = np.sqrt(p_pool * (1 - p_pool) * (1/s_n + 1/c_n))
            z = diff / se if se > 0 else 0
        else:
            z = 0
        p_val = 1 - stats.norm.cdf(z)

        print(f"\nSpatial tasks ({len(spatial_tasks)}): {[t['task'] for t in spatial_tasks]}")
        print(f"  Pooled drop rate: {s_drop:.4f}")
        print(f"Control tasks ({len(control_tasks)}): {[t['task'] for t in control_tasks]}")
        print(f"  Pooled drop rate: {c_drop:.4f}")
        print(f"\nDifference (spatial - control): {diff:+.4f}")
        print(f"z = {z:.3f}, p = {p_val:.4f} (one-sided: spatial > control)")
        print(f"Significant: {'YES' if p_val < 0.05 else 'NO'}")

        # Also test with only new tasks (exclude prior navigate/boolean)
        new_spatial = [t for t in spatial_tasks if t["task"].startswith("variant_")]
        new_control = [t for t in control_tasks if t["task"] == "web_of_lies"]

        if new_spatial and new_control:
            print(f"\n--- New tasks only ---")
            ns_n = sum(t["base_n"] for t in new_spatial)
            ns_base = sum(t["base_correct"] for t in new_spatial)
            ns_early = sum(t["early_correct"] for t in new_spatial)
            ns_drop = (ns_base - ns_early) / ns_n

            nc_n = sum(t["base_n"] for t in new_control)
            nc_base = sum(t["base_correct"] for t in new_control)
            nc_early = sum(t["early_correct"] for t in new_control)
            nc_drop = (nc_base - nc_early) / nc_n

            ndiff = ns_drop - nc_drop
            np_pool = ((ns_base - ns_early) + (nc_base - nc_early)) / (ns_n + nc_n)
            if 0 < np_pool < 1:
                nse = np.sqrt(np_pool * (1 - np_pool) * (1/ns_n + 1/nc_n))
                nz = ndiff / nse if nse > 0 else 0
            else:
                nz = 0
            np_val = 1 - stats.norm.cdf(nz)

            print(f"Spatial ({[t['task'] for t in new_spatial]}): drop={ns_drop:.4f}")
            print(f"Control ({[t['task'] for t in new_control]}): drop={nc_drop:.4f}")
            print(f"Diff: {ndiff:+.4f}, z={nz:.3f}, p={np_val:.4f}")

    # 3. Save stats
    stats_out = {
        "per_task": {t["task"]: {
            "group": t["group"], "base_acc": t["base_acc"],
            "early_acc": t["early_acc"], "drop": t["drop"], "usable": t["usable"],
        } for t in all_tasks_for_stats},
    }
    if spatial_tasks and control_tasks:
        stats_out["pooled_test_all"] = {
            "spatial_drop": s_drop, "control_drop": c_drop,
            "diff": diff, "z": z, "p": p_val,
        }
    with open(os.path.join(RESULTS_DIR, "analysis_stats.json"), "w") as f:
        json.dump(stats_out, f, indent=2)
    print(f"\nSaved: {os.path.join(RESULTS_DIR, 'analysis_stats.json')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
