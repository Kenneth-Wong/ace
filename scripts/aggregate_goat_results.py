import argparse
import json
import os
import pickle
from collections import defaultdict
from glob import glob

import numpy as np
from dotenv import load_dotenv


FLAT_METRICS = [
    "success_by_snapshot",
    "spl_by_snapshot",
    "success_by_distance",
    "spl_by_distance",
]

TASK_METRICS = [
    "success_by_task",
    "spl_by_task",
]


def sanitize_metric_value(value, default=0.0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(value):
        return default
    return value


def metric_mean(values):
    values = list(values)
    if len(values) == 0:
        return 0.0
    return float(np.mean([sanitize_metric_value(value) for value in values]))


def normalize_task_metric_dict(metric_dict):
    normalized = defaultdict(dict)
    if not isinstance(metric_dict, dict):
        return normalized
    for task_name, task_res in metric_dict.items():
        if isinstance(task_res, dict):
            normalized[task_name].update(task_res)
        elif isinstance(task_res, (list, tuple)):
            for idx, value in enumerate(task_res):
                normalized[task_name][str(idx)] = value
        else:
            normalized[task_name][str(task_name)] = task_res
    return normalized


def sanitize_flat_metric_dict(metric_dict):
    if not isinstance(metric_dict, dict):
        return {}
    return {key: sanitize_metric_value(value) for key, value in metric_dict.items()}


def sanitize_nested_metric_dict(metric_dict):
    sanitized = defaultdict(dict)
    if not isinstance(metric_dict, dict):
        return sanitized
    for task_name, task_res in metric_dict.items():
        if not isinstance(task_res, dict):
            continue
        sanitized[task_name].update(sanitize_flat_metric_dict(task_res))
    return sanitized


def find_instance_metric_files(run_dir, metric_name):
    pattern = os.path.join(run_dir, f"*_{metric_name}.pkl")
    paths = []
    aggregate_name = f"{metric_name}.pkl"
    for path in sorted(glob(pattern)):
        if os.path.basename(path) == aggregate_name:
            continue
        paths.append(path)
    return paths


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pickle(path, data):
    with open(path, "wb") as f:
        pickle.dump(data, f)


def merge_flat_metric(run_dir, metric_name):
    merged = {}
    duplicates = []
    paths = find_instance_metric_files(run_dir, metric_name)
    for path in paths:
        data = load_pickle(path)
        if not isinstance(data, dict):
            continue
        for key, value in data.items():
            if key in merged:
                duplicates.append(key)
            merged[key] = value
    if metric_name.startswith("spl_"):
        merged = sanitize_flat_metric_dict(merged)
    save_pickle(os.path.join(run_dir, f"{metric_name}.pkl"), merged)
    return {
        "metric": metric_name,
        "files": [os.path.basename(path) for path in paths],
        "num_items": len(merged),
        "mean": metric_mean(merged.values()),
        "duplicates": sorted(set(duplicates)),
    }


def merge_task_metric(run_dir, metric_name):
    merged = defaultdict(dict)
    duplicates = []
    paths = find_instance_metric_files(run_dir, metric_name)
    for path in paths:
        data = normalize_task_metric_dict(load_pickle(path))
        for task_name, task_res in data.items():
            for subtask_id, value in task_res.items():
                if subtask_id in merged[task_name]:
                    duplicates.append(f"{task_name}:{subtask_id}")
                merged[task_name][subtask_id] = value
    if metric_name == "spl_by_task":
        merged = sanitize_nested_metric_dict(merged)
    merged = {task_name: dict(task_res) for task_name, task_res in merged.items()}
    save_pickle(os.path.join(run_dir, f"{metric_name}.pkl"), merged)
    return {
        "metric": metric_name,
        "files": [os.path.basename(path) for path in paths],
        "num_items": sum(len(task_res) for task_res in merged.values()),
        "by_task": {
            task_name: {
                "num_items": len(task_res),
                "mean": metric_mean(task_res.values()),
            }
            for task_name, task_res in merged.items()
        },
        "duplicates": sorted(set(duplicates)),
    }


def resolve_run_dir(args):
    if args.run_dir is not None:
        return os.path.abspath(args.run_dir)
    log_dir = args.log_dir or os.environ.get("LOG_DIR")
    if not log_dir:
        raise ValueError("Either --run-dir or --log-dir/LOG_DIR must be provided.")
    if args.name is None:
        raise ValueError("When --run-dir is omitted, --name is required.")
    run_name = args.name
    if not run_name.startswith(f"{args.task}_"):
        run_name = f"{args.task}_{run_name}"
    return os.path.abspath(os.path.join(log_dir, run_name))


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Merge multi-process GOATBench pickle metrics into one run-level result."
    )
    parser.add_argument("--run-dir", type=str, default=None, help="Run directory, e.g. logs/GOAT_xxx")
    parser.add_argument("--log-dir", type=str, default=None, help="Base log directory. Defaults to LOG_DIR.")
    parser.add_argument("--name", type=str, default=None, help="Run name. Accepts either xxx or GOAT_xxx.")
    parser.add_argument("--task", type=str, default="OVON", help="Task prefix used in log directory names.")
    parser.add_argument("--summary-name", type=str, default="aggregate_summary.json")
    args = parser.parse_args()

    run_dir = resolve_run_dir(args)
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    summary = {
        "run_dir": run_dir,
        "flat_metrics": {},
        "task_metrics": {},
    }

    for metric_name in FLAT_METRICS:
        summary["flat_metrics"][metric_name] = merge_flat_metric(run_dir, metric_name)

    for metric_name in TASK_METRICS:
        summary["task_metrics"][metric_name] = merge_task_metric(run_dir, metric_name)

    summary_path = os.path.join(run_dir, args.summary_name)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Merged GOAT results in: {run_dir}")
    for metric_name, metric_summary in summary["flat_metrics"].items():
        print(
            f"{metric_name}: {100 * metric_summary['mean']:.2f}, "
            f"len={metric_summary['num_items']}, files={len(metric_summary['files'])}"
        )
        if metric_summary["duplicates"]:
            print(f"  duplicate keys: {len(metric_summary['duplicates'])}")
    for metric_name, metric_summary in summary["task_metrics"].items():
        print(f"{metric_name}: len={metric_summary['num_items']}, files={len(metric_summary['files'])}")
        for task_name, task_summary in sorted(metric_summary["by_task"].items()):
            print(
                f"  {task_name}: {100 * task_summary['mean']:.2f}, "
                f"len={task_summary['num_items']}"
            )
        if metric_summary["duplicates"]:
            print(f"  duplicate keys: {len(metric_summary['duplicates'])}")
    print(f"Summary written to: {summary_path}")


if __name__ == "__main__":
    main()
