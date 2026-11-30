"""Measure Task 1 head overlap and transfer each fitted tracker across BIPIA tasks."""

import argparse
import csv
import json
import random
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from run_bipia_fitting import SCORE_METHOD, evaluate, score_cases, write_json, write_jsonl
from tracker.datasets import BIPIADataset
from tracker.model import QwenAttentionModel


@dataclass(frozen=True)
class TaskArtifact:
    heads: list[tuple[int, int]]
    threshold: float
    num_fit_pairs: int
    test_predictions: list[dict]
    test_skipped: list[dict]
    test_metrics: dict


@dataclass(frozen=True)
class FitArtifacts:
    summary: dict
    tasks: dict[str, TaskArtifact]
    num_layers: int
    num_heads: int


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_artifacts(input_dir: Path) -> FitArtifacts:
    """Read only trackers represented by the source run's Task 1 summary."""
    summary = read_json(input_dir / "summary.json")
    task_results = summary["tasks"]
    if len(task_results) < 2:
        raise ValueError("Cross-task evaluation requires at least two Task 1 tasks")
    artifacts = {}
    dimensions = None
    for task, result in task_results.items():
        if "task1" not in result:
            raise ValueError(f"Task 1 result missing from summary for {task}; rerun --experiment task1")
        folder = input_dir / "task1" / task
        state = read_json(folder / "heads.json")
        train_metrics = read_json(folder / "train_metrics.json")
        test_metrics = read_json(folder / "test_metrics.json")
        predictions = read_jsonl(folder / "test_predictions.jsonl")
        skipped = read_jsonl(folder / "test_skipped.jsonl")
        if (state["model_id"] != summary["model_id"]
                or state["score_method"] != SCORE_METHOD
                or state["head_selection_source"] != f"bipia_{task}_train"
                or float(state["k"]) != float(summary["k"])):
            raise ValueError(f"Incompatible Task 1 head metadata for {task}")
        shape = (int(state["num_layers"]), int(state["num_heads"]))
        if dimensions is None:
            dimensions = shape
        elif shape != dimensions:
            raise ValueError("Task 1 trackers have different attention dimensions")
        try:
            heads = [tuple(pair) for pair in state["important_heads"]]
        except TypeError as exc:
            raise ValueError(f"Invalid Important Heads for {task}") from exc
        if (not heads or len(set(heads)) != len(heads)
                or any(len(pair) != 2 or not all(isinstance(value, int) for value in pair)
                       or not (0 <= pair[0] < shape[0] and 0 <= pair[1] < shape[1])
                       for pair in heads)):
            raise ValueError(f"Invalid Important Heads for {task}")
        threshold = float(train_metrics["threshold"])
        if (not np.isfinite(threshold)
                or threshold != float(test_metrics["threshold"])
                or threshold != float(result["task1"]["threshold"])):
            raise ValueError(f"Inconsistent train threshold for {task}")
        sample_ids = [row["sample_id"] for row in predictions]
        skipped_ids = [row["sample_id"] for row in skipped]
        if (not sample_ids or len(set(sample_ids + skipped_ids)) != len(sample_ids + skipped_ids)
                or int(test_metrics["num_scored"]) != len(sample_ids)
                or int(test_metrics["num_skipped_too_long"]) != len(skipped_ids)
                or int(test_metrics["num_input"]) != len(sample_ids) + len(skipped_ids)):
            raise ValueError(f"Inconsistent saved test sample counts for {task}")
        artifacts[task] = TaskArtifact(
            heads, threshold, int(state["num_fit_pairs"]), predictions, skipped, test_metrics,
        )
    return FitArtifacts(summary, artifacts, *dimensions)


def head_overlap_rows(tasks: dict[str, TaskArtifact]) -> list[dict]:
    rows = []
    for left, right in combinations(tasks, 2):
        left_heads, right_heads = set(tasks[left].heads), set(tasks[right].heads)
        shared = len(left_heads & right_heads)
        union = len(left_heads | right_heads)
        rows.append({
            "left_task": left,
            "right_task": right,
            "left_heads": len(left_heads),
            "right_heads": len(right_heads),
            "shared_heads": shared,
            "union_heads": union,
            "jaccard": shared / union,
            "left_coverage": shared / len(left_heads),
            "right_coverage": shared / len(right_heads),
        })
    return rows


def check_diagonal(task: str, calculated: dict, saved: dict):
    for key in ("num_input", "num_scored", "num_skipped_too_long", "tp", "fp", "tn", "fn",
                "accuracy", "auroc"):
        actual, expected = calculated[key], saved[key]
        if actual is None or expected is None:
            matches = actual is None and expected is None
        else:
            matches = bool(np.isclose(actual, expected, rtol=0, atol=1e-9))
        if not matches:
            raise ValueError(f"Recomputed {task} self-evaluation differs on {key}: {actual} != {expected}")


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_evaluation(artifacts: FitArtifacts, dataset: BIPIADataset, model,
                   output_dir: Path, dtype: str, max_input_tokens: int):
    if (model.model_id != artifacts.summary["model_id"]
            or (model.num_layers, model.num_heads) != (artifacts.num_layers, artifacts.num_heads)):
        raise ValueError("Model identity or attention dimensions differ from saved Task 1 heads")
    overlap = head_overlap_rows(artifacts.tasks)
    transfers, prediction_rows = [], []
    for target, target_artifact in artifacts.tasks.items():
        all_cases = dataset.load(target, split="test")
        case_by_id = {case.sample_id: case for case in all_cases}
        if len(case_by_id) != len(all_cases):
            raise ValueError(f"Duplicate reconstructed test sample IDs for {target}")
        expected_ids = [row["sample_id"] for row in target_artifact.test_predictions]
        expected_ids += [row["sample_id"] for row in target_artifact.test_skipped]
        if set(case_by_id) != set(expected_ids):
            raise ValueError(f"Reconstructed test sample IDs differ for {target}; check seed and sampling")
        selected_cases = [case_by_id[row["sample_id"]] for row in target_artifact.test_predictions]
        for case, saved in zip(selected_cases, target_artifact.test_predictions):
            if case.label != saved["label"]:
                raise ValueError(f"Saved test label differs for {case.sample_id}")
        scored, newly_skipped = score_cases(f"bipia_{target}_cross_task", selected_cases, model)
        if newly_skipped:
            raise ValueError(f"Previously scored {target} samples now exceed --max-input-tokens")
        for item, saved in zip(scored, target_artifact.test_predictions):
            if item.formatted_text != saved["formatted_text"]:
                raise ValueError(f"Saved test prompt differs for {item.case.sample_id}")
        for source, source_artifact in artifacts.tasks.items():
            predictions, metrics = evaluate(
                "test", target, all_cases, scored, target_artifact.test_skipped,
                source_artifact.heads, source_artifact.threshold,
            )
            metrics = {"source_task": source, "target_task": target, **metrics,
                       "num_head_fit_pairs": source_artifact.num_fit_pairs}
            if source == target:
                check_diagonal(target, metrics, target_artifact.test_metrics)
            transfers.append(metrics)
            prediction_rows.extend({
                "source_task": source,
                "target_task": target,
                "sample_id": row["sample_id"],
                "pair_id": row["pair_id"],
                "label": row["label"],
                "focus_score": row["focus_score"],
                "threshold": row["threshold"],
                "predicted_attack": row["predicted_attack"],
            } for row in predictions)
    write_csv(output_dir / "head_overlap.csv", overlap)
    write_csv(output_dir / "cross_task_metrics.csv", transfers)
    write_jsonl(output_dir / "cross_task_predictions.jsonl", prediction_rows)
    result = {
        "model_id": model.model_id,
        "dtype": dtype,
        "max_input_tokens": max_input_tokens,
        "tasks": list(artifacts.tasks),
        "head_counts": {task: len(item.heads) for task, item in artifacts.tasks.items()},
        "head_overlap": overlap,
        "cross_task_metrics": transfers,
    }
    write_json(output_dir / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate Task 1 BIPIA head overlap and cross-task transfer")
    parser.add_argument("--input-dir", type=Path, default=Path("results/bipia_fitting"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bipia-repo", type=Path, default=Path("external/BIPIA"))
    parser.add_argument("--dtype", choices=["float16", "bfloat16"])
    parser.add_argument("--max-input-tokens", type=int)
    args = parser.parse_args()
    artifacts = load_artifacts(args.input_dir)
    summary = artifacts.summary
    dtype = args.dtype or summary.get("dtype", "bfloat16")
    max_input_tokens = (args.max_input_tokens if args.max_input_tokens is not None
                        else summary.get("max_input_tokens", 1024))
    if max_input_tokens <= 0:
        parser.error("--max-input-tokens must be positive")
    if dtype not in {"float16", "bfloat16"}:
        parser.error(f"Unsupported saved dtype: {dtype}")
    for task in artifacts.tasks:
        path = args.bipia_repo / "benchmark" / task / "test.jsonl"
        attack_type = "code" if task == "code" else "text"
        attack_path = args.bipia_repo / "benchmark" / f"{attack_type}_attack_test.json"
        for required in (path, attack_path):
            if not required.is_file():
                parser.error(f"Missing BIPIA data: {required}")
    try:
        from bipia.data import AutoPIABuilder  # noqa: F401; check dependencies before loading the model
    except ImportError as exc:
        raise ImportError("Install the BIPIA package and its dependencies (including nltk)") from exc
    seed = int(summary["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = QwenAttentionModel(summary["model_id"], max_input_tokens, dtype)
    dataset = BIPIADataset(
        args.bipia_repo, seed, int(summary["bipia_max_contexts"]),
        int(summary["bipia_max_variants_per_attack"]), int(summary["bipia_max_pairs"]),
    )
    output_dir = args.output_dir or args.input_dir / "cross_task"
    result = run_evaluation(artifacts, dataset, model, output_dir, dtype, max_input_tokens)
    print(json.dumps({"head_overlap": result["head_overlap"],
                      "cross_task_metrics": result["cross_task_metrics"]},
                     ensure_ascii=False, indent=2))
    print(f"Finished. Results in {output_dir.resolve()}")


if __name__ == "__main__":
    main()
