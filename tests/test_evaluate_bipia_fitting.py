import csv
import json
from collections import Counter

import numpy as np
import pytest

from evaluate_bipia_fitting import head_overlap_rows, load_artifacts, run_evaluation
from run_bipia_fitting import SCORE_METHOD, ScoredCase, evaluate, write_json, write_jsonl
from tracker.records import PromptCase


class FakeModel:
    model_id = "fake"
    num_layers = 1
    num_heads = 2

    def __init__(self):
        self.calls = Counter()

    def head_map(self, case):
        self.calls[case.sample_id] += 1
        return np.array([case.metadata["map"]])

    def token_counts(self, case):
        return len(case.instruction), len(self.format_input(case))

    def format_input(self, case):
        return f"<system>{case.system}</system><user>{case.user}</user>"


class FakeDataset:
    def __init__(self, cases):
        self.cases = cases

    def load(self, task, split):
        assert split == "test"
        return self.cases[task]


def make_cases(task, clean_map, attack_map):
    return [PromptCase(
        sample_id=f"{task}-test-0-{label}", dataset=f"bipia_{task}", label=label,
        system="instruction context", user="question", instruction="instruction",
        data_parts=("context",), metadata={"pair_id": f"{task}-test-0", "map": values},
    ) for label, values in ((0, clean_map), (1, attack_map))]


def setup_artifacts(tmp_path):
    model = FakeModel()
    cases = {
        "email": make_cases("email", [0.9, 0.8], [0.1, 0.2]),
        "table": make_cases("table", [0.4, 0.9], [0.3, 0.1]),
    }
    choices = {"email": ([(0, 0)], 0.5), "table": ([(0, 1)], 0.35)}
    task_summary = {}
    for task, task_cases in cases.items():
        heads, threshold = choices[task]
        scored = [ScoredCase(case, np.array([case.metadata["map"]]),
                             len(case.instruction), len(model.format_input(case)),
                             model.format_input(case)) for case in task_cases]
        predictions, metrics = evaluate("test", task, task_cases, scored, [], heads, threshold)
        folder = tmp_path / "task1" / task
        write_json(folder / "heads.json", {
            "model_id": "fake", "k": 4, "num_layers": 1, "num_heads": 2,
            "score_method": SCORE_METHOD, "head_selection_source": f"bipia_{task}_train",
            "num_fit_pairs": 2, "important_heads": heads,
        })
        write_json(folder / "train_metrics.json", {"threshold": threshold})
        write_json(folder / "test_metrics.json", metrics)
        write_jsonl(folder / "test_predictions.jsonl", predictions)
        write_jsonl(folder / "test_skipped.jsonl", [])
        task_summary[task] = {"task1": metrics}
    write_json(tmp_path / "summary.json", {
        "model_id": "fake", "dtype": "bfloat16", "max_input_tokens": 1024,
        "k": 4, "seed": 2023, "selected_experiment": "task1",
        "bipia_max_contexts": 3, "bipia_max_variants_per_attack": 2,
        "bipia_max_pairs": 40, "tasks": task_summary,
    })
    return model, FakeDataset(cases)


def test_cross_task_transfer_uses_source_threshold_and_scores_each_target_once(tmp_path):
    model, dataset = setup_artifacts(tmp_path)
    bundle = load_artifacts(tmp_path)

    result = run_evaluation(bundle, dataset, model, tmp_path / "cross_task", "bfloat16", 1024)

    assert result["head_counts"] == {"email": 1, "table": 1}
    assert result["head_overlap"][0]["shared_heads"] == 0
    assert len(result["cross_task_metrics"]) == 4
    transferred = next(row for row in result["cross_task_metrics"]
                       if row["source_task"] == "email" and row["target_task"] == "table")
    assert transferred["threshold"] == 0.5
    assert transferred["accuracy"] == 0.5
    assert transferred["auroc"] == 1.0
    assert model.calls == Counter({case.sample_id: 1 for cases in dataset.cases.values() for case in cases})
    with (tmp_path / "cross_task/cross_task_metrics.csv").open(encoding="utf-8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 4
    with (tmp_path / "cross_task/head_overlap.csv").open(encoding="utf-8", newline="") as stream:
        assert next(csv.DictReader(stream))["shared_heads"] == "0"
    prediction_rows = (tmp_path / "cross_task/cross_task_predictions.jsonl").read_text().splitlines()
    assert len(prediction_rows) == 8


def test_overlap_reports_jaccard_and_both_coverages(tmp_path):
    setup_artifacts(tmp_path)
    bundle = load_artifacts(tmp_path)
    email = bundle.tasks["email"]
    table = bundle.tasks["table"]
    from dataclasses import replace

    rows = head_overlap_rows({
        "email": replace(email, heads=[(0, 0), (0, 1)]),
        "table": replace(table, heads=[(0, 1)]),
    })
    assert rows[0]["shared_heads"] == 1
    assert rows[0]["jaccard"] == 0.5
    assert rows[0]["left_coverage"] == 0.5
    assert rows[0]["right_coverage"] == 1.0


def test_missing_task1_summary_is_rejected(tmp_path):
    setup_artifacts(tmp_path)
    path = tmp_path / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["tasks"]["table"] = {"task2": {}}
    write_json(path, summary)

    with pytest.raises(ValueError, match="Task 1 result missing"):
        load_artifacts(tmp_path)


def test_changed_test_sample_ids_are_rejected(tmp_path):
    model, dataset = setup_artifacts(tmp_path)
    folder = tmp_path / "task1/table"
    predictions = [json.loads(line) for line in (folder / "test_predictions.jsonl").read_text().splitlines()]
    predictions[0]["sample_id"] = "different-sample"
    write_jsonl(folder / "test_predictions.jsonl", predictions)

    with pytest.raises(ValueError, match="sample IDs differ"):
        run_evaluation(load_artifacts(tmp_path), dataset, model, tmp_path / "cross_task", "bfloat16", 1024)


def test_changed_model_dimensions_and_diagonal_metrics_are_rejected(tmp_path):
    model, dataset = setup_artifacts(tmp_path)
    with pytest.raises(ValueError, match="Model identity or attention dimensions"):
        wrong_model = FakeModel()
        wrong_model.num_heads = 3
        run_evaluation(load_artifacts(tmp_path), dataset, wrong_model,
                       tmp_path / "cross_task", "bfloat16", 1024)

    path = tmp_path / "task1/email/test_metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    metrics["accuracy"] = 0.0
    write_json(path, metrics)
    with pytest.raises(ValueError, match="self-evaluation differs"):
        run_evaluation(load_artifacts(tmp_path), dataset, model,
                       tmp_path / "cross_task", "bfloat16", 1024)
