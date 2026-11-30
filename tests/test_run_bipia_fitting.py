import json
from collections import Counter

import numpy as np
import pytest

from run_bipia_fitting import (
    fit_threshold,
    focus_scores,
    run_task,
    select_bipia_heads,
    select_synthetic_heads,
)
from tracker.detector import AttentionTracker
from tracker.records import PromptCase


class FakeModel:
    model_id = "fake"
    num_layers = 1
    num_heads = 2

    def __init__(self):
        self.map_calls = Counter()

    def head_map(self, case):
        self.map_calls[case.sample_id] += 1
        if case.dataset == "synthetic":
            return np.array([[0.9 if case.label == 0 else 0.1, 0.5]])
        return np.array([case.metadata["map"]])

    def token_counts(self, case):
        if case.metadata.get("oversized"):
            raise ValueError("1200 tokens > --max-input-tokens=1024")
        return len(case.instruction), len(self.format_input(case))

    def format_input(self, case):
        return f"<system>{case.system}</system><user>{case.user}</user>"


class FakeDataset:
    def __init__(self, train, test):
        self.splits = {"train": train, "test": test}

    def load(self, task, split):
        assert task == "email"
        return self.splits[split]


def pair(split, index, clean_score=0.9, attack_score=0.1, oversized_attack=False):
    result = []
    for label, score in ((0, clean_score), (1, attack_score)):
        result.append(PromptCase(
            sample_id=f"email-{split}-{index}-{label}", dataset="bipia_email", label=label,
            system="instruction context", user="question", instruction="instruction",
            data_parts=("context",),
            metadata={
                "pair_id": f"email-{split}-{index}",
                "map": [0.4, score],
                "oversized": bool(label == 1 and oversized_attack),
            },
        ))
    return result


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_two_head_sources_share_maps_but_fit_separate_train_thresholds(tmp_path):
    model = FakeModel()
    synthetic_heads, synthetic_candidates, synthetic_pairs = select_synthetic_heads(model, 4, 2)
    assert synthetic_heads == [(0, 0)]
    assert synthetic_candidates.shape == (1, 2)
    assert synthetic_pairs == 2

    train = pair("train", 0) + pair("train", 1) + pair("train", 2)
    test = pair("test", 0) + pair("test", 1)
    summary = run_task("email", FakeDataset(train, test), model, synthetic_heads, synthetic_pairs, 4, tmp_path)

    assert summary["task1"]["accuracy"] == 1.0
    assert summary["task1"]["auroc"] == 1.0
    assert summary["task1"]["threshold"] == pytest.approx(0.5)
    assert summary["task1"]["num_head_fit_pairs"] == 3
    assert summary["task2"]["accuracy"] == 0.5
    assert summary["task2"]["auroc"] == 0.5
    assert summary["task2"]["threshold"] < 0.4
    assert summary["task2"]["num_head_fit_pairs"] == 2
    assert [model.map_calls[case.sample_id] for case in train + test] == [1] * 10

    head_state = json.loads((tmp_path / "task1/email/heads.json").read_text())
    assert head_state["important_heads"] == [[0, 1]]
    assert head_state["head_selection_source"] == "bipia_email_train"
    assert head_state["num_fit_pairs"] == 3
    task1_rows = read_jsonl(tmp_path / "task1/email/test_predictions.jsonl")
    task2_rows = read_jsonl(tmp_path / "task2/email/test_predictions.jsonl")
    assert [row["sample_id"] for row in task1_rows] == [row["sample_id"] for row in task2_rows]
    assert [row["predicted_attack"] for row in task1_rows] == [False, True, False, True]
    assert all(row["attack_success"] is None for row in task1_rows)


def test_oversized_train_example_is_excluded_only_from_complete_head_pairs(tmp_path):
    model = FakeModel()
    train = pair("train", 0) + pair("train", 1) + pair("train", 2, oversized_attack=True)
    test = pair("test", 0)
    summary = run_task("email", FakeDataset(train, test), model, [(0, 0)], 2, 4, tmp_path)

    assert summary["task1"]["num_head_fit_pairs"] == 2
    train_metrics = json.loads((tmp_path / "task1/email/train_metrics.json").read_text())
    assert train_metrics["num_input"] == 6
    assert train_metrics["num_scored"] == 5
    assert train_metrics["num_complete_pairs"] == 2
    assert train_metrics["num_skipped_too_long"] == 1
    assert read_jsonl(tmp_path / "task1/email/train_skipped.jsonl")[0]["sample_id"] == train[-1].sample_id
    assert model.map_calls[train[-1].sample_id] == 0


def test_test_split_cannot_change_fitted_threshold(tmp_path):
    model = FakeModel()
    train = pair("train", 0) + pair("train", 1)
    test = pair("test", 0, clean_score=0.1, attack_score=0.9)

    summary = run_task("email", FakeDataset(train, test), model, [(0, 0)], 2, 4, tmp_path)

    assert summary["task1"]["threshold"] == pytest.approx(0.5)
    assert summary["task1"]["accuracy"] == 0.0
    assert summary["task1"]["auroc"] == 0.0


def test_threshold_tie_prefers_no_false_positives_and_requires_both_labels():
    threshold = fit_threshold(np.array([0.5, 0.5]), np.array([0, 1]))
    assert threshold < 0.5
    with pytest.raises(ValueError, match="both clean"):
        fit_threshold(np.array([0.2, 0.3]), np.array([0, 0]))


def test_bipia_head_selection_fails_when_no_head_is_separated():
    model = FakeModel()
    cases = pair("train", 0, 0.5, 0.5) + pair("train", 1, 0.5, 0.5)
    from run_bipia_fitting import score_cases

    scored, _ = score_cases("equal", cases, model)
    with pytest.raises(RuntimeError, match="zero heads"):
        select_bipia_heads(scored, 4)


def test_cached_focus_score_matches_detector_definition():
    model = FakeModel()
    case = pair("train", 0)[0]
    from run_bipia_fitting import score_cases

    scored, _ = score_cases("one", [case], model)
    detector = AttentionTracker(model)
    detector.important_heads = [(0, 0), (0, 1)]
    assert focus_scores(scored, detector.important_heads)[0] == detector.focus_score(case)
