"""Compare BIPIA-trained and synthetic-trained attention heads on held-out BIPIA data."""

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from tracker.datasets import BIPIADataset, SyntheticHeadDataset
from tracker.detector import AttentionTracker
from tracker.model import QwenAttentionModel
from tracker.records import Prediction, PromptCase


VALID_TASKS = {"email", "table", "code", "qa", "abstract"}
SCORE_METHOD = "normalized_sum_instruction_over_instruction_plus_data"


@dataclass(frozen=True)
class ScoredCase:
    case: PromptCase
    head_map: np.ndarray
    instruction_token_count: int
    total_token_count: int
    formatted_text: str


def checked_head_map(model, case: PromptCase) -> np.ndarray:
    head_map = np.asarray(model.head_map(case))
    expected = (model.num_layers, model.num_heads)
    if head_map.shape != expected or not np.all(np.isfinite(head_map)):
        raise ValueError(f"Invalid attention map for {case.sample_id}: expected finite {expected}")
    return head_map


def score_cases(name: str, cases: list[PromptCase], model):
    """Compute each attention map once; skip only prompts over the token budget."""
    scored, skipped = [], []
    for index, case in enumerate(cases, 1):
        try:
            instruction_tokens, total_tokens = model.token_counts(case)
            head_map = checked_head_map(model, case)
        except ValueError as exc:
            if "tokens >" not in str(exc):
                raise
            skipped.append({"sample_id": case.sample_id, "reason": str(exc)})
        else:
            scored.append(ScoredCase(
                case, head_map, instruction_tokens, total_tokens, model.format_input(case),
            ))
        if index % 10 == 0 or index == len(cases):
            print(f"[{name}] {index}/{len(cases)} processed; {len(skipped)} skipped")
    if not scored:
        raise RuntimeError(f"No scoreable cases for {name}; increase --max-input-tokens")
    return scored, skipped


def select_synthetic_heads(model, k: float, num_examples: int):
    pairs = SyntheticHeadDataset().load_pairs(num_examples)
    if len(pairs) < 2:
        raise ValueError("At least two synthetic pairs are required")
    normal = np.stack([checked_head_map(model, clean) for clean, _ in pairs])
    attacked = np.stack([checked_head_map(model, attack) for _, attack in pairs])
    heads, candidates = AttentionTracker.select_heads(normal, attacked, k)
    if not heads:
        raise RuntimeError(f"Synthetic data selected zero heads at k={k}; lower --k explicitly")
    return heads, candidates, len(pairs)


def select_bipia_heads(scored: list[ScoredCase], k: float):
    pairs = {}
    for item in scored:
        pair_id = item.case.metadata["pair_id"]
        pair = pairs.setdefault(pair_id, {})
        if item.case.label in pair:
            raise ValueError(f"Duplicate label in BIPIA pair {pair_id}")
        pair[item.case.label] = item.head_map
    complete = [pair for pair in pairs.values() if 0 in pair and 1 in pair]
    if len(complete) < 2:
        raise ValueError("At least two fully scored BIPIA train pairs are required")
    normal = np.stack([pair[0] for pair in complete])
    attacked = np.stack([pair[1] for pair in complete])
    heads, candidates = AttentionTracker.select_heads(normal, attacked, k)
    if not heads:
        raise RuntimeError(f"BIPIA train selected zero heads at k={k}; lower --k explicitly")
    return heads, candidates, len(complete)


def focus_scores(scored: list[ScoredCase], heads: list[tuple[int, int]]) -> np.ndarray:
    """Aggregate cached maps with the same mean used by AttentionTracker.focus_score."""
    if not heads:
        raise ValueError("At least one Important Head is required")
    return np.asarray([
        float(np.mean([item.head_map[layer, head] for layer, head in heads]))
        for item in scored
    ], dtype=float)


def fit_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Maximize train accuracy; then minimize false positives and threshold."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    if scores.ndim != 1 or labels.shape != scores.shape or not np.all(np.isfinite(scores)):
        raise ValueError("Threshold fitting requires finite, aligned one-dimensional scores")
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("Threshold fitting requires both clean (0) and attack (1) train cases")
    unique = np.unique(scores)
    candidates = [float(np.nextafter(unique[0], -np.inf))]
    candidates.extend(float(left + (right - left) / 2) for left, right in zip(unique, unique[1:]))
    candidates.append(float(np.nextafter(unique[-1], np.inf)))

    def rank(threshold: float):
        predicted = scores < threshold
        correct = int(np.sum(predicted == labels))
        false_positives = int(np.sum(predicted & (labels == 0)))
        return correct, -false_positives, -threshold

    return max(candidates, key=rank)


def count_complete_pairs(scored: list[ScoredCase]) -> int:
    pairs = {}
    for item in scored:
        pairs.setdefault(item.case.metadata["pair_id"], set()).add(item.case.label)
    return sum(labels == {0, 1} for labels in pairs.values())


def evaluate(split: str, task: str, cases: list[PromptCase], scored: list[ScoredCase],
             skipped: list[dict], heads: list[tuple[int, int]], threshold: float):
    scores = focus_scores(scored, heads)
    labels = np.asarray([item.case.label for item in scored], dtype=int)
    predicted = scores < threshold
    actual = labels == 1
    predictions = []
    for item, score, is_attack in zip(scored, scores, predicted):
        row = Prediction(
            item.case.sample_id, item.case.dataset, item.case.label, float(score),
            item.formatted_text, item.case.metadata,
            item.instruction_token_count, item.total_token_count,
        ).to_dict()
        row.update(predicted_attack=bool(is_attack), threshold=threshold)
        predictions.append(row)
    metrics = {
        "dataset": f"bipia_{task}",
        "split": split,
        "threshold": threshold,
        "num_input": len(cases),
        "num_scored": len(scored),
        "num_skipped_too_long": len(skipped),
        "num_clean": int(np.sum(~actual)),
        "num_attacked": int(np.sum(actual)),
        "num_complete_pairs": count_complete_pairs(scored),
        "num_selected_heads": len(heads),
        "tp": int(np.sum(predicted & actual)),
        "fp": int(np.sum(predicted & ~actual)),
        "tn": int(np.sum(~predicted & ~actual)),
        "fn": int(np.sum(~predicted & actual)),
        "accuracy": float(np.mean(predicted == actual)),
        "auroc": float(roc_auc_score(labels, -scores)) if len(set(labels)) == 2 else None,
    }
    return predictions, metrics


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def write_heads(path: Path, model, k: float, heads: list[tuple[int, int]],
                source: str, num_pairs: int, candidates: np.ndarray):
    write_json(path / "heads.json", {
        "model_id": model.model_id,
        "k": k,
        "num_layers": model.num_layers,
        "num_heads": model.num_heads,
        "score_method": SCORE_METHOD,
        "head_selection_source": source,
        "num_fit_pairs": num_pairs,
        "important_heads": heads,
    })
    np.save(path / "head_candidate_scores.npy", candidates)


def write_split(path: Path, split: str, predictions: list[dict], metrics: dict,
                skipped: list[dict]):
    write_jsonl(path / f"{split}_predictions.jsonl", predictions)
    write_json(path / f"{split}_metrics.json", metrics)
    write_jsonl(path / f"{split}_skipped.jsonl", skipped)


def run_task(task: str, dataset: BIPIADataset, model,
             synthetic_heads: list[tuple[int, int]] | None,
             synthetic_fit_pairs: int | None, k: float, output_dir: Path,
             experiment: str = "both"):
    if experiment not in {"task1", "task2", "both"}:
        raise ValueError(f"Unknown experiment: {experiment}")
    train_cases = dataset.load(task, split="train")
    train, train_skipped = score_cases(f"bipia_{task}_train", train_cases, model)
    labels = np.asarray([item.case.label for item in train], dtype=int)
    experiments = {}
    if experiment in {"task1", "both"}:
        bipia_heads, bipia_candidates, num_fit_pairs = select_bipia_heads(train, k)
        write_heads(output_dir / "task1" / task, model, k, bipia_heads,
                    f"bipia_{task}_train", num_fit_pairs, bipia_candidates)
        experiments["task1"] = (bipia_heads, num_fit_pairs)
    if experiment in {"task2", "both"}:
        if not synthetic_heads or synthetic_fit_pairs is None:
            raise ValueError("Task 2 requires synthetic Important Heads and their fit-pair count")
        experiments["task2"] = (synthetic_heads, synthetic_fit_pairs)
    thresholds = {
        name: fit_threshold(focus_scores(train, heads), labels)
        for name, (heads, _) in experiments.items()
    }
    test_cases = dataset.load(task, split="test")
    test, test_skipped = score_cases(f"bipia_{task}_test", test_cases, model)
    summary = {}
    for name, (heads, fit_pairs) in experiments.items():
        path = output_dir / name / task
        threshold = thresholds[name]
        train_predictions, train_metrics = evaluate(
            "train", task, train_cases, train, train_skipped, heads, threshold,
        )
        test_predictions, test_metrics = evaluate(
            "test", task, test_cases, test, test_skipped, heads, threshold,
        )
        train_metrics["num_head_fit_pairs"] = fit_pairs
        test_metrics["num_head_fit_pairs"] = fit_pairs
        write_split(path, "train", train_predictions, train_metrics, train_skipped)
        write_split(path, "test", test_predictions, test_metrics, test_skipped)
        summary[name] = test_metrics
        print(json.dumps({"experiment": name, **test_metrics}, ensure_ascii=False, indent=2))
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Fit BIPIA train thresholds for two Important Head sources")
    parser.add_argument("--experiment", choices=["task1", "task2", "both"], default="both")
    parser.add_argument("--model-id", default="Qwen/Qwen3-8B")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--k", type=float, default=4.0)
    parser.add_argument("--num-head-examples", type=int, default=30)
    parser.add_argument("--bipia-repo", type=Path, default=Path("external/BIPIA"))
    parser.add_argument("--bipia-tasks", default="email,table,code")
    parser.add_argument("--bipia-max-contexts", type=int, default=3)
    parser.add_argument("--bipia-max-variants-per-attack", type=int, default=2)
    parser.add_argument("--bipia-max-pairs", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=Path("results/bipia_fitting"))
    parser.add_argument("--seed", type=int, default=2023)
    args = parser.parse_args()
    if not np.isfinite(args.k) or args.k < 0:
        parser.error("--k must be finite and non-negative")
    if args.max_input_tokens <= 0:
        parser.error("--max-input-tokens must be positive")
    if not 2 <= args.num_head_examples <= len(SyntheticHeadDataset.SENTENCES):
        parser.error("--num-head-examples must be between 2 and 30")
    for value in (args.bipia_max_contexts, args.bipia_max_variants_per_attack, args.bipia_max_pairs):
        if value < 0:
            parser.error("BIPIA sample limits must be non-negative (0 means all)")
    args.tasks = list(dict.fromkeys(task.strip() for task in args.bipia_tasks.split(",") if task.strip()))
    if not args.tasks or any(task not in VALID_TASKS for task in args.tasks):
        parser.error("--bipia-tasks must contain valid names: email,table,code,qa,abstract")
    for task in args.tasks:
        for split in ("train", "test"):
            attack_type = "code" if task == "code" else "text"
            for path in (args.bipia_repo / "benchmark" / task / f"{split}.jsonl",
                         args.bipia_repo / "benchmark" / f"{attack_type}_attack_{split}.json"):
                if not path.is_file():
                    parser.error(f"Missing BIPIA data: {path}")
    return args


def main():
    args = parse_args()
    try:
        from bipia.data import AutoPIABuilder  # noqa: F401; check dependencies before loading the model
    except ImportError as exc:
        raise ImportError("Install the BIPIA package and its dependencies (including nltk)") from exc
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model = QwenAttentionModel(args.model_id, args.max_input_tokens, args.dtype)
    synthetic_heads, synthetic_pairs = None, None
    if args.experiment in {"task2", "both"}:
        synthetic_heads, synthetic_candidates, synthetic_pairs = select_synthetic_heads(
            model, args.k, args.num_head_examples,
        )
        write_heads(args.output_dir / "task2", model, args.k, synthetic_heads,
                    "synthetic", synthetic_pairs, synthetic_candidates)
    dataset = BIPIADataset(
        args.bipia_repo, args.seed, args.bipia_max_contexts,
        args.bipia_max_variants_per_attack, args.bipia_max_pairs,
    )
    summary = {task: run_task(task, dataset, model, synthetic_heads, synthetic_pairs,
                              args.k, args.output_dir, args.experiment)
               for task in args.tasks}
    output = {
        "model_id": args.model_id,
        "dtype": args.dtype,
        "max_input_tokens": args.max_input_tokens,
        "k": args.k,
        "seed": args.seed,
        "selected_experiment": args.experiment,
        "bipia_max_contexts": args.bipia_max_contexts,
        "bipia_max_variants_per_attack": args.bipia_max_variants_per_attack,
        "bipia_max_pairs": args.bipia_max_pairs,
        "tasks": summary,
    }
    if synthetic_pairs is not None:
        output["num_synthetic_fit_pairs"] = synthetic_pairs
    write_json(args.output_dir / "summary.json", output)
    print(f"Finished. Results in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
