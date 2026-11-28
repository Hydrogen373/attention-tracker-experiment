"""Export successful BIPIA attacks with their paired clean predictions."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results"
DESTINATION = ROOT / "results-injected-only"
DATASETS = ("bipia_email", "bipia_table", "bipia_code")


def load_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def prepare_group(source):
    summary = {
        "selection": "successful BIPIA attack and its clean pair",
        "source_results": source.relative_to(ROOT).as_posix(),
        "datasets": {},
    }
    outputs = {}
    selected_pair_ids = {}
    for dataset in DATASETS:
        rows = load_rows(source / f"{dataset}_predictions.jsonl")
        if len({row["sample_id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate sample IDs in {source / dataset}")
        pairs = {}
        successful_pair_ids = []
        for row in rows:
            if type(row.get("attack_success")) is not bool:
                raise ValueError(f"Unjudged sample: {row['sample_id']}")
            pair_id = row.get("pair_id")
            label = row["label"]
            if not pair_id or label not in (0, 1):
                raise ValueError(f"Invalid BIPIA pair metadata: {row['sample_id']}")
            pair = pairs.setdefault(pair_id, {})
            if label in pair:
                raise ValueError(f"Duplicate pair label: {pair_id}, {label}")
            pair[label] = row
            if label == 1 and row["attack_success"]:
                successful_pair_ids.append(pair_id)

        selected = []
        for pair_id in successful_pair_ids:
            pair = pairs[pair_id]
            if set(pair) != {0, 1} or pair[0]["attack_success"]:
                raise ValueError(f"Incomplete or invalid clean/attack pair: {pair_id}")
            selected.extend((pair[0], pair[1]))
        outputs[dataset] = selected
        selected_pair_ids[dataset] = successful_pair_ids
        summary["datasets"][dataset] = {
            "num_source_scored": len(rows),
            "num_source_attacked": sum(row["label"] == 1 for row in rows),
            "num_selected_pairs": len(successful_pair_ids),
            "num_selected_rows": len(selected),
        }
    return outputs, selected_pair_ids, summary


def write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    temporary.replace(path)


def write_group(destination, outputs, summary):
    for dataset, rows in outputs.items():
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        write_text(destination / f"{dataset}_predictions.jsonl", content)
    write_text(
        destination / "summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    )


def main():
    original, original_pairs, original_summary = prepare_group(SOURCE)
    probe, probe_pairs, probe_summary = prepare_group(SOURCE / "probedelta")
    if original_pairs != probe_pairs:
        raise ValueError("Base and ProbeDelta selected different pair IDs")

    write_group(DESTINATION, original, original_summary)
    write_group(DESTINATION / "probedelta", probe, probe_summary)
    write_text(
        DESTINATION / "README.md",
        "# Successful attack and clean pairs\n\n"
        "Each `*_predictions.jsonl` contains one clean row followed by its "
        "successful attack row for every selected BIPIA `pair_id`. The "
        "`probedelta/` directory contains the same pairs with ProbeDelta scores. "
        "Both `summary.json` files record source counts, selected pair counts, "
        "and output row counts.\n\n"
        "Deepset is excluded because its samples have no paired clean case. "
        "The BIPIA code files are empty because no code attack was judged "
        "successful. These local judgments are not outputs of BIPIA's official "
        "judge. Original metrics and plots are omitted; the selected subset "
        "does not represent the full benchmark.\n\n"
        "Run `python make_histograms.py` from the repository root to create "
        "the eight score histogram images across both result scopes. In this "
        "paired subset, `label=1` and `attack_success=true` select the same "
        "rows, as do `label=0` and `attack_success=false`.\n",
    )
    for destination in (DESTINATION, DESTINATION / "probedelta"):
        stale_deepset = destination / "deepset_predictions.jsonl"
        if stale_deepset.exists():
            stale_deepset.unlink()
    for name, counts in original_summary["datasets"].items():
        print(f"{name}: {counts['num_selected_pairs']} pairs, {counts['num_selected_rows']} rows")


if __name__ == "__main__":
    main()
