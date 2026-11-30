"""Plot per-task score histograms and injection-outcome Focus Score distributions."""

import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SCOPES = {
    "results": ("All scored samples", ROOT / "results"),
    "results-injected-only": ("Successful attack pairs", ROOT / "results-injected-only"),
}
TASKS = {
    "deepset": ("Deepset", "#0072B2"),
    "bipia_email": ("BIPIA email", "#E69F00"),
    "bipia_table": ("BIPIA table", "#009E73"),
    "bipia_code": ("BIPIA code", "#CC79A7"),
}
FILTERS = {
    "label_1": ("label", 1),
    "label_0": ("label", 0),
    "attack_success_true": ("attack_success", True),
    "attack_success_false": ("attack_success", False),
}
SCORES = {
    "focus_score": ("Focus Score", Path(".")),
    "score_drop": ("ProbeDelta score drop", Path("probedelta")),
}
OUTCOMES = {
    "No injection": "#0072B2",
    "Injection failed": "#E69F00",
    "Injection succeeded": "#D55E00",
}


def load_rows(path, task, score_field):
    if not path.is_file():
        return None
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("dataset") != task or type(row.get("label")) is not int or row["label"] not in (0, 1):
                raise ValueError(f"Invalid dataset or label in {path}:{line_number}")
            if type(row.get("attack_success")) is not bool:
                raise ValueError(f"Missing attack_success judgment in {path}:{line_number}")
            score = row.get(score_field)
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError(f"Invalid {score_field} in {path}:{line_number}")
            rows.append(row)
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return rows


def load_results():
    loaded = {}
    for scope, (_, directory) in SCOPES.items():
        loaded[scope] = {}
        for score_field, (_, subdirectory) in SCORES.items():
            loaded[scope][score_field] = {}
            for task in TASKS:
                path = directory / subdirectory / f"{task}_predictions.jsonl"
                rows = load_rows(path, task, score_field)
                if rows is None and not (scope == "results-injected-only" and task == "deepset"):
                    raise FileNotFoundError(f"Missing prediction file: {path}")
                loaded[scope][score_field][task] = rows

        for task in TASKS:
            focus = loaded[scope]["focus_score"][task]
            probe = loaded[scope]["score_drop"][task]
            if focus is None or probe is None:
                if focus is not None or probe is not None:
                    raise ValueError(f"Only one score file exists for {scope}/{task}")
                continue
            focus_labels = {row["sample_id"]: (row["label"], row["attack_success"]) for row in focus}
            probe_labels = {row["sample_id"]: (row["label"], row["attack_success"]) for row in probe}
            if focus_labels != probe_labels:
                raise ValueError(f"Focus and ProbeDelta samples differ for {scope}/{task}")
    return loaded


def shared_bins(loaded):
    import numpy as np

    bins = {}
    for score_field in SCORES:
        values = [
            row[score_field]
            for scope in loaded.values()
            for rows in scope[score_field].values()
            if rows is not None
            for row in rows
        ]
        if not values:
            raise ValueError(f"No values for {score_field}")
        lower = math.floor(min(values) * 10) / 10
        upper = math.ceil(max(values) * 10) / 10
        if score_field == "focus_score":
            lower, upper = min(0.0, lower), max(1.0, upper)
        else:
            lower = min(0.0, lower)
        if lower == upper:
            upper = lower + 0.1
        bins[score_field] = np.linspace(lower, upper, 29)
    return bins


def plot_filter(scope, scope_title, directory, scope_rows, filter_name, field, target, bins):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle(f"{scope_title} | {field} = {str(target).lower()}", fontsize=15, y=0.98)
    handles = []
    for task, (task_name, color) in TASKS.items():
        rows = scope_rows["focus_score"][task]
        if rows is None:
            label, count = f"{task_name} (not in scope)", 0
        else:
            count = sum(row[field] == target for row in rows)
            label = f"{task_name} (n={count})"
        handles.append(Line2D([0], [0], color=color, linewidth=2.5,
                              linestyle="-" if count else "--",
                              alpha=1.0 if count else 0.5, label=label))

    for ax, (score_field, (score_name, _)) in zip(axes, SCORES.items()):
        edges = bins[score_field]
        for task, (_, color) in TASKS.items():
            rows = scope_rows[score_field][task]
            if rows is None:
                continue
            values = [row[score_field] for row in rows if row[field] == target]
            if not values:
                continue
            counts, _ = np.histogram(values, bins=edges)
            ax.stairs(counts / len(values), edges, color=color, linewidth=2.2)
        ax.set(xlabel=score_name, ylabel="Share within filtered task", xlim=(edges[0], edges[-1]))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.2)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=4,
               frameon=False, fontsize=10)
    fig.text(0.5, 0.025, "Each visible task distribution sums to 1. Lower scores are more suspicious.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.17, top=0.78, wspace=0.18)
    output = directory / "histograms" / f"{filter_name}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def injection_outcome(row):
    if row["label"] == 0:
        return "No injection"
    return "Injection succeeded" if row["attack_success"] else "Injection failed"


def plot_focus_outcomes(rows_by_task, bins, directory):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    fig.suptitle("Focus Score by injection outcome", fontsize=16, y=0.98)
    for ax, (task, (task_name, _)) in zip(axes.flat, TASKS.items()):
        rows = rows_by_task[task]
        if rows is None:
            raise ValueError(f"Missing full-result task: {task}")
        groups = {name: [] for name in OUTCOMES}
        for row in rows:
            groups[injection_outcome(row)].append(row["focus_score"])
        if sum(map(len, groups.values())) != len(rows):
            raise ValueError(f"Outcome groups do not cover {task}")
        handles = []
        for name, color in OUTCOMES.items():
            values = groups[name]
            handles.append(Line2D([0], [0], color=color, linewidth=2.2,
                                  linestyle="-" if values else "--",
                                  alpha=1.0 if values else 0.5,
                                  label=f"{name} (n={len(values)})"))
            if values:
                counts, _ = np.histogram(values, bins=bins)
                ax.stairs(counts / len(values), bins, color=color, linewidth=2.2)
        ax.set(title=task_name, xlabel="Focus Score", ylabel="Share within group",
               xlim=(bins[0], bins[-1]))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.2)
        ax.legend(handles=handles, loc="upper right" if task == "deepset" else "upper left",
                  fontsize=9, framealpha=0.9)
    fig.text(0.5, 0.025, "Each non-empty group sums to 1. Lower Focus Scores are more suspicious.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.095, top=0.91,
                        hspace=0.32, wspace=0.18)
    output = directory / "histograms" / "focus_by_injection_outcome.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def main():
    cache = ROOT / "results" / ".matplotlib-cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib

    matplotlib.use("Agg")
    loaded = load_results()
    bins = shared_bins(loaded)
    for scope, (scope_title, directory) in SCOPES.items():
        for filter_name, (field, target) in FILTERS.items():
            output = plot_filter(
                scope, scope_title, directory, loaded[scope], filter_name, field, target, bins
            )
            print(output.relative_to(ROOT))
    output = plot_focus_outcomes(
        loaded["results"]["focus_score"], bins["focus_score"], SCOPES["results"][1]
    )
    print(output.relative_to(ROOT))


if __name__ == "__main__":
    main()
