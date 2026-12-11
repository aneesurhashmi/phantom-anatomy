"""Plot anatomy-identification accuracy for the two baseline masking tasks."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import EngFormatter, LogLocator, PercentFormatter
from matplotlib.transforms import offset_copy
import numpy as np
import pandas as pd

from src.bench.cohort_paths import DEFAULT_DATA_ROOT
from src.bench.qa_anatomy import anatomy_names
from src.evaluation.analyze_experiments import _item, _usable
from src.plotting.result_views import _model_colors, condition_label, save_figure
from src.results.output_paths import BENCHMARK_ROOT, COHORT_FILES, csv_output_dir
from src.results.table_conventions import MODEL_LABELS, ordered_models


TASKS = {
    "anatomy_identification-present": "Anatomy present",
    "anatomy_identification-missing": "Anatomy missing",
}
BASELINE_CONDITIONS = {
    "anatomy_identification-present": "background_masking",
    "anatomy_identification-missing": "anatomy_masking",
}
GROUP_COLUMNS = ["question_type", "condition", "anatomy", "model"]
MASK_DIR = DEFAULT_DATA_ROOT / "data/ctrate_segmentations"
MASK_ROOT = MASK_DIR / "final_masks"
MASK_STATS = MASK_DIR / "final_mask_voxel_sums.csv"
SIZE_COLUMN = "mean_mask_voxels"


def _mean_mask_sizes(observations, mask_root, mask_stats):
    """Average each anatomy’s mask voxel count over unique cohort scans."""
    counts = pd.read_csv(mask_stats).set_index("sample_path")
    mask_root = Path(mask_root).resolve()
    paths = set()
    for anatomy, value in observations[["anatomy", "mask_path"]].drop_duplicates().itertuples(index=False, name=None):
        for item in (value or "").split(";"):
            path = Path(item)
            if path.is_absolute():
                if not path.is_relative_to(mask_root):
                    continue
                path = path.relative_to(mask_root)
            if (len(path.parts) >= 3 and ".." not in path.parts
                    and path.parts[-2:] == (anatomy, "full_mask.nii.gz")):
                paths.add(path)

    sizes = []
    for path in sorted(paths):
        sample = str(path.parent.parent)
        column = "/".join(path.parts[-2:])
        if sample not in counts.index or column not in counts:
            continue
        count = counts.at[sample, column]
        if not np.isfinite(count) or count <= 0:
            continue
        sizes.append((path.parent.name, count))
    return pd.DataFrame(sizes, columns=["anatomy", SIZE_COLUMN]).groupby("anatomy")[SIZE_COLUMN].mean()


def summarize_accuracy(rows, *, mask_root=MASK_ROOT, mask_stats=None):
    """Return counts and accuracy per anatomy and model for the baseline pairs."""
    observations = []
    for row in rows:
        task = row.get("question_type")
        if task not in BASELINE_CONDITIONS or not _usable(row):
            continue
        condition = row["perturbation"].strip()
        if condition != BASELINE_CONDITIONS[task]:
            continue
        observations.append((task, condition, row["model"], _item(row, "run_id"),
                             anatomy_names(row), row["judge_label"] == "correct", row.get("mask_path")))
    frame = pd.DataFrame(observations, columns=["question_type", "condition", "model",
                                                "item", "anatomy", "is_correct", "mask_path"])
    # Each QA contributes once to each of its distinct anatomy labels. Ambiguous
    # repeated judgments for an item in the same condition are excluded.
    frame = frame.drop_duplicates(["model", "condition", "item"], keep=False).explode("anatomy")
    scores = (frame.groupby(GROUP_COLUMNS, as_index=False)
              .agg(correct=("is_correct", "sum"), judged=("is_correct", "size")))
    scores["accuracy_pct"] = 100 * scores["correct"] / scores["judged"]
    if mask_stats is not None and not scores.empty:
        sizes = _mean_mask_sizes(frame.dropna(subset=["anatomy"]), mask_root, mask_stats)
        scores[SIZE_COLUMN] = scores["anatomy"].map(sizes)
    return scores


def load_cohort_accuracy(benchmark_root=BENCHMARK_ROOT, models=MODEL_LABELS, *,
                         mask_root=MASK_ROOT, mask_stats=MASK_STATS):
    """Read the main shared-cohort experiment file for each requested model."""
    def judgments():
        for model in ordered_models(models):
            path = (Path(benchmark_root) / "experiments" / model / "qa_facts"
                    / COHORT_FILES["shared"])
            if not path.is_file():
                print(f"Unavailable judgments for {model}: {path}")
                continue
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        if row.get("model") == model:
                            yield row

    return summarize_accuracy(judgments(), mask_root=mask_root, mask_stats=mask_stats)


def _accuracy_matrix(scores, task, condition):
    group = scores.loc[scores["question_type"].eq(task) & scores["condition"].eq(condition)]
    if group.empty:
        raise ValueError(f"No judged anatomy results for {task} under {condition}.")
    models = ordered_models(scores["model"].unique())
    anatomies = sorted(group["anatomy"].unique(), key=str.casefold)
    return (group.pivot(index="anatomy", columns="model", values="accuracy_pct")
            .reindex(index=anatomies, columns=models))


def _title(task, condition):
    return f"{TASKS[task]} · {condition_label(condition)}"


def plot_anatomy_accuracy(scores, task, condition):
    """Plot labeled accuracy cells on a 0–100 scale."""
    matrix = _accuracy_matrix(scores, task, condition)
    anatomies, models = matrix.index, matrix.columns
    fig, ax = plt.subplots(figsize=(max(6, 3.2 + .87 * len(models)),
                                    max(3, 1.8 + .37 * len(anatomies))),
                           layout="constrained")
    cmap = plt.get_cmap("Blues").with_extremes(bad="#eaeef2")
    heatmap = ax.imshow(matrix.to_numpy(dtype=float), cmap=cmap, vmin=0, vmax=100,
                        aspect="auto", interpolation="none")
    ax.set_title(_title(task, condition), loc="left", weight="bold", pad=14)
    ax.set_xticks(range(len(models)), [MODEL_LABELS.get(model, model) for model in models],
                  rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(anatomies)), anatomies)
    ax.tick_params(which="both", length=0, pad=6)
    ax.set_xticks([i - .5 for i in range(1, len(models))], minor=True)
    ax.set_yticks([i - .5 for i in range(1, len(anatomies))], minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, row in enumerate(matrix.itertuples(index=False, name=None)):
        for j, score in enumerate(row):
            label = "—" if pd.isna(score) else f"{score:.1f}%"
            color = "white" if score >= 65 else "#172b42"
            ax.text(j, i, label, ha="center", va="center", fontsize=9, color=color)
    scale = fig.colorbar(heatmap, ax=ax, shrink=.85, pad=.025,
                         ticks=[0, 25, 50, 75, 100], format=PercentFormatter(100))
    scale.set_label("Accuracy")
    scale.outline.set_visible(False)
    return fig, ax


def plot_anatomy_dots(scores, task, condition):
    """Show model scores on one horizontal percentage scale for each anatomy."""
    matrix = _accuracy_matrix(scores, task, condition)
    models, anatomies = matrix.columns, matrix.index
    colors = _model_colors(models)
    positions = np.arange(len(anatomies))
    offsets = np.linspace(-.37, .37, len(models)) if len(models) > 1 else [0]
    markers = ('o', 's', '^', 'D', 'v', 'P', 'X', '>', '<', 'h')
    fig, ax = plt.subplots(figsize=(10, max(4, 2 + .64 * len(anatomies))), layout="constrained")
    for index, (model, offset) in enumerate(zip(models, offsets)):
        values = matrix[model].to_numpy(dtype=float)
        valid = np.isfinite(values)
        ax.scatter(values[valid], positions[valid] + offset, s=22,
                   marker=markers[index % len(markers)], color=colors[model],
                   edgecolors="white", linewidths=.45, label=MODEL_LABELS.get(model, model),
                   zorder=3)
    ax.set_title(_title(task, condition), loc="left", weight="bold", pad=14)
    ax.set(ylim=(len(anatomies) - .5, -.5), xlim=(-2, 102), xlabel="Accuracy",
           xticks=[0, 25, 50, 75, 100], yticks=positions, yticklabels=anatomies)
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.set_yticks(positions[:-1] + .5, minor=True)
    ax.grid(axis="y", which="minor", color="#e6ebf0")
    ax.grid(axis="x", color="#e6ebf0")
    ax.tick_params(which="both", length=0, pad=6)
    ax.spines[:].set_visible(False)
    fig.legend(loc="outside lower center", ncol=min(5, len(models)), frameon=False, fontsize=9)
    return fig, ax


def plot_anatomy_size_trends(scores):
    """Compare both anatomy-identification tasks against log mean mask size for each model."""
    if SIZE_COLUMN not in scores:
        raise ValueError("Anatomy size trends require mean mask voxel counts.")
    valid = scores[SIZE_COLUMN].gt(0) & np.isfinite(scores[SIZE_COLUMN])
    baseline = scores["question_type"].map(BASELINE_CONDITIONS).eq(scores["condition"])
    data = scores.loc[valid & baseline & np.isfinite(scores["accuracy_pct"])]
    if data.empty:
        raise ValueError("No anatomy-identification scores with measured mask sizes.")

    models = ordered_models(data["model"].unique())
    anatomy_sizes = (data[["anatomy", SIZE_COLUMN]].drop_duplicates("anatomy")
                     .sort_values(SIZE_COLUMN))
    styles = {
        "anatomy_identification-present": ("#087F8C", "o", "Anatomy present under\nBackground masking"),
        "anatomy_identification-missing": ("#BA4A15", "D", "Anatomy missing under\nAnatomy masking"),
    }
    ncols = min(5, len(models))
    nrows = (len(models) + ncols - 1) // ncols
    fig = plt.figure(figsize=(2.6 * ncols + 3.0,
                              max(2.65 * nrows + 1.2, .25 * len(anatomy_sizes) + 1.2)),
                     layout="constrained")
    grid = fig.add_gridspec(nrows, ncols + 1, width_ratios=[1] * ncols + [1.14],
                           hspace=.14)
    axes = {}
    anchor = None
    for i, model in enumerate(models):
        row, col = divmod(i, ncols)
        ax = fig.add_subplot(grid[row, col], sharex=anchor, sharey=anchor)
        if anchor is None:
            anchor = ax
        axes[model] = ax
        ax.axhspan(102, 116, color="#f4f7fa", linewidth=0, zorder=1)
        for j, (task, (color, marker, _)) in enumerate(styles.items()):
            group = data.loc[data["model"].eq(model) & data["question_type"].eq(task)]
            sizes = group[SIZE_COLUMN].to_numpy(dtype=float)
            accuracy = group["accuracy_pct"].to_numpy(dtype=float)
            ax.scatter(sizes, accuracy, color=color, marker=marker, s=25, alpha=.85,
                       edgecolors="white", linewidths=.5, zorder=3)
            correlation = "r = —"
            if np.unique(sizes).size >= 3:
                log_size = np.log10(sizes)
                if np.ptp(accuracy) > 0:
                    r = round(float(np.corrcoef(log_size, accuracy)[0, 1]), 2)
                    correlation = f"r = {r:+.2f}" if r else "r = 0.00"
                start, end = log_size.min(), log_size.max()
                fit = np.polynomial.Polynomial.fit(log_size, accuracy, 1)
                ax.plot(10 ** np.array([start, end]), fit([start, end]), color=color,
                        linewidth=1.6, alpha=.8)
            ax.text(.04 + .47 * j, .98, correlation, transform=ax.transAxes,
                    va="top", color=color, fontsize=11, clip_on=True)
        ax.set_title(MODEL_LABELS.get(model, model), loc="left", weight="bold", fontsize=13)
        ax.set(xscale="log", ylim=(-3, 116), yticks=[0, 25, 50, 75, 100])
        ax.margins(x=.06)
        ax.xaxis.set_major_locator(LogLocator(base=10))
        ax.xaxis.set_major_formatter(EngFormatter(sep=""))
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.tick_params(which="both", length=0, labelsize=11,
                       labelleft=col == 0, labelbottom=i + ncols >= len(models))
        ax.grid(color="#e3e9ef", linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)

    key = fig.add_subplot(grid[:, -1])
    key.set_axis_off()
    key.set_title("Mean mask size (voxels)", loc="left", weight="bold", fontsize=13)
    size_labels = anatomy_sizes[SIZE_COLUMN].map(lambda size: f"{size:,.0f}")
    key_font = 10
    key_line_spacing = 1.45
    key.text(0, .98, "\n".join(anatomy_sizes["anatomy"]), va="top", fontsize=key_font,
             linespacing=key_line_spacing)
    key.text(1, .98, "\n".join(size_labels), ha="right", va="top", fontsize=key_font,
             linespacing=key_line_spacing, color="#415466")

    handles = [
        Line2D([], [], color=color, marker=marker, label=label, markersize=5, linewidth=1.6)
        for task, (color, marker, label) in styles.items() if data["question_type"].eq(task).any()
    ]
    legend_offset = len(anatomy_sizes) * key_font * key_line_spacing + 10
    legend_anchor = offset_copy(key.transAxes, fig=fig, y=-legend_offset, units="points")
    key.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, .98),
               bbox_transform=legend_anchor, ncol=1, frameon=False, fontsize=11,
               borderaxespad=0, borderpad=0, labelspacing=.9)
    fig.supxlabel("Mean mask size (voxels, log scale) · Pearson r uses log₁₀(mask size)",
                  fontsize=12)
    fig.supylabel("Accuracy", fontsize=12)
    return fig, axes


PLOT_TYPES = {
    "heatmap": plot_anatomy_accuracy,
    "dot": plot_anatomy_dots,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, default=BENCHMARK_ROOT)
    parser.add_argument("--models", nargs="+", default=list(MODEL_LABELS))
    parser.add_argument("--mask-root", type=Path, default=MASK_ROOT)
    parser.add_argument("--mask-stats", type=Path, default=MASK_STATS)
    parser.add_argument("--output-dir", type=Path, help="Directory for the plots and scores CSV")
    args = parser.parse_args(argv)
    scores = load_cohort_accuracy(args.benchmark_root, args.models,
                                  mask_root=args.mask_root, mask_stats=args.mask_stats)
    if scores.empty:
        parser.error("No valid anatomy-identification judgments found.")
    output_dir = args.output_dir or (csv_output_dir("shared", args.benchmark_root).parent
                                     / "figures" / "anatomy_identification")
    for task, condition in BASELINE_CONDITIONS.items():
        if not scores["question_type"].eq(task).any():
            print(f"No usable judgments for {_title(task, condition)}")
            continue
        stem = f"{task.replace('-', '_')}_{condition}"
        for kind, plot in PLOT_TYPES.items():
            name = stem if kind == "heatmap" else f"{stem}_{kind}"
            fig, _ = plot(scores, task, condition)
            try:
                save_figure(fig, output_dir, name)
            finally:
                plt.close(fig)
    if scores[SIZE_COLUMN].gt(0).any():
        fig, _ = plot_anatomy_size_trends(scores)
        try:
            save_figure(fig, output_dir, "anatomy_identification_size_trends")
        finally:
            plt.close(fig)
    else:
        print("No measured anatomy mask sizes for the size trend figure.")
    scores.to_csv(output_dir / "anatomy_identification_accuracy.csv", index=False)
    print(f"Saved anatomy-identification plots and accuracy CSV to {output_dir}")


if __name__ == "__main__":
    main()
