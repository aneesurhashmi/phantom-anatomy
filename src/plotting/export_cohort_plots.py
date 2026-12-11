#!/usr/bin/env python3
"""Export shared cohort distribution and dataset filtration plots.

The script saves four figures as vector PDF and PNG: anatomy donuts per QA
type, paired anatomy/QA-type
donuts for the final cohort, VQA-type counts by filtration condition, and anatomy
counts by filtration condition.

Example:
    python -m src.plotting.export_cohort_plots
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties

# Allow direct execution from outside the repository root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.bench.cohort_summary import count_cohort_votes
from src.plotting.result_views import save_figure


from src.bench.cohort_paths import (
    DEFAULT_BENCHMARK_ROOT, DEFAULT_DATA_ROOT, shared_cohort_path,
)

DEFAULT_COHORT_PATH = shared_cohort_path()
DEFAULT_INPUT_PATH = DEFAULT_DATA_ROOT / "outputs/agentic_v3/qa_facts.jsonl"
CONDITION_ORDER = [
    "Final Cohort",
    "Correct-answer Filter",
    "Blank Image Filter",
    "Input",
]
FONT_SCALE = 1.5
QA_LABELS = {
    "anatomy_identification-present": "Present Anatomy Identification",
    "anatomy_identification-missing": "Missing Anatomy Identification",
    "anatomy_status": "Anatomy Status",
    "laterality": "Laterality",
    "findings_grounding": "Findings Grounding",
    "sub_anatomy_localization": "Sub-anatomy Localization",
}


def count_anatomy_qa_type(records, exclude=None):
    """Count input VQA questions and distinct anatomies linked to each one."""
    qa_types = Counter()
    anatomies = Counter()
    anatomy_by_qa_type = {}
    for datum in records:
        facts = {
            str(fact["fact_id"]): fact
            for fact in datum.get("facts", [])
            if isinstance(fact, dict) and fact.get("fact_id") is not None
        }
        for qa in datum.get("vqa_pairs", []):
            qa_type = str(qa.get("question_type") or "unknown")
            if exclude and exclude in qa_type:
                continue
            qa_types[qa_type] += 1
            linked_anatomies = set()
            for fact_id in qa.get("fact_ids", []):
                fact = facts.get(str(fact_id), {})
                fact = fact.get("candidate", fact)
                anatomy = fact.get("anatomical_object") or fact.get("anatomy")
                if anatomy:
                    linked_anatomies.add(str(anatomy).strip())
            anatomies.update(linked_anatomies)
            anatomy_by_qa_type.setdefault(qa_type, Counter()).update(linked_anatomies)
    return {"anatomy": anatomies, "qa_type": qa_types,
            "anatomy_by_qa_type": anatomy_by_qa_type}


def load_filtration_counts(cohort_path, votes_csv=None, input_path=DEFAULT_INPUT_PATH,
                     exclude=None, blank_image_input=None,
                     correct_answer_input=None):
    """Return the four count groups used in the notebook's filtration bars."""
    cohort_path = Path(cohort_path).expanduser().resolve()
    input_path = Path(input_path).expanduser().resolve()
    if (blank_image_input is None) != (correct_answer_input is None):
        raise ValueError("Supply both blank-image (blank_image) and correct-answer (correct_answer) filtering inputs for a model cohort")
    model_conditions = blank_image_input is not None
    if model_conditions and votes_csv is not None:
        raise ValueError("Model condition inputs and a shared vote CSV cannot be combined")
    if model_conditions:
        blank_image_input = Path(blank_image_input).expanduser().resolve()
        correct_answer_input = Path(correct_answer_input).expanduser().resolve()
        required = (cohort_path, input_path, blank_image_input, correct_answer_input)
    else:
        votes_csv = (
            Path(votes_csv).expanduser().resolve()
            if votes_csv is not None
            else cohort_path.with_name(f"{cohort_path.stem}_votes.csv")
        )
        required = (cohort_path, votes_csv, input_path)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required cohort input not found: {path}")

    if model_conditions:
        counts = {}
        for condition, path in (("Final Cohort", cohort_path),
                            ("Correct-answer Filter", correct_answer_input),
                            ("Blank Image Filter", blank_image_input)):
            with path.open(encoding="utf-8") as stream:
                counts[condition] = count_anatomy_qa_type(
                    (json.loads(line) for line in stream if line.strip()), exclude=exclude,
                )
    else:
        counts = count_cohort_votes(
            cohort_csv_path=votes_csv,
            cohort_path=cohort_path,
            exclude=exclude,
        )
        counts["Final Cohort"] = counts.pop("total")
        counts["Correct-answer Filter"] = counts.pop("correct_answer")
        counts["Blank Image Filter"] = counts.pop("blank_image")

    with input_path.open(encoding="utf-8") as stream:
        input_records = [json.loads(line) for line in stream if line.strip()]
    counts["Input"] = count_anatomy_qa_type(input_records, exclude=exclude)

    for group in counts.values():
        group["qa_type"] = {
            QA_LABELS.get(name, str(name).replace("_", " ").title()): count
            for name, count in group["qa_type"].items()
        }
    return counts


def draw_donut_legend(ax, labels, colors, *, columns=4, wrap_chars=16, font_size=13,
                      align_marker_to_first_line=False):
    """Draw a legend with shared row heights for wrapped labels."""
    ax.set_axis_off()
    labels = [textwrap.fill(label, wrap_chars) for label in labels]
    height_points = ax.get_position().height * ax.figure.get_figheight() * 72
    top_points = 0
    for start in range(0, len(labels), columns):
        row_labels = labels[start:start + columns]
        row_height = max(label.count("\n") + 1 for label in row_labels) * font_size * 1.2
        y = 1 - (top_points + row_height / 2) / height_points
        label_y, marker_y, alignment = y, y, "center"
        if align_marker_to_first_line:
            label_y = 1 - top_points / height_points
            marker_y = label_y - font_size * .6 / height_points
            alignment = "top"
        for column, label in enumerate(row_labels):
            x = column / columns + .015
            ax.add_artist(Line2D(
                [x], [marker_y], marker="s", markersize=font_size - 1,
                markeredgewidth=0, color=colors[start + column],
                linestyle="none", transform=ax.transAxes,
            ))
            ax.text(
                x + .025, label_y, label, transform=ax.transAxes,
                ha="left", va=alignment, fontsize=font_size, linespacing=1.2,
            )
        top_points += row_height + font_size * .8


def plot_donut_simple(counter, *, ax, title, cmap_name="tab20c", width=.42,
                      label_map=None, pretty=True, wrap_chars=None,
                      min_frac_inside=.035,
                      font_size=10 * FONT_SCALE,
                      sort=True, legend_ax=None, legend_cols=4, show_counts=True,
                      color_map=None, show_names=True, align_legend_marker_to_first_line=False):
    """Draw a donut, optionally moving category names to a separate legend axis."""
    items = [(key, value) for key, value in counter.items() if value > 0]
    if sort:
        items.sort(key=lambda item: -item[1])
    if not items:
        raise ValueError(f"No positive counts available for donut: {title}")
    cats, vals = zip(*items)
    total, n = sum(vals), len(items)
    cmap = plt.get_cmap(cmap_name)
    colors = ([color_map[category] for category in cats] if color_map is not None else
              [cmap(x) for x in (np.linspace(0, 1, n) if n > 1 else [0])])

    def display(category):
        if label_map and category in label_map:
            return label_map[category]
        label = str(category).replace("_", " ")
        return label[:1].upper() + label[1:] if pretty else str(category)

    wedges, _ = ax.pie(
        vals,
        radius=1,
        startangle=90,
        counterclock=False,
        colors=colors,
        wedgeprops={"width": width, "edgecolor": "white", "linewidth": 1.5},
    )
    angles = [((wedge.theta1 + wedge.theta2) / 2) % 360 for wedge in wedges]
    xs = [np.cos(np.deg2rad(angle)) for angle in angles]
    ys = [np.sin(np.deg2rad(angle)) for angle in angles]
    r_mid = 1 - width / 2
    outside = []
    for i, (category, value) in enumerate(zip(cats, vals)):
        name = textwrap.fill(display(category), wrap_chars) if wrap_chars else display(category)
        if not show_names:
            name = ""
        stats = f"{value / total:.1%}"
        if show_counts:
            stats += f"\n({value:,})"
        if value / total >= min_frac_inside:
            r, g, b, _ = colors[i]
            luminance = .299 * r + .587 * g + .114 * b
            ax.text(
                r_mid * xs[i], r_mid * ys[i], stats,
                ha="center", va="center", fontsize=font_size - .75,
                linespacing=1.25, color="black" if luminance > .55 else "white",
            )
            outside.append(name if legend_ax is None else "")
        else:
            outside.append(
                f"{name}\n{stats}".strip()
                if legend_ax is None else stats
            )

    if legend_ax is not None:
        draw_donut_legend(
            legend_ax, [display(category) for category in cats], colors,
            columns=legend_cols, wrap_chars=wrap_chars or 16, font_size=font_size - 2,
            align_marker_to_first_line=align_legend_marker_to_first_line,
        )

    renderer = ax.figure.canvas.get_renderer()
    widths = []
    for label in outside:
        probe = ax.text(0, 0, label, fontsize=font_size)
        widths.append(probe.get_window_extent(renderer).width)
        probe.remove()
    line_counts = [label.count("\n") + 1 if label else 0 for label in outside]
    radius = 1.12
    limit_x = limit_y = 1.8
    for _ in range(5):
        ax.set_xlim(-limit_x, limit_x)
        ax.set_ylim(-limit_y, limit_y)
        ax.set(aspect="equal")
        ax.apply_aspect()
        pixels_per_unit = (
            ax.transData.transform((1, 0))[0]
            - ax.transData.transform((0, 0))[0]
        )
        line_height = font_size * ax.figure.dpi / 72 * 1.3 / pixels_per_unit
        label_y = [radius * y for y in ys]
        for side in (1, -1):
            indices = sorted(
                (i for i in range(n) if outside[i] and (xs[i] >= 0) == (side > 0)),
                key=lambda i: -label_y[i],
            )
            for first, second in zip(indices, indices[1:]):
                label_y[second] = min(
                    label_y[second],
                    label_y[first] - (line_counts[first] + line_counts[second])
                    / 2 * line_height,
                )
        label_x = [
            (1 if xs[i] >= 0 else -1)
            * np.sqrt(max(radius**2 - label_y[i]**2, .25**2))
            for i in range(n)
        ]
        limit_x = max(
            1.2,
            max(abs(label_x[i]) + widths[i] / pixels_per_unit for i in range(n)),
        ) + .05
        limit_y = max(
            1.2,
            max(abs(label_y[i]) + line_counts[i] * line_height / 2 for i in range(n)),
        ) + .05

    for i in range(n):
        if not outside[i]:
            continue
        side = 1 if xs[i] >= 0 else -1
        if abs(label_y[i] - radius * ys[i]) > .5 * line_height:
            ax.plot(
                [xs[i], label_x[i] - side * .02], [ys[i], label_y[i]],
                color="#9A9A9A", lw=.8, zorder=1,
            )
        ax.text(
            label_x[i], label_y[i], outside[i],
            ha="left" if side > 0 else "right", va="center", fontsize=font_size,
            linespacing=1.2,
            multialignment="left" if side > 0 else "right",
        )
    ax.set_xlim(-limit_x, limit_x)
    ax.set_ylim(-limit_y, limit_y)
    ax._donut_data_limits = (limit_x, limit_y)
    if title:
        ax.set_title(title, fontsize=font_size + 9, fontweight="bold", pad=10)
    return ax


def plot_grouped_bars(data, key, *, group_order=CONDITION_ORDER, title=None,
                      sort_by="sum", show_values=True, show_zeros=False,
                      xlabel="Count"):
    """Plot one metric as horizontal grouped bars across filtration conditions."""
    groups = list(group_order)
    missing = [group for group in groups if group not in data]
    if missing:
        raise ValueError(f"Missing filtration groups: {', '.join(missing)}")
    counters = {group: data[group][key] for group in groups}
    categories = list(dict.fromkeys(
        category for group in groups for category in counters[group]
    ))
    if sort_by == "sum":
        categories.sort(key=lambda category: -sum(
            counters[group].get(category, 0) for group in groups
        ))
    elif sort_by in groups:
        categories.sort(key=lambda category: -counters[sort_by].get(category, 0))
    if not categories:
        raise ValueError(f"No categories available for grouped bar plot: {key}")

    n_groups = len(groups)
    bar_height = .76 / n_groups
    height = max(4.2, len(categories) * (.18 * n_groups + .24) + 2.2)
    fig, ax = plt.subplots(
        figsize=(13, height), layout="constrained", facecolor="white",
    )
    ax.set_facecolor("white")
    y = np.arange(len(categories))
    vmax = max(
        counters[group].get(category, 0)
        for group in groups for category in categories
    )
    scale = max(vmax, 1)
    for boundary in np.arange(.5, len(categories) - .5, 1):
        ax.axhline(boundary, color="#EFF1F4", linewidth=.7, zorder=0)

    base_colors = [
        "#4477AA", "#EE9977", "#228877", "#AA77AA",
        "#CC6677", "#66AABB", "#AA9944", "#779955",
    ]
    color_index = 0
    colors = {}
    for group in groups:
        if group == "Final Cohort":
            colors[group] = "#9AA3AD"
        else:
            colors[group] = base_colors[color_index % len(base_colors)]
            color_index += 1

    for i, group in enumerate(groups):
        offset = (i - (n_groups - 1) / 2) * bar_height
        values = [counters[group].get(category, 0) for category in categories]
        bars = ax.barh(
            y + offset, values, height=bar_height * .86, color=colors[group],
            edgecolor="none",
            label=f"{group}  (n={sum(counters[group].values()):,})",
            zorder=3,
        )
        if show_values:
            labels = [
                f"{value:,}" if value != 0 or show_zeros else ""
                for value in values
            ]
            ax.bar_label(
                bars, labels=labels, padding=5,
                fontsize=FONT_SCALE * (8.5 if n_groups <= 3 else 7.5),
                color="#46515E",
            )

    ax.set_yticks(y)
    ax.set_yticklabels(categories, fontsize=10 * FONT_SCALE, color="#344054")
    ax.set_ylim(len(categories) - .45, -.55)
    ax.set_xlim(0, scale * (1.18 if show_values else 1.05))
    ax.set_xlabel(xlabel, fontsize=10 * FONT_SCALE, color="#667085", labelpad=10)
    fig.suptitle(
        title or key.replace("_", " ").title(),
        fontsize=14 * FONT_SCALE, fontweight="bold", color="#1D2939",
    )
    ax.legend(
        loc="lower left", bbox_to_anchor=(0, 1.015), ncol=min(n_groups, 3),
        frameon=False, fontsize=9 * FONT_SCALE, labelcolor="#475467", handlelength=1.2,
        handleheight=.9, handletextpad=.6, columnspacing=1.8, borderaxespad=0,
    )
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x", color="#E4E7EC", linewidth=.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.tick_params(
        axis="x", length=0, pad=7, labelsize=9 * FONT_SCALE, colors="#667085"
    )
    return fig, ax


def create_cohort_figures(counts, organ_image_path=None):
    """Create the paired donuts with examples and the two grouped-bar figures."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    figure_width = 25.5
    example_width = 11 / figure_width
    donut_panel_width = (1 - example_width) / 2
    donut_panel_lefts = (0, donut_panel_width)
    donut_centers = [left + donut_panel_width / 2 for left in donut_panel_lefts]
    panel_inset = .01
    donut_fig = plt.figure(figsize=(figure_width, 10), facecolor="white")
    donut_axes = [
        donut_fig.add_axes((left, .25, donut_panel_width, .66))
        for left in donut_panel_lefts
    ]
    anatomy_legend_ax, qa_legend_ax = [
        donut_fig.add_axes((
            left + panel_inset, .07, donut_panel_width - 2 * panel_inset, .21,
        ))
        for left in donut_panel_lefts
    ]
    plot_donut_simple(
        counts["Final Cohort"]["anatomy"], ax=donut_axes[0],
        title=None, wrap_chars=12, legend_ax=anatomy_legend_ax, legend_cols=4,
        show_counts=False, font_size=18, align_legend_marker_to_first_line=True,
    )
    plot_donut_simple(
        counts["Final Cohort"]["qa_type"], ax=donut_axes[1],
        title=None, wrap_chars=17, legend_ax=qa_legend_ax, legend_cols=3,
        font_size=18, align_legend_marker_to_first_line=True,
    )
    if organ_image_path is not None:
        organ_image = plt.imread(organ_image_path)
        image_height, image_width = organ_image.shape[:2]
        # Fill most of the .58-radius hole; the white image corners are clipped
        # to the hole so the illustration can sit closer to its inner border.
        image_scale = .65 / np.hypot(image_width / 2, image_height / 2)
        half_width, half_height = image_width * image_scale / 2, image_height * image_scale / 2
        for ax in donut_axes:
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            center_image = ax.imshow(
                organ_image, extent=(-half_width, half_width, -half_height, half_height),
                interpolation="lanczos", zorder=2,
            )
            center_image.set_clip_path(plt.Circle((0, 0), .575, transform=ax.transData))
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
    donut_fig.text(
        donut_centers[0], .96, "Anatomy Distribution", ha="center", va="center",
        fontsize=10 * FONT_SCALE + 9, fontweight="bold",
    )
    donut_fig.text(
        donut_centers[1], .96, "VQA Type Distribution", ha="center", va="center",
        fontsize=10 * FONT_SCALE + 9, fontweight="bold",
    )
    example_left = 2 * donut_panel_width
    example_ax = donut_fig.add_axes((example_left, .07, example_width, .83))
    example_ax.set_axis_off()
    donut_fig.text(
        example_left + example_width / 2, .96, "Representative VQA Examples",
        ha="center", va="center",
        fontsize=10 * FONT_SCALE + 9, fontweight="bold", color="#253247",
    )
    donut_fig.add_artist(Line2D(
        [example_left, example_left], [.07, .90], transform=donut_fig.transFigure,
        color="#CBD5E1", linewidth=.8,
    ))
    qa_examples = [
        ("Anatomy Status",
         "What is the appearance of the heart?",
         "Heart contour and size are normal."),
        ("Findings grounding",
         "Which anatomical structure contains the millimetric calcific nodules?",
         "The right lung."),
        ("Laterality",
         "On which side are the atelectatic changes more prominent?",
         "On the left."),
        ("Sub-anatomy localization",
         "Where in the left lung are the ground-glass infiltrative areas located?",
         "In the upper lobe."),
        ("Present Anatomy Identification",
         "Which anatomical structure is visible in the CT scan?",
         "Kidneys."),
        ("Missing Anatomy Identification",
         "Identify the thoracic anatomical structure that is not visible in the scan.",
         "Left lung."),
    ]
    panel_height_points = donut_fig.get_figheight() * example_ax.get_position().height * 72
    heading_size = 20
    body_size = 19
    renderer = donut_fig.canvas.get_renderer()
    body_font = FontProperties(family=plt.rcParams["font.family"], size=body_size)
    available_width = example_ax.get_window_extent(renderer).width * .94

    def wrap_example(text):
        # Use rendered text width so wrapping fills the panel at any font size.
        lines = []
        line = ""
        for word in text.split():
            candidate = f"{line} {word}" if line else word
            width = renderer.get_text_width_height_descent(candidate, body_font, False)[0]
            if line and width > available_width:
                lines.append(line)
                line = f"   {word}"
            else:
                line = candidate
        if line:
            lines.append(line)
        return "\n".join(lines)

    y = .98
    for heading, question, answer in qa_examples:
        example_ax.text(
            .04, y, heading, transform=example_ax.transAxes,
            ha="left", va="top", fontsize=heading_size,
            fontweight="bold", color="#3B5B92",
        )
        y -= (heading_size * 1.25 + 4) / panel_height_points
        question_lines = wrap_example(f"Q: {question}")
        answer_lines = wrap_example(f"A: {answer}")
        qa_text = f"{question_lines}\n{answer_lines}"
        example_ax.text(
            .04, y, qa_text, transform=example_ax.transAxes,
            ha="left", va="top", fontsize=body_size, color="black",
            linespacing=1.2,
        )
        line_count = qa_text.count("\n") + 1
        y -= (line_count * body_size * 1.2 + 14) / panel_height_points

    qa_fig, _ = plot_grouped_bars(
        counts, "qa_type", title="VQA Counts Across Filtration Conditions",
    )
    anatomy_fig, _ = plot_grouped_bars(
        counts, "anatomy", title="Anatomy Counts Across Filtration Conditions",
    )
    return {
        "cohort_final_distributions": donut_fig,
        "cohort_qa_filtration_counts": qa_fig,
        "cohort_anatomy_filtration_counts": anatomy_fig,
    }


def create_anatomy_by_qa_type_figure(anatomy_by_qa_type):
    """Compare anatomy percentages within each QA type using a common color key."""
    qa_order = ["anatomy_status", "findings_grounding", "laterality",
                "sub_anatomy_localization", "anatomy_identification-present",
                "anatomy_identification-missing"]
    totals = Counter()
    for qa_type in qa_order:
        totals.update(anatomy_by_qa_type.get(qa_type, {}))
    anatomies = [name for name, value in totals.most_common() if value > 0]
    colors = plt.get_cmap("tab20c")(np.linspace(0, 1, len(anatomies)))
    color_map = dict(zip(anatomies, colors))
    fig = plt.figure(figsize=(24, 17), facecolor="white")
    grid = fig.add_gridspec(
        3, 3, height_ratios=[1, 1, .36],
        left=.03, right=.97, top=.94, bottom=.02, hspace=.20, wspace=.12,
    )
    axes = []
    for index, qa_type in enumerate(qa_order):
        ax = fig.add_subplot(grid[index // 3, index % 3])
        counter = anatomy_by_qa_type.get(qa_type, {})
        title = textwrap.fill(QA_LABELS[qa_type], width=32)
        if not any(value > 0 for value in counter.values()):
            ax.set_axis_off()
            ax.set_title(title, fontsize=24, fontweight="bold", pad=10)
            ax.text(.5, .5, "No anatomy data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=18, color="#667085")
            continue
        plot_donut_simple(
            counter, ax=ax, title=None, color_map=color_map,
            show_counts=False, show_names=False, font_size=17,
        )
        ax.set_title(title, fontsize=24, fontweight="bold", pad=10)
        axes.append(ax)
    if axes:
        limit_x = max(ax._donut_data_limits[0] for ax in axes)
        limit_y = max(ax._donut_data_limits[1] for ax in axes)
        for ax in axes:
            ax.set_xlim(-limit_x, limit_x)
            ax.set_ylim(-limit_y, limit_y)
    draw_donut_legend(
        fig.add_subplot(grid[2, :]),
        [name.replace("_", " ") for name in anatomies], colors,
        columns=4, wrap_chars=22, font_size=16,
    )
    return fig


def export_cohort_plots(cohort_path=DEFAULT_COHORT_PATH, votes_csv=None,
                        input_path=DEFAULT_INPUT_PATH, output_dir=None,
                        exclude=None, blank_image_input=None,
                        correct_answer_input=None, organ_image_path=None):
    cohort_path = Path(cohort_path).expanduser().resolve()
    output_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else cohort_path.parent.parent / "figures"
    )
    counts = load_filtration_counts(
        cohort_path, votes_csv=votes_csv, input_path=input_path, exclude=exclude,
        blank_image_input=blank_image_input, correct_answer_input=correct_answer_input,
    )
    figures = create_cohort_figures(counts, organ_image_path)
    saved = []
    try:
        with cohort_path.open(encoding="utf-8") as stream:
            final_counts = count_anatomy_qa_type(
                (json.loads(line) for line in stream if line.strip()), exclude=exclude,
            )
        figures["cohort_anatomy_by_qa_type"] = create_anatomy_by_qa_type_figure(
            final_counts["anatomy_by_qa_type"],
        )
        for name, fig in figures.items():
            paths = save_figure(fig, output_dir, name)
            saved.extend(paths)
            for path in paths:
                print(f"Saved: {path}", flush=True)
    finally:
        for fig in figures.values():
            plt.close(fig)
    return saved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-path", type=Path,
                        help="Shared cohort JSONL.")
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCHMARK_ROOT,
                        help="Benchmark root containing cohorts/ and dataset_filtration/.")
    parser.add_argument("--votes-csv", type=Path,
                        help="Vote summary CSV (default: matching *_votes.csv sibling).")
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH,
                        help="Pre-filter input qa_facts.jsonl used as the first bar condition.")
    parser.add_argument("--output-dir", type=Path,
                        help="Output folder (default: beside qa_facts/).")
    parser.add_argument("--organ-image", type=Path, help="Optional illustration for the donut centers")
    parser.add_argument("--exclude", default=None,
                        help="Optional question-type prefix excluded at all conditions (default: include all QA types).")
    args = parser.parse_args(argv)
    export_cohort_plots(
        cohort_path=args.cohort_path or shared_cohort_path(args.benchmark_root.expanduser()),
        votes_csv=args.votes_csv,
        input_path=args.input_path,
        output_dir=args.output_dir,
        exclude=args.exclude,
        organ_image_path=args.organ_image,
    )


if __name__ == "__main__":
    main()
