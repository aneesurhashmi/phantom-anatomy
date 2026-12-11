"""Plot answer variation and frequent terms for matched shared-cohort questions."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import Affine2D
import numpy as np

from src.results.comparison_table import MATCH_FIELDS, matching_key
from src.results.masking_table import load_judgments
from src.results.output_paths import BENCHMARK_ROOT, COHORT_FILES
from src.results.table_conventions import MODEL_LABELS, TASK_LABELS, ordered_models, ordered_tasks


CONDITIONS = {"blank_image": "Blank image", "no_mask": "Full image"}
COLORS = {"Blank image": "#9B4A15", "Full image": "#176E82"}
LABELS = {"correct", "incorrect", "abstention"}
ABSTENTION_TERM = "abstention"
CLOUD_TERM_LIMIT = 60
PAIR_FIELDS = tuple(field for field in MATCH_FIELDS if field != "slice_indices")
STOP_WORDS = set("""
a about above according across after all also am an and any are as at based be
been being below between both but by can could ct described does due each evidence
examination final finding findings for from given had has have here how i
image images in indicates into is it its located may model most of on one only
or our part patient please present provided question reasoning respectively said
scan seen shows slice slices so some such suggest suggests than that the their
them there these they this those through to up upon us using visible was we were
what when where which while who will with within would you your answer appears
appear apparent assessed appears ascertained concluded concludes associated
evident observation visual viewed demonstrated demonstrates observed observing
other show therefore
""".split())
ANATOMY_PHRASES = re.compile(
    r"\b(?:(?:left|right) (?:lung|kidney|adrenal gland|upper lobe|lower lobe|middle lobe)"
    r"|both lungs|(?:upper|lower|middle) lobe|(?:ascending|descending|thoracic|abdominal) aorta"
    r"|(?:mediastinal )?lymph nodes|ground glass|main bronchi|pleural effusion)\b"
)


@dataclass(frozen=True)
class AnswerPair:
    question: str
    task: str
    scored_answers: dict[str, str]
    raw_answers: dict[str, str]
    sample_key: tuple[str, str]
    reference_answer: str


def normalize_text(text):
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        text = boxed[-1]
    else:
        text = re.split(r"\bfinal answer\s*[:：]\s*", text, flags=re.IGNORECASE)[-1]
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def normalized_answer(row):
    if row["judge_label"] == "abstention":
        return ABSTENTION_TERM
    return normalize_text(row.get("judged_prediction") or row["prediction"])


def paired_answers(path):
    by_condition = defaultdict(lambda: defaultdict(list))
    for row in load_judgments([path]):
        condition = CONDITIONS.get(row["perturbation"])
        if condition and row.get("judge_label") in LABELS and not row.get("error"):
            key = matching_key(row, PAIR_FIELDS)
            by_condition[condition][key].append(row)

    blank_image, no_mask = (by_condition[name] for name in COLORS)
    pairs = []
    for key in sorted(blank_image.keys() & no_mask.keys()):
        if len(blank_image[key]) == len(no_mask[key]) == 1:
            left, right = blank_image[key][0], no_mask[key][0]
            answers = {name: normalized_answer(row)
                       for name, row in zip(COLORS, (left, right))}
            if all(answers.values()):
                raw_answers = {
                    name: ABSTENTION_TERM if row["judge_label"] == "abstention" else
                    normalize_text((row.get("prediction") or "").rsplit("</think>", 1)[-1])
                    for name, row in zip(COLORS, (left, right))
                }
                pairs.append(AnswerPair(
                    left["question"], left["question_type"], answers, raw_answers,
                    (str(left["report_id"]), str(left["qa_id"])), left["answer"],
                ))
    return pairs


def variation(pairs, condition):
    """Probability of different answers for two cases with the same question text."""
    by_question = defaultdict(Counter)
    for pair in pairs:
        by_question[pair.question][pair.scored_answers[condition]] += 1
    possible = sum((n := sum(counts.values())) * (n - 1) for counts in by_question.values())
    same = sum(n * (n - 1) for counts in by_question.values() for n in counts.values())
    return 1 - same / possible if possible else float("nan")


def term_frequencies(pairs, condition):
    return answer_term_frequencies(pair.raw_answers[condition] for pair in pairs)


def answer_term_frequencies(answers):
    """Count a term once per answer, keeping frequent anatomical phrases intact."""
    frequencies = Counter()
    total = 0
    for total, text in enumerate(answers, start=1):
        if text == ABSTENTION_TERM:
            frequencies[ABSTENTION_TERM] += 1
            continue
        phrases = set(ANATOMY_PHRASES.findall(text))
        tokens = set(ANATOMY_PHRASES.sub(" ", text).split()) - STOP_WORDS
        frequencies.update(phrases | {token for token in tokens if token.isalpha() and len(token) > 1})
    return {term: count / total for term, count in frequencies.items()}


def plot_diversity(models):
    fig, ax = plt.subplots(figsize=(8.1, 5.6))
    fig.subplots_adjust(left=.20, right=.94, top=.81, bottom=.17)
    fig.text(.20, .95, "Answer diversity on repeated questions",
             fontsize=14, fontweight="bold", va="top")
    fig.text(.20, .895, "Exact repeated questions across CT cases in the post-filtration shared cohort",
             color="#475569", fontsize=9, va="top")
    for index, pairs in enumerate(models.values()):
        values = [variation(pairs, condition) for condition in COLORS]
        ax.plot(values, [index, index], color="#CBD5E1", lw=2, zorder=2)
        for (condition, color), value in zip(COLORS.items(), values):
            ax.scatter(value, index, s=43, c=color, zorder=3,
                       marker="o" if condition == "Blank image" else "D",
                       label=condition if index == 0 else None)
    ax.set_yticks(range(len(models)), [MODEL_LABELS.get(model, model) for model in models])
    ax.invert_yaxis()
    ax.set(xlim=(-.025, 1.025), xticks=[0, .25, .5, .75, 1],
           xlabel="Probability of different normalized answers")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="x", color="#E2E8F0")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="both", length=0, pad=7)
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 1.012), ncols=2, frameon=False)
    fig.text(.20, .035, "Only questions scored in both conditions. "
             "Judge-labeled abstentions count as one response type.",
             color="#475569", fontsize=8)
    return fig


def pack_cloud(words, xs, ys, width, height, scale):
    occupied = []
    placements = []
    for rank, (glyph, bounds, size) in enumerate(words):
        font_sizes = dict.fromkeys(max(5, size * scale * step) for step in (1, .86, .72, .58, 0))
        for font_size in font_sizes:
            half_width = bounds.width * font_size / 2 + 1.65
            half_height = bounds.height * font_size / 2 + 1.25
            left, right = xs - half_width, xs + half_width
            bottom, top = ys - half_height, ys + half_height
            fits = (left >= 4) & (right <= width - 4) & (bottom >= 2) & (top <= height - 2)
            for old_left, old_right, old_bottom, old_top in occupied:
                fits &= ((right <= old_left) | (left >= old_right)
                         | (top <= old_bottom) | (bottom >= old_top))
            positions = np.flatnonzero(fits)
            if positions.size:
                index = positions[0]
                transform = Affine2D().scale(font_size).translate(
                    xs[index] - (bounds.x0 + bounds.x1) * font_size / 2,
                    ys[index] - (bounds.y0 + bounds.y1) * font_size / 2,
                )
                placements.append((rank, glyph, transform))
                occupied.append((left[index], right[index], bottom[index], top[index]))
                break
    return placements


def draw_word_cloud(ax, frequencies, peak, palette):
    """Pack vector glyphs from the center out, reducing sizes if words do not fit."""
    panel = ax.get_position()
    fig = ax.figure
    width = panel.width * fig.get_figwidth() * 72
    height = panel.height * fig.get_figheight() * 72
    theta = np.linspace(0, 120 * np.pi, 9600)
    radius = np.linspace(0, .68, theta.size)
    xs = width * (.5 + radius * np.cos(theta))
    ys = height * (.5 + radius * np.sin(theta))
    ax.set(xlim=(0, width), ylim=(0, height), xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    terms = sorted(frequencies.items(), key=lambda item: (-item[1], item[0]))[:CLOUD_TERM_LIMIT]
    bold = FontProperties(family="DejaVu Sans", weight="bold")
    regular = FontProperties(family="DejaVu Sans")
    words = []
    for rank, (term, prevalence) in enumerate(terms):
        glyph = TextPath((0, 0), term, size=1, prop=bold if rank < 7 else regular)
        bounds = glyph.get_extents()
        size = min(6 + 34 * (prevalence / peak) ** .76, .87 * width / bounds.width)
        words.append((glyph, bounds, size))
    best = []
    for scale in (1, .84, .70, .57, .46):
        placements = pack_cloud(words, xs, ys, width, height, scale)
        if len(placements) > len(best):
            best = placements
        if len(best) == len(terms):
            break
    for rank, glyph, transform in best:
        ax.add_patch(PathPatch(glyph, transform=transform + ax.transData,
                               facecolor=palette[min(rank // 3, len(palette) - 1)],
                               edgecolor="none"))
    return [terms[rank][0] for rank, _, _ in best]


def plot_clouds(models, *, task_only=False):
    palettes = {
        "Blank image": ("#7A3210", "#934214", "#AA5219", "#A15C3A", "#855946"),
        "Full image": ("#074656", "#0E6072", "#1A6E7B", "#387880", "#486F77"),
    }
    rows = ceil(len(models) / 2)
    fig = plt.figure(figsize=(18.4, 2.84 * rows + (.36 if task_only else 1.8)), facecolor="white")
    if not task_only:
        fig.text(.035, .976, "Answer word clouds", color="#172B36",
                 fontsize=24, fontweight="bold", va="top")
        fig.text(.035, .94, "Matched blank-image and full-image answers in the post-filtration shared cohort",
                 color="#445662", fontsize=11, va="top")
        fig.text(.035, .023, "Larger terms occur in more responses within each model’s pair. "
                 "“Abstention” is a judge label.", color="#445662", fontsize=9)
    grid = fig.add_gridspec(rows, 2, left=.035, right=.965,
                           top=.98 if task_only else .906, bottom=.02 if task_only else .052,
                           wspace=.07, hspace=.11)
    for index, (model, pairs) in enumerate(models.items()):
        card = grid[index].subgridspec(3, 2, height_ratios=(.16, .10, .74), hspace=0, wspace=.025)
        heading = fig.add_subplot(card[0, :])
        heading.set_axis_off()
        heading.text(.01, .55, MODEL_LABELS.get(model, model), transform=heading.transAxes,
                     color="#172B36", fontsize=13, fontweight="bold", va="center")
        heading.plot([0, 1], [.04, .04], transform=heading.transAxes, color="#D2D9D9", lw=.7)
        frequencies = {name: term_frequencies(pairs, name) for name in COLORS}
        peak = max((value for terms in frequencies.values() for value in terms.values()), default=1)
        counts = []
        for column, (name, terms) in enumerate(frequencies.items()):
            label = fig.add_subplot(card[1, column])
            label.set_axis_off()
            image_label = name
            label.text(.03, .41, image_label, transform=label.transAxes, va="center",
                       color=palettes[name][0], fontsize=9, fontweight="bold")
            ax = fig.add_subplot(card[2, column])
            ax.set_facecolor("#F6EDE5" if name == "Blank image" else "#EAF2F2")
            counts.append(f"{name} {len(draw_word_cloud(ax, terms, peak, palettes[name]))}")
        print(f"{model} cloud terms: {', '.join(counts)}")
    return fig


def ground_truth_answers(models):
    """Use one reference per sample and verify the model clouds share those samples."""
    references = None
    for model, pairs in models.items():
        model_references = {pair.sample_key: (pair.task, pair.reference_answer) for pair in pairs}
        if len(model_references) != len(pairs):
            raise ValueError(f"{model} has duplicate sample IDs in its word clouds")
        if references is not None and model_references != references:
            raise ValueError(f"{model} has different samples or references from the other models")
        references = model_references
    tasks = defaultdict(list)
    for task, answer in (references or {}).values():
        tasks[task].append(normalize_text(answer))
    return {task: tasks[task] for task in ordered_tasks(tasks)}


def plot_ground_truth_clouds(models):
    tasks = ground_truth_answers(models)
    rows = ceil(len(tasks) / 2)
    fig = plt.figure(figsize=(12, 3.15 * rows + .3), facecolor="white")
    grid = fig.add_gridspec(rows, 2, left=.025, right=.975, top=.975, bottom=.035,
                           wspace=.055, hspace=.12)
    palette = ("#382762", "#4F3C78", "#604A86", "#695681", "#716186")
    word_counts = {}
    for index, (task, answers) in enumerate(tasks.items()):
        panel = grid[index].subgridspec(2, 1, height_ratios=(.14, .86), hspace=0)
        heading = fig.add_subplot(panel[0])
        heading.set_axis_off()
        label = TASK_LABELS.get(task, task).replace(r"\\", " ")
        heading.text(.015, .50, label, va="center", fontsize=13, fontweight="bold", color="#172B36")
        ax = fig.add_subplot(panel[1])
        ax.set_facecolor("#F2EFF6")
        frequencies = answer_term_frequencies(answers)
        drawn = draw_word_cloud(ax, frequencies, max(frequencies.values(), default=1), palette)
        word_counts[label] = {term: round(frequencies[term] * len(answers)) for term in drawn}
        print(f"{task}: {len(answers)} reference answers, {len(drawn)} cloud terms")
    return fig, word_counts


def figures_to_export(models, by_task):
    if not by_task:
        yield "blank_image_no_mask_answer_diversity", plot_diversity(models)
        yield "blank_image_no_mask_answer_clouds", plot_clouds(models)
        return

    tasks = defaultdict(dict)
    for model, pairs in models.items():
        by_task_for_model = defaultdict(list)
        for pair in pairs:
            by_task_for_model[pair.task].append(pair)
        for task, task_pairs in by_task_for_model.items():
            tasks[task][model] = task_pairs
    for task in ordered_tasks(tasks):
        print(f"{task}: matched pairs from {len(tasks[task])} models")
        yield f"answer_clouds_{task}", plot_clouds(tasks[task], task_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, default=BENCHMARK_ROOT)
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--by-task", action="store_true",
                      help="Export separate word clouds for each task with paired answers")
    mode.add_argument("--ground-truth", action="store_true",
                      help="Plot the reference answers for the same samples as the model word clouds")
    mode.add_argument("--ground-truth-terms", action="store_true",
                      help="Export the displayed ground-truth terms and their counts as text")
    args = parser.parse_args()
    output = args.output_dir or args.benchmark_root / "results/shared_cohort/figures"
    models = {}
    for model in ordered_models(MODEL_LABELS):
        path = args.benchmark_root / "experiments" / model / "qa_facts" / COHORT_FILES["shared"]
        if path.is_file() and (pairs := paired_answers(path)):
            models[model] = pairs
            print(f"{model}: {len(pairs)} pairs, "
                  + ", ".join(f"{name} {variation(pairs, name):.1%}" for name in COLORS))
    if not models:
        parser.error("No matched blank-image and full-image answers found")
    output.mkdir(parents=True, exist_ok=True)
    if args.ground_truth or args.ground_truth_terms:
        figure, word_counts = plot_ground_truth_clouds(models)
        if args.ground_truth_terms:
            path = output / "ground_truth_answer_cloud_word_counts_by_task.txt"
            sections = [f"## {task}\nGround truth  {json.dumps(counts, ensure_ascii=False)}"
                        for task, counts in word_counts.items()]
            path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
            print(f"Saved {path}")
            plt.close(figure)
            return
        figures = (("ground_truth_answer_clouds_by_task", figure),)
    else:
        figures = figures_to_export(models, args.by_task)
    for name, figure in figures:
        for suffix in ("pdf", "png"):
            path = output / f"{name}.{suffix}"
            figure.savefig(path, dpi=240)
            print(f"Saved {path}")
        plt.close(figure)


if __name__ == "__main__":
    main()
