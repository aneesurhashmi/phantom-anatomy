"""Judgment counts and rates for individual cells and pooled summaries."""

COUNT_COLUMNS = ("correct", "incorrect", "abstention")
REFERENCE_COUNT_COLUMNS = tuple(f"reference_{label}" for label in COUNT_COLUMNS)
METRICS = ("accuracy", "accuracy_answer", "abstention_rate")


def judgment_counts(labels, prefix=""):
    counts = labels.value_counts()
    return {f"{prefix}{label}": counts.get(label, 0) for label in COUNT_COLUMNS}


def rates_from_counts(table, prefix=""):
    correct, incorrect, abstention = (table[f"{prefix}{label}"] for label in COUNT_COLUMNS)
    answered = correct + incorrect
    total = answered + abstention
    return {
        "accuracy": 100 * correct / total.where(total.ne(0)),
        "accuracy_answer": 100 * correct / answered.where(answered.ne(0)),
        "abstention_rate": 100 * abstention / total.where(total.ne(0)),
    }


def with_scores(table, *, comparison=False, matched_prefix=""):
    scores = rates_from_counts(table)
    values = {f"{metric} (%)": value for metric, value in scores.items()}
    if comparison:
        reference = rates_from_counts(table, "reference_")
        matched = rates_from_counts(table, matched_prefix) if matched_prefix else scores
        for metric in METRICS:
            values[f"reference {metric} (%)"] = reference[metric]
            values[f"Δ {metric} (pp)"] = matched[metric] - reference[metric]
    return table.assign(**values)
