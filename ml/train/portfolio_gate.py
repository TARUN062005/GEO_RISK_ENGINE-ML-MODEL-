"""Mode B offline checks. Passing this module alone cannot enable serving."""
from collections import Counter
import math

from ml.train.corpus import LABELS, MIN_PER_CLASS, MIN_ROWS


def corpus_blockers(records):
    counts = Counter()
    ids = set()
    issues = set()
    for row in records:
        labels = set(row.get("labels", []))
        if not labels or "unknown" in labels:
            continue
        if not labels.issubset(LABELS) or ("safe" in labels and len(labels) > 1):
            issues.add("invalid labels")
            continue
        item = row.get("item")
        if not item or item in ids:
            issues.add("missing or repeated id")
            continue
        if row.get("review_source") == "ai":
            if (row.get("status") != "ai_reviewed" or not row.get("model")
                    or not row.get("date")):
                issues.add("missing AI provenance")
                continue
        elif (row.get("review_source"), row.get("status")) != ("human", "approved"):
            issues.add("unapproved")
            continue
        ids.add(item)
        counts.update(labels)
    if len(ids) < MIN_ROWS:
        issues.add("too few reviewed examples")
    for name in LABELS:
        if counts[name] < MIN_PER_CLASS:
            issues.add(f"{name} needs {MIN_PER_CLASS-counts[name]}")
    return sorted(issues)


def quality_blockers(candidate, keywords, reference, *, final):
    """Use aligned reports for the same immutable rows, without dropping any class."""
    def metric(value):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid metric")
        return value

    def macro(report):
        if set(report["classes"]) != set(LABELS):
            raise ValueError("Incomplete taxonomy")
        return sum(metric(report["classes"][k]["f1"]) for k in LABELS) / len(LABELS)

    issues = []
    score = macro(candidate)
    if score < .70:
        issues.append("macro F1")
    if metric(candidate["brier"]) >= metric(candidate["prevalence_brier"]):
        issues.append("prevalence")
    if metric(candidate["brier"]) > metric(reference["brier"]):
        issues.append("Brier regression")
    for label in LABELS:
        rec = candidate["classes"][label]
        if metric(rec["recall"]) < .40:
            issues.append("recall " + label)
        if type(rec["support"]) is not int or rec["support"] < (50 if final else 1):
            issues.append("support " + label)
    for name, other in (("keyword", keywords), ("reference", reference)):
        if not candidate["split_hash"] or candidate["split_hash"] != other["split_hash"]:
            raise ValueError("Unmatched exam")
        if score < macro(other):
            issues.append("macro regression " + name)
        for label in LABELS:
            if candidate["classes"][label]["f1"] < other["classes"][label]["f1"]:
                issues.append(f"{label} regression {name}")
    return issues
