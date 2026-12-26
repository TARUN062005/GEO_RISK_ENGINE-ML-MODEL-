"""Combine independent weak signals for review, never for production targets."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from ml.classifier import _heuristic_classify
from ml.train.corpus import LABELS, rows
from scripts.gdelt_weak_labels import QUEUE


def candidates(paths):
    seen, titles = set(), set()
    for path in paths:
        for row in rows(path):
            if row.get("review_source") != "gdelt-weak" or row.get("status") != "pending":
                raise ValueError("Expected pending GDELT rows")
            title = " ".join(row["raw_text"].casefold().split())
            if len(title) < 15 or title in titles or row["event_id"] in seen:
                continue
            guess = _heuristic_classify(title).label
            suggestions = list(row["suggested_labels"])
            if guess in LABELS and guess not in suggestions:
                suggestions.append(guess)
            hints = []
            if re.search(r"\b(airspace|airport|flights?|airlines?|aviation)\b", title) and re.search(
                    r"clos|disrupt|cancel|suspend|restrict|delay|ground|strike|shutdown|divert|ban", title):
                hints.append("airspace")
            if re.search(r"\b(piracy|pirates?|ship hijack|vessel hijack)", title):
                hints.append("piracy")
            if not suggestions and re.search(r"\b(recipe|crossword|horoscope|box office|nba|nfl|football|premier league|baseball|celebrity)\b", title):
                hints.append("safe")
            suggestions.extend(k for k in hints if k not in suggestions)
            if not suggestions:
                continue
            seen.add(row["event_id"])
            titles.add(title)
            yield dict(row, heuristic_guess=guess, keyword_hints=hints, gdelt_suggestions=row["suggested_labels"],
                       suggested_labels=suggestions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=QUEUE/"candidates.jsonl")
    args = parser.parse_args()
    data = list(candidates(args.files))
    print(len(data), "categorized candidates", Counter(k for r in data for k in r["suggested_labels"]))
    with args.out.open("x", encoding="utf8") as out:
        for r in data:
            out.write(json.dumps(r, ensure_ascii=False)+"\n")
