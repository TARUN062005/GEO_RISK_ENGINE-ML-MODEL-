"""Machine evidence diagnostics only. No training or artifact publication."""
from pathlib import Path

from ml.train.labeling import freeze

OUT = Path("data/candidate-automated")


def prepare(records):
    seen = set()
    for row in records:
        title = " ".join(row["raw_text"].casefold().split())
        if (not title or title in seen or row.get("domain") != "headline"
                or row.get("review_source") != "gdelt-weak" or row.get("source") != "gdelt"):
            raise ValueError("Invalid or duplicate machine evidence")
        seen.add(title)
        yield dict(text=row["raw_text"], url=row["source_url"], event_id=row["event_id"],
                   labels=row["suggested_labels"], votes=row.get("votes", {}),
                   provenance="machine-weak-v1")


if __name__ == "__main__":
    freeze()
