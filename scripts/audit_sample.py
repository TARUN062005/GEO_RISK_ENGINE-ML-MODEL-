"""Export fifty predictions for independent review or record their aggregate outcomes."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import json

from ml.train.corpus import LABELS, rows
from scripts.review import ELIGIBLE

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, help="Completed local audit JSONL")
    args = parser.parse_args()
    folder = Path("data/audits")
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    quarter = f"{now.year}-Q{(now.month-1)//3+1}"
    sample = folder/f"{quarter}.jsonl"
    if args.record:
        decisions = list(rows(args.record))
        predictions = {r["event_id"]: r["prediction"] for r in rows(sample)}
        if (len(decisions) != 50 or len(predictions) != 50 or
                {d["event_id"] for d in decisions} != set(predictions) or
                any(d.get("reviewed_label") not in LABELS or not d.get("reviewed_by") for d in decisions)):
            raise SystemExit("Expected explicit decisions on all 50 sampled ids")
        with Path("ml/artifacts/audit_history.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(quarter=quarter, recorded=now.isoformat(), total=50,
                                    matches=sum(d["reviewed_label"] == predictions[d["event_id"]]
                                                for d in decisions)))+"\n")
    else:
        from pymongo import MongoClient
        from config.settings import MONGO_URI, MONGO_DB, MONGO_COLLECTION
        with MongoClient(MONGO_URI) as client:
            records = list(client[MONGO_DB][MONGO_COLLECTION].aggregate([
                {"$match": {**ELIGIBLE, "ml.label": {"$in": list(LABELS)}}},
                {"$sample": {"size": 50}},
                {"$project": {"_id": 0, "event_id": {"$toString": "$_id"}, "raw_text": 1,
                              "source_url": 1, "prediction": "$ml.label", "version": "$ml.model_version",
                              "method": "$ml.classification_method"}}]))
        if len(records) != 50:
            raise SystemExit("Insufficient predictions")
        with sample.open("x", encoding="utf8") as f:
            for row in records:
                f.write(json.dumps(row)+"\n")
