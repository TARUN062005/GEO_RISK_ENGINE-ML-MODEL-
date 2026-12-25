"""Fail the container health check when ingestion stops completing cycles."""
from datetime import datetime, timezone
from pymongo import MongoClient
from config.settings import MONGO_URI, MONGO_DB, MONGO_COLLECTION


def healthy(row, now):
    return bool(row and row.get("completed") and 0 <= (now - row["completed"]).total_seconds()
                <= 2 * row["interval"] + 60)


if __name__ == "__main__":
    with MongoClient(MONGO_URI, tz_aware=True, serverSelectionTimeoutMS=3000) as client:
        row = client[MONGO_DB].worker_status.find_one({"_id": MONGO_COLLECTION})
        raise SystemExit(0 if healthy(row, datetime.now(timezone.utc)) else 1)
