"""Collect separate 15-minute GDELT archives for offline human review."""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile, BadZipFile

from scripts.gdelt_weak_labels import QUEUE, build


def download(stamp, suffix):
    name = f"{stamp}.{suffix}.zip"
    url = f"https://data.gdeltproject.org/gdeltv2/{name}"
    path = QUEUE / "archives" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(url, timeout=30) as response:
            data = response.read(32 * 1024**2)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        with ZipFile(tmp) as archive:
            if archive.namelist() != [path.stem]:
                raise ValueError("Unexpected GDELT archive")
        tmp.replace(path)
    return path, dict(url=url, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def collect(end, count, output):
    seen, titles, sources = set(), set(), []
    pending = []
    for offset in range(count):
        stamp = (end - timedelta(minutes=15*offset)).strftime("%Y%m%d%H%M%S")
        parts = []
        for kind in ("export.CSV", "gkg.csv"):
            try:
                path, provenance = download(stamp, kind)
                sources.append(provenance)
                parts.append(path)
            except (OSError, ValueError, BadZipFile) as exc:
                print(stamp, kind, "unavailable:", type(exc).__name__)
                parts.append(None)
        for row in build(*parts):
            title = " ".join(row["raw_text"].casefold().split())
            if row["event_id"] in seen or title in titles:
                continue
            seen.add(row["event_id"])
            titles.add(title)
            pending.append(row)
    if not pending:
        raise SystemExit("No titles found. No output written.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8") as out:
        for row in pending:
            out.write(json.dumps(row, ensure_ascii=False)+"\n")
    output.with_suffix(".sources.json").write_text(json.dumps(sources, indent=2), encoding="utf8")
    print("Pending:", len(pending), "with suggestions:", sum(bool(r["suggested_labels"]) for r in pending),
          "Events + GKG:", sum(len(r["batches"]) > 1 for r in pending))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("utc_end", help="UTC timestamp YYYYMMDDHHMMSS at 15-minute boundary")
    parser.add_argument("--count", type=int, default=4, choices=range(1, 13))
    parser.add_argument("--out", type=Path, default=QUEUE/"batch.jsonl")
    args = parser.parse_args()
    end = datetime.strptime(args.utc_end, "%Y%m%d%H%M%S")
    if end.second or end.minute % 15:
        parser.error("Use a 15-minute boundary")
    collect(end, args.count, args.out)
