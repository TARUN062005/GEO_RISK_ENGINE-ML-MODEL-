"""Build a local review queue from GDELT 2 Events, GKG 2.1 and optional DOC titles."""
import argparse
import asyncio
import hashlib
import html
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from zipfile import ZipFile

QUEUE = Path("data/review_queue")
ROOT_LABEL = {"04": "diplomacy", "05": "diplomacy", "14": "protest",
              "15": "military", "19": "conflict", "20": "conflict"}
THEMES = {"ARMEDCONFLICT": "conflict", "MILITARY": "military", "PROTEST": "protest",
          "TERROR": "terrorism", "SANCTIONS": "sanctions", "PIRACY": "piracy",
          "CYBER_ATTACK": "cyber", "NATURAL_DISASTER": "disaster",
          "MANMADE_DISASTER": "disaster", "SHIPPING": "shipping",
          "AIRSPACE_CLOSURE": "airspace", "DIPLOMACY": "diplomacy"}


def key(url):
    try:
        p = urlsplit(url.strip())
        if p.scheme in ("http", "https") and p.hostname and not p.username and not p.password:
            return urlunsplit((p.scheme, p.netloc.lower(), p.path or "/", p.query, ""))
    except ValueError:
        pass
    return None


def records(path, size):
    if not path:
        return
    with ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            if info.file_size > 256 * 1024**2:
                raise ValueError("Expected a single 15-minute GDELT batch")
            with archive.open(info) as stream:
                for line in stream:
                    row = line.decode("utf-8", "replace").rstrip("\r\n").split("\t")
                    if len(row) == size:
                        yield info.filename, row


def number(text):
    try:
        val = float(text)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def build(events=None, gkg=None, docs=()):
    links = defaultdict(lambda: {"ids": set(), "roots": set(), "themes": set(), "batches": set(),
                                 "goldstein": [], "tone": None})
    for batch, row in records(events, 61):
        url = key(row[60])
        if not url:
            continue
        item = links[url]
        item["batches"].add(batch)
        if row[0]:
            item["ids"].add(row[0])
        item["roots"].add(row[28].zfill(2))
        score = number(row[30])
        if score is not None:
            item["goldstein"].append(score)
    for batch, row in records(gkg, 27):
        url = key(row[4])
        if not url:
            continue
        item = links[url]
        item["batches"].add(batch)
        item["themes"].update(filter(None, row[7].split(";")))
        item["tone"] = number(row[15].split(",")[0])
        match = re.search(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", row[26], re.I)
        if match:
            item["title"] = html.unescape(match[1]).strip()
            item["title_source"] = "gkg-page-title"
    for doc in docs:
        url = key(doc.get("url") or doc.get("source_url") or "")
        title = doc.get("title") or doc.get("raw_text") or doc.get("text")
        if url in links and title:
            links[url].update(title=title.strip(), title_source="doc")
    for url, item in sorted(links.items()):
        if not item.get("title"):
            continue
        labels = {ROOT_LABEL[r] for r in item["roots"] if r in ROOT_LABEL}
        labels.update(THEMES[t] for t in item["themes"] if t in THEMES)
        goldstein = min(item["goldstein"], default=None)
        tone = item["tone"]
        severe = (goldstein is not None and goldstein <= -7) or (tone is not None and tone <= -8)
        intensity = int(severe) if goldstein is not None or tone is not None else None
        yield dict(event_id="gdelt-"+hashlib.sha256(url.encode()).hexdigest(),
                   raw_text=item["title"], source_url=url, publisher=urlsplit(url).hostname,
                   source="gdelt", domain="headline", title_source=item["title_source"],
                   review_source="gdelt-weak", status="pending", suggested_labels=sorted(labels),
                   suggested_intensity=intensity, goldstein_min=goldstein, tone=tone,
                   gdelt_event_ids=sorted(item["ids"]), themes=sorted(item["themes"]), cameo_roots=sorted(item["roots"]),
                   batches=sorted(item["batches"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--gkg", type=Path)
    parser.add_argument("--doc", type=Path, help="DOC API JSON or JSONL of stored records")
    parser.add_argument("--fetch-doc", action="store_true", help="Use the existing quota-aware DOC client")
    parser.add_argument("--out", type=Path, default=QUEUE/"gdelt.jsonl")
    args = parser.parse_args()
    if not (args.events or args.gkg):
        parser.error("Supply --events or --gkg")
    docs = []
    if args.doc:
        text = args.doc.read_text(encoding="utf8")
        if args.doc.suffix == ".jsonl":
            docs.extend(json.loads(line) for line in text.splitlines() if line.strip())
        else:
            docs.extend(json.loads(text)["articles"])
    if args.fetch_doc:
        from ingestion.gdelt import fetch_latest_events
        docs.extend(dict(url=e.source_url, title=e.text) for e in asyncio.run(fetch_latest_events()))
    rows = list(build(args.events, args.gkg, docs))
    if not rows:
        raise SystemExit("No matching headline text. Supply matching DOC or GKG data. No queue written.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False)+"\n")
    print("Pending:", len(rows), "with suggested labels:", sum(bool(r["suggested_labels"]) for r in rows),
          "joined Events + GKG:", sum(len(r["batches"]) > 1 for r in rows))


if __name__ == "__main__":
    main()
