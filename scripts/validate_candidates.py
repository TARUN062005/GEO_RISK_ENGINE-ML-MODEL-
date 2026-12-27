"""Read-only intake check. Run python -m scripts.validate_candidates BATCH.jsonl.

Optional --holdout-hashes INDEX.json accepts a trusted, complete external index:
{"count": N, "headline": [...], "url": [...], "item": [...], "event_group": [...]}
Each array has N lowercase SHA-256 strings, one per protected row, computed
with keys() below. No raw holdout data is accepted. Missing coverage blocks
clearance. A clean hash check does not exclude paraphrases or prove rights.
"""
import argparse
from collections import Counter
from datetime import date, datetime, timedelta
import hashlib
import itertools
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TEMPLATE = json.loads((ROOT / "docs/experimental-candidate.template.jsonl").read_text())
QUOTA = {"piracy":40, "shipping":38, "terrorism":36, "airspace":27, "cyber":26}
FIELDS = ("headline", "url", "item", "event_group")
LABELS = set(QUOTA) | {"conflict","protest","sanctions","disaster","military","diplomacy","safe","unknown"}


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def title(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    main = re.split(r"\s+[|\u2013\u2014-]\s+", value)[0]
    return " ".join(re.findall(r"\w+", main if len(main.split()) >= 5 else value))


def url(value):
    u = urlsplit(value)
    if (u.scheme not in ("http","https") or not u.hostname or u.username is not None
            or any(c.isspace() for c in value)):
        raise ValueError
    host = u.hostname.removeprefix("www.")
    if u.port and u.port not in (80,443):
        host += f":{u.port}"
    query = sorted((k,v) for k,v in parse_qsl(u.query, keep_blank_values=True)
                   if not k.lower().startswith("utm_") and k.lower() not in ("fbclid","gclid"))
    return host + u.path.rstrip("/") + ("?" + urlencode(query) if query else "")


def keys(row):
    return {"headline": digest(title(row["headline"])), "url": digest(url(row["canonical_url"])),
            "item": digest(row["item"].strip()), "event_group": digest(row["event_group"].strip())}


def validate(row):
    if not isinstance(row, dict) or row.keys() != TEMPLATE.keys():
        raise ValueError
    for k, default in TEMPLATE.items():
        v = row[k]
        if default is None and v is not None and (not isinstance(v,str) or not v.strip()):
            raise ValueError
        if default is not None and k != "labels" and (v != default or type(v) != type(default)):
            raise ValueError
    for k in ("headline","item","event_group","publisher","canonical_url","published_utc","first_observed_utc"):
        if not row[k]:
            raise ValueError
    if not title(row["headline"]) or row["duplicate_of"] is not None:
        raise ValueError
    if row["target_category"] not in set(QUOTA) | {"military"}:
        raise ValueError
    if not isinstance(row["labels"],list) or not set(row["labels"]) <= LABELS:
        raise ValueError
    for k in ("incident_date","review_date"):
        if row[k]:
            date.fromisoformat(row[k])
    for k in ("published_utc","first_observed_utc"):
        if datetime.fromisoformat(row[k]).utcoffset() != timedelta(0):
            raise ValueError
    day = datetime.fromisoformat(row["first_observed_utc"]).date()
    if not date(2026,9,1) <= day < date(2026,12,20):
        raise ValueError
    if row["proposed_split"] != ("dev" if day < date(2026,11,1) else "calibration"):
        raise ValueError
    hashes = keys(row)
    if row["normalized_title_sha256"] not in (None,hashes["headline"]):
        raise ValueError
    return hashes


def empty_index():
    return {k:set() for k in FIELDS}


def existing():
    staged = DATA/"candidate-ai-staging/kaggle-train-only"
    archive = DATA/"review_queue/frozen-v1"
    index = empty_index()
    unresolved = set()
    for name in ("supplemented-train","dev","calibration"):
        with (staged/(name+".jsonl")).open(encoding="utf8") as stream:
            for r in map(json.loads,stream):
                index["headline"].add(digest(title(r["headline"])))
                index["item"].add(digest(r["item"]))
                unresolved.add(r["item"])
    # Only the frozen pre-holdout prefix documented in RARE_REVIEW.md.
    for name in ("marine","security","targeted","events"):
        with (archive/(name+".jsonl")).open(encoding="utf8") as stream:
            for r in map(json.loads,itertools.islice(stream,51671)):
                item = r.get("item") or r.get("event_id")
                if item not in unresolved:
                    continue
                try:
                    index["url"].add(digest(url(r.get("url") or r["source_url"])))
                except (ValueError,KeyError,TypeError):
                    continue
                unresolved.remove(item)
                if r.get("group"):
                    index["event_group"].add(digest(str(r["group"])))
    return index,len(unresolved)


def checked_path(path, suffix):
    if path.name.lower()=="test.jsonl" or path.resolve().name.lower()=="test.jsonl" or path.suffix.lower()!=suffix:
        raise ValueError
    return path


def read_index(path):
    obj=json.loads(checked_path(path,".json").read_text("utf-8-sig"))
    if set(obj) != set(FIELDS)|{"count"} or type(obj["count"]) is not int or obj["count"]<=0:
        raise ValueError
    for k in FIELDS:
        if (not isinstance(obj[k],list) or len(obj[k])!=obj["count"]
                or not all(re.fullmatch("[0-9a-f]{64}",v) for v in obj[k])):
            raise ValueError
    return {k:set(obj[k]) for k in FIELDS}


def audit(lines,known,missing,holdout=None):
    seen=empty_index()
    counts=Counter()
    issues=[]
    hits=0
    checked=0
    for i,line in enumerate(lines,1):
        try:
            row=json.loads(line)
            hashes=validate(row)
        except (ValueError,TypeError,KeyError):
            issues.append([i,"invalid intake row"])
            continue
        checked+=1
        blocked=False
        if holdout is not None and any(v in holdout[k] for k,v in hashes.items()):
            hits+=1
            blocked=True
        for k,v in hashes.items():
            if v in known[k] or v in seen[k]:
                issues.append([i,"duplicate "+k])
                blocked=True
            seen[k].add(v)
        if not blocked:
            counts[row["target_category"]]+=1
    status="unverified" if holdout is None or not checked else ("overlap" if hits else "clear")
    return dict(ok=bool(checked and not issues and not missing and status=="clear"),
                checked=checked,issues=issues,missing_reference_urls=missing,
                holdout=status,overlapping_rows=hits if holdout is not None else None,
                provisional={k:dict(count=counts[k],quota=v,remaining=max(0,v-counts[k]))
                             for k,v in QUOTA.items()},military=counts["military"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch",type=Path)
    parser.add_argument("--holdout-hashes",type=Path)
    args=parser.parse_args()
    try:
        batch=checked_path(args.batch,".jsonl")
        protected=read_index(args.holdout_hashes) if args.holdout_hashes else None
        with batch.open(encoding="utf-8-sig") as stream:
            report=audit(stream,*existing(),protected)
    except (OSError,ValueError,TypeError,KeyError):
        parser.error("Invalid input, reference data or hash index. Clearance blocked.")
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report["ok"] else 1)
