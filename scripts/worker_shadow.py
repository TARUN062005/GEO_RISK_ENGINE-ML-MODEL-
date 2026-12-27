"""Post-write CPU observer. No MongoDB client, no model output returned to ingestion."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request
import zipfile

ARCHIVE = "5a8612273b659afcdfe629bcfac74ee53595bf3b50f2208bc33ee19e2f841b1f"
MANIFEST = "63a44f67f175b9976254585ee3f55220b6b7cfb8ec011d28f2af784ea14de10c"
API = "https://api.github.com/repos/TARUN062005/geo-risk-private-artifacts"
SIZE = 568187707


def unpack(path, folder):
    with path.open("rb") as stream:
        if path.stat().st_size != SIZE or hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE:
            raise ValueError("Archive mismatch")
    with zipfile.ZipFile(path) as z:
        raw = z.read("portfolio.json")
        if hashlib.sha256(raw).hexdigest() != MANIFEST:
            raise ValueError("Manifest mismatch")
        names = set(json.loads(raw)["files"]) | {"portfolio.json"}
        if names != set(z.namelist()) or len(names) != len(z.infolist()):
            raise ValueError("Invalid inventory")
        for item in z.infolist():
            if item.file_size > SIZE or not (folder/item.filename).resolve().is_relative_to(folder.resolve()):
                raise ValueError("Invalid entry")
        z.extractall(folder)


def download(folder):
    token = os.environ.pop("SHADOW_BUNDLE_READ")
    if not token:
        raise ValueError("Missing credential")
    def request(url, accept="application/vnd.github+json"):
        req = urllib.request.Request(url, headers={"Accept":accept})
        # Signed asset redirects must never inherit repository credentials.
        req.add_unredirected_header("Authorization", "Bearer " + token)
        return urllib.request.urlopen(req, timeout=20)
    with request(API) as response:
        if json.load(response)["private"] is not True:
            raise ValueError("Private storage required")
    with request(API + "/releases/499701303") as response:
        assets = json.load(response)["assets"]
    asset, = [a for a in assets if a["name"] == "worker-3282-v1.zip" and a["size"] == SIZE]
    path = folder/"worker.zip"
    with request(API + "/releases/assets/" + str(int(asset["id"])), "application/octet-stream") as response:
        with path.open("xb") as output:
            shutil.copyfileobj(response, output, 1024*1024)
    unpack(path, folder/"bundle")


def replay(folder):
    import resource
    from ml.inference import portfolio
    if portfolio.mode() != "shadow":
        raise ValueError("Only shadow allowed")
    start = time.monotonic()
    bundle = portfolio.load_bundle(folder/"bundle", MANIFEST, False)
    cold = time.monotonic()-start
    count = disagreements = 0
    with (folder/"samples").open(encoding="utf8") as stream:
        for line in stream:
            text, stored = json.loads(line)
            scores, raw = portfolio.predict(bundle, text)
            keyword = portfolio._heuristic_classify(text)
            result = portfolio.combine(text, keyword, raw, scores, bundle[0])
            if result.label == "safe" or "safe" in result.labels:
                raise ValueError("Safety violation")
            count += 1
            disagreements += stored != result.label
    print(json.dumps(dict(mode="shadow", compared=count, primary_disagreements=disagreements,
                          cold_s=round(cold, 2), elapsed_s=round(time.monotonic()-start, 2),
                          peak_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 1))))


if __name__ == "__main__":
    root = Path(os.environ["SHADOW_DIR"])
    try:
        started = time.monotonic()
        {"download": download, "replay": replay}[sys.argv[1]](root)
        print("Stage seconds", round(time.monotonic()-started, 2))
    except Exception as exc:
        print("Shadow skipped", type(exc).__name__)
        sys.exit(1)
