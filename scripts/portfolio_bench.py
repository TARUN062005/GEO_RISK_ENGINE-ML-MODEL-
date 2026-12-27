"""Build a private shadow-only manifest and time a CPU replay."""
import json
import time

from ml.inference.portfolio import SOURCE, digest, load_bundle, predict, combine
from ml.classifier_heuristic import _heuristic_classify
from scripts.release_eval import ROOT, rows


def main():
    import psutil
    import numpy as np
    folder = ROOT / "experimental-3282/exported_artifacts/DeBERTa-v3-small"
    lock = json.loads((ROOT / "hybrid-3282-lock.json").read_text())
    params = lock["params"]
    files = {p.relative_to(folder).as_posix(): digest(p)
             for p in (folder / "encoder").rglob("*") if p.is_file()}
    files["model.onnx"] = digest(folder / "model.onnx")
    if files["model.onnx"] != next(v for k,v in lock["sha256"].items() if k.endswith("model.onnx")):
        raise ValueError("Locked model mismatch")
    manifest = folder / "portfolio.json"
    card = dict(tier="B", version="3282-dev", label_source=SOURCE,
                production_eligible=False, files=files, max_length=96,
                output_order=list(params)+["relevance"],
                calibration={**params, "relevance": None},
                thresholds={**{k:v["threshold"] for k,v in params.items()}, "relevance": None})
    content = json.dumps(card, sort_keys=True, indent=2)
    if not manifest.exists():
        with manifest.open("x") as f:
            f.write(content)
    if manifest.read_text() != content:
        raise ValueError("Existing manifest differs")
    pin = digest(manifest)
    start = time.perf_counter()
    bundle = load_bundle(folder, pin, False)
    print("cold seconds", time.perf_counter()-start, flush=True)
    start = time.perf_counter()
    assert load_bundle(folder, pin, False) is bundle
    print("cache seconds", time.perf_counter()-start)
    timings = []
    proc = psutil.Process()
    peak = 0
    hits = military = unsafe = 0
    for row in rows("qualification-205/dev"):
        start = time.perf_counter()
        text = row["headline"]
        scores, raw = predict(bundle, text)
        result = combine(text, _heuristic_classify(text), raw, scores, card)
        hits += int(bool(set(result.labels) & set(row["labels"])))
        military += int("military" in result.labels)
        unsafe += int("safe" in result.labels or result.label == "safe")
        timings.append(time.perf_counter()-start)
        info = proc.memory_info()
        peak = max(peak, getattr(info, "peak_wset", info.rss))
    print("hits", hits, "military", military, "unsafe", unsafe)
    print("batch", len(timings), sum(timings), "p50/p95 ms", np.percentile(timings,[50,95])*1000,
          "peak MiB", peak / 2**20)


if __name__ == "__main__":
    main()
