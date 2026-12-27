"""Mode B worker-only inference. No eligible artifact has been released."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from time import perf_counter

from ml.classifier_heuristic import ClassificationResult, _heuristic_classify
from ml.inference.context_rules import tighten
from ml.inference.shadow import RISK_LABELS, keyword_risks, predict

LOG = logging.getLogger(__name__)
SOURCE = "AI-generated labels, not human-verified"
# Only reviewed manifest digests may run active. Never trust a bundle's self-attestation.
RELEASED = frozenset()
_counts = Counter()


def mode():
    return os.getenv("ML_MODE", "off").strip().lower()


def status():
    return {"mode": mode() if mode() in {"off", "shadow", "active"} else "invalid",
            "counts": dict(_counts)}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=1)
def load_bundle(root, pin, active):
    if active and pin not in RELEASED:
        raise ValueError("Unreleased model")
    directory = Path(root).resolve(strict=True)
    raw = (directory / "portfolio.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Untrusted manifest")
    card = json.loads(raw)
    if card["label_source"] != SOURCE or card["tier"] != "B":
        raise ValueError("Invalid provenance")
    files = {"model.onnx"} | {p.relative_to(directory).as_posix()
                               for p in (directory / "encoder").rglob("*") if p.is_file()}
    if set(card["files"]) != files or len(files) < 2:
        raise ValueError("Incomplete inventory")
    for name in files:
        path = directory / name
        if not path.resolve().is_relative_to(directory) or digest(path) != card["files"][name]:
            raise ValueError("Artifact mismatch")
    labels = RISK_LABELS | {"safe"}
    if (card.get("max_length") != 96 or not isinstance(card.get("version"), str)
            or not card["version"] or len(card["output_order"]) != 13 or set(card["output_order"]) != labels | {"relevance"}
            or any(not 0 < card["thresholds"][k] < 1 or not card["calibration"][k]
                   or not all(math.isfinite(card["calibration"][k][c]) for c in ("a","b"))
                   for k in labels)):
        raise ValueError("Invalid label contract")
    import onnxruntime as ort
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(directory / "encoder"),
        local_files_only=True, trust_remote_code=False, use_fast=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(directory / "model.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    return card, tokenizer, session


def combine(text, keyword, raw, scores, card):
    risks = tighten(text, keyword_risks(keyword))
    labels = risks | (set(raw) & RISK_LABELS)
    if "shipping" not in tighten(text, labels):
        labels.discard("shipping")
    ordered = sorted(labels, key=lambda k: (k != keyword.label, -float(scores.get(k) or 0), k))
    primary = ordered[0] if ordered else "unclassified"
    confidence = keyword.scores.get(primary, 0) if primary in risks else scores.get(primary, 0)
    return ClassificationResult(primary, float(confidence),
        {k: v for k, v in scores.items() if k in RISK_LABELS and v is not None},
        "hybrid-portfolio" if ordered else "portfolio-abstain",
        card["version"], card["files"]["model.onnx"], ordered, SOURCE)


def apply(text, original):
    selected = mode()
    if selected == "off":
        return original
    keyword = original if original.method == "heuristic" else _heuristic_classify(text)
    start = perf_counter()
    try:
        if selected not in {"shadow", "active"}:
            raise ValueError("Invalid mode")
        bundle = load_bundle(os.environ["ML_BUNDLE"], os.environ["ML_MANIFEST_SHA256"],
                             selected == "active")
        scores, raw = predict(bundle, text)
        if any(scores.get(k) is None or not 0 <= scores[k] <= 1 for k in RISK_LABELS | {"safe"}):
            raise ValueError("Incomplete prediction")
        candidate = combine(text, keyword, raw, scores, bundle[0])
        _counts[selected] += 1
        LOG.info("portfolio mode=%s keyword=%s labels=%s version=%s latency_ms=%.2f",
                 selected, keyword.label, candidate.labels, candidate.model_version,
                 (perf_counter()-start)*1000)
        return candidate if selected == "active" else original
    except Exception as exc:
        _counts["fallback"] += 1
        LOG.warning("Portfolio unavailable, fallback %s", type(exc).__name__)
        return original if selected == "shadow" else keyword
