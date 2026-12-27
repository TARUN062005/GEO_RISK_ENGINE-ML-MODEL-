"""Optional ingestion observer. No prediction is returned to the caller."""
from urllib.parse import urlsplit
import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path
from queue import Full, Queue
from threading import Lock, Thread
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2] / "data/candidate-ai-staging/cpu-check/exported_artifacts"
MODELS = {"setfit": "SetFit", "deberta-v3-small": "DeBERTa-v3-small"}
FLAGS = {"status": "experimental-ai", "production_eligible": False}
logger = logging.getLogger(__name__)
_queue = Queue(maxsize=128)
_lock = Lock()
_worker = None
_failed = False


def emit(level, **fields):
    logger.log(level, json.dumps(dict(shadow_ml=True, **FLAGS, **fields), allow_nan=False))


def load_model(family):
    folder = ROOT / family
    manifest = json.loads((ROOT / "manifest.json").read_text())
    hashes = {}
    for name in ("calibration.json", "model.onnx"):
        with (folder / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        hashes[name] = digest
        if digest != manifest["sha256"][family + "/" + name]:
            raise ValueError("Invalid shadow artifact")
    card = json.loads((folder / "calibration.json").read_text())
    for doc in (manifest, card):
        if doc.get("status") != FLAGS["status"] or doc.get("production_eligible") is not False:
            raise ValueError("Unexpected eligibility")
    if card["family"] != family:
        raise ValueError("Wrong model")

    import onnxruntime as ort
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(folder / "encoder"), local_files_only=True, trust_remote_code=False,
        use_fast=family == "SetFit")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(folder / "model.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    card["_artifact"] = (hashes["model.onnx"], hashes["calibration.json"])
    return card, tokenizer, session


def predict(bundle, text):
    card, tokenizer, session = bundle
    inputs = tokenizer([text], padding="max_length", max_length=card["max_length"],
                       truncation=True, return_tensors="np")
    logits = session.run(["logits"], {k: inputs[k].astype("int64")
                                     for k in ("input_ids", "attention_mask")})[0][0]
    scores, labels = {}, []
    for name, value in zip(card["output_order"], logits, strict=True):
        params = card["calibration"][name]
        threshold = card["thresholds"][name]
        if threshold is None or params is None:
            scores[name] = None
            continue
        z = params["a"] * float(value) + params["b"]
        if not math.isfinite(z):
            raise ValueError("Nonfinite score")
        scores[name] = 1 / (1 + math.exp(-max(-700, z)))
        if scores[name] >= threshold:
            labels.append(name)
    return scores, labels


RISK_LABELS = frozenset({
    "conflict", "protest", "sanctions", "disaster", "military", "diplomacy",
    "terrorism", "shipping", "piracy", "cyber", "airspace",
})


def resolve_labels(labels):
    """Risk takes priority over safe. Preserve abstentions and the raw list."""
    if RISK_LABELS.isdisjoint(labels):
        return list(labels)
    return [label for label in labels if label != "safe"]


def keyword_risks(result):
    """Keep secondary hits too, including logistics labels outside the ML taxonomy."""
    hits = [result.label] + [k for k, score in result.scores.items() if score > 0]
    return tuple(dict.fromkeys(k for k in hits if k not in {"safe", "unclassified", "unknown"}))


def hybrid_labels(resolved, risks):
    """Union keyword risk evidence with ML risks, without suppressing abstentions."""
    if not risks:
        return list(resolved)
    return list(dict.fromkeys([*risks, *(k for k in resolved if k != "safe")]))


# Cues veto a safety assertion only. They never generate a category.
_COVERAGE_CUES = {
    "cyber": r"cyber\w*|vulnerabilit(?:y|ies)|exploitations?|ransomware|malware|data breach(?:es)?|phishing",
    "airspace": r"airspace|notams?|flight bans?|airport closures?|no[- ]fly zones?",
    "piracy": r"piracy|pirates?|sea robbery|armed boarders?|vessel hijacking",
    "shipping": r"shipping|seaports?|cargo ships?|(?:lng|container|oil) terminals?|port closures?",
    "terrorism": r"terrorism|terrorists?|terror attacks?",
}
_COVERAGE_CUES = {
    label: re.compile(r"\b(?:" + pattern + r")\b", re.IGNORECASE)
    for label, pattern in _COVERAGE_CUES.items()
}


ADVISORIES = {
    "airspace": ("easa.europa.eu",),
    "shipping": ("pancanal.com",),
    "cyber": ("ncsc.gov.uk", "cisa.gov"),
    "piracy": ("ukmto.org", "recaap.org"),
}
SOURCE_NAMES = {"uk ncsc": "cyber", "ncsc": "cyber", "cisa": "cyber",
                "ukmto": "piracy", "recaap": "piracy", "recaap isc": "piracy"}


def advisory_domain(*sources):
    for value in sources:
        if not isinstance(value, str):
            continue
        value = value.strip().lower()
        if value in SOURCE_NAMES:
            return SOURCE_NAMES[value]
        try:
            host = (urlsplit(value if "://" in value else "//" + value).hostname or "").rstrip(".")
        except ValueError:
            continue
        for domain, hosts in ADVISORIES.items():
            if any(host == h or host.endswith("." + h) for h in hosts):
                return domain
    return None


# Only independently reviewed (true positives, positives) may be registered
# here, keyed by the verified ONNX and calibration file hashes. No approvals yet.
VERIFIED_RECALL = {}
MIN_VERIFIED_RECALL = .90
MIN_POSITIVES = 20


def _can_assert_safe(scores, thresholds, artifact):
    # A missed incident may have neither a recognizable source nor a cue.
    # Require coverage of the entire taxonomy, even for ordinary-looking text.
    evidence = VERIFIED_RECALL.get(artifact, {})
    for label in RISK_LABELS | {"safe"}:
        counts = evidence.get(label)
        if not isinstance(counts, tuple) or len(counts) != 2:
            return False
        hits, total = counts
        if (type(total) is not int or type(hits) is not int or total < MIN_POSITIVES
                or not MIN_VERIFIED_RECALL <= hits / total <= 1):
            return False
        score, cutoff = scores.get(label), thresholds.get(label)
        if (type(score) not in (float, int) or type(cutoff) not in (float, int)
                or not 0 <= score <= 1 or not 0 < cutoff < 1
                or (score >= cutoff) != (label == "safe")):
            return False
    return True


def coverage(text, hybrid, scores, thresholds, advisory=None, *, artifact=None):
    """Return applicability and permission to assert safe, never a new label."""
    def supported(label):
        return thresholds.get(label) is not None and scores.get(label) is not None

    if any(label != "safe" and not supported(label) for label in hybrid):
        return "unsupported_risk_signal", False
    if not hybrid or any(not supported(k) and cue.search(text)
                         for k, cue in _COVERAGE_CUES.items()):
        return "insufficient_coverage", False
    if hybrid == ["safe"] and advisory and not supported(advisory):
        return "insufficient_coverage", False
    if hybrid == ["safe"] and not _can_assert_safe(scores, thresholds, artifact):
        return "insufficient_coverage", False
    return "supported", hybrid == ["safe"]


def active_thresholds(family, stored):
    active = stored.copy()
    raw = os.getenv("SHADOW_SETFIT_MILITARY_THRESHOLD", "").strip()
    if family == "SetFit" and raw and stored.get("military") is not None:
        try:
            value = float(raw)
            if not 0 < value < 1:
                raise ValueError
            active["military"] = value
        except ValueError:
            emit(logging.WARNING, warning="invalid SetFit military override; using stored threshold")
    return active


def _consume(model):
    global _failed
    try:
        family = MODELS[model]
        bundle = load_model(family)
        card = bundle[0]
        stored = card["thresholds"]
        active = active_thresholds(family, stored)
        artifact = card.get("_artifact") if active == stored else None
        bundle = (dict(card, thresholds=active), *bundle[1:])
        while True:
            text, keyword, confidence, risks, advisory = _queue.get()
            try:
                start = perf_counter()
                scores, labels = predict(bundle, text)
                resolved = resolve_labels(labels)
                hybrid = hybrid_labels(resolved, risks)
                status, safe = coverage(text, hybrid, scores, active, advisory,
                                        artifact=artifact)
                emit(logging.INFO, model=family, fingerprint=card["fingerprint"],
                     item=hashlib.sha256(text.encode()).hexdigest(),
                     keyword=keyword, keyword_confidence=confidence,
                     predictions=labels, resolved_labels=resolved,
                     keyword_risks=risks, hybrid_labels=hybrid,
                     advisory_domain=advisory, coverage_status=status, safe_to_assert=safe,
                     scores=scores, thresholds=active, stored_thresholds=stored,
                     latency_ms=round((perf_counter()-start)*1000, 3))
            finally:
                _queue.task_done()
    except Exception as exc:
        _failed = True
        emit(logging.WARNING, warning="shadow disabled", error=type(exc).__name__,
             model=MODELS.get(model))


def drain(timeout=30):
    """Wait for queued predictions before a one-shot worker exits."""
    from time import sleep
    until = perf_counter() + timeout
    while _queue.unfinished_tasks:
        if _failed or perf_counter() >= until:
            emit(logging.WARNING, warning="incomplete shadow drain",
                 pending=_queue.unfinished_tasks)
            return False
        sleep(.02)
    return True


def observe(text, result, source_url=None, publisher=None):
    global _worker
    if os.getenv("SHADOW_ML_ENABLED", "false").strip().lower() != "true" or _failed:
        return
    try:
        if result.method != "heuristic":
            from ml.classifier_heuristic import _heuristic_classify
            result = _heuristic_classify(text)
        with _lock:
            if _worker is None:
                model = os.getenv("SHADOW_ML_MODEL", "setfit").strip().lower()
                worker = Thread(target=_consume, args=(model,), daemon=True)
                worker.start()
                _worker = worker
        _queue.put_nowait((text, result.label, float(result.confidence), keyword_risks(result),
                           advisory_domain(source_url, publisher)))
    except Full:
        emit(logging.WARNING, warning="queue full, sample skipped")
    except Exception as exc:
        emit(logging.WARNING, warning="sample skipped", error=type(exc).__name__)
