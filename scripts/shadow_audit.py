"""Run with --demo or pass one or more JSONL/log files from ingestion."""
import argparse
import json
import logging
from itertools import combinations

THIN = {"terrorism", "shipping", "piracy", "cyber", "airspace"}


def summarize(lines):
    items = {}
    for line in lines:
        try:
            r = json.JSONDecoder().raw_decode(line[line.index('{"shadow_ml"'):])[0]
        except ValueError:
            continue
        if not (r.get("shadow_ml") and r.get("status") == "experimental-ai"
                and r.get("production_eligible") is False and "predictions" in r):
            continue
        rows = items.setdefault(r["item"], {})
        rows["keyword"] = ({r["keyword"]}, None)
        rows[r["model"]] = (set(r["predictions"]), {k for k,v in r["scores"].items() if v is not None})
    report = {"status":"experimental-ai", "production_eligible":False,
              "unique_inputs":len(items), "thin_tentative":sorted(THIN), "pairs":{}}
    report["safe_with_other_labels"] = {
        model: sum(model in rows and "safe" in rows[model][0] and len(rows[model][0]) > 1
                   for rows in items.values())
        for model in ("SetFit", "DeBERTa-v3-small")
    }
    for a,b in combinations(["keyword","SetFit","DeBERTa-v3-small"],2):
        paired = excluded = agree = military = 0
        rare = {name:0 for name in sorted(THIN)}
        for rows in items.values():
            if a not in rows or b not in rows:
                continue
            paired += 1
            left, la = rows[a]
            right, lb = rows[b]
            common = lb if la is None else la & lb
            if la is None:
                for name in left & THIN:
                    rare[name] += 1
            if not common or (la is None and not left <= common):
                excluded += 1
                continue
            diff = (left ^ right) & common
            agree += int(not diff)
            military += int("military" in diff)
        n = paired - excluded
        report["pairs"][a+" vs "+b] = dict(paired=paired, comparable=n, unsupported=excluded,
            exact_agreement=agree/n if n else None, disagreement=(n-agree)/n if n else None,
            military_disagreements=military, thin_keyword_counts=rare if a=="keyword" else None)
    return report


def demo():
    import os
    import sys
    from pathlib import Path
    from time import monotonic, sleep
    # Only the local demo can use the previously verified benchmark environment.
    os.environ["SHADOW_ML_ENABLED"] = "true"  # --demo opts in for this process only
    if sys.platform == "win32":
        sys.path.append(str(Path(__file__).resolve().parents[1] / "data/candidate-ai-staging/cpu-check/packages"))
        sys.path.append(str(Path(sys.base_prefix) / "Lib/site-packages"))
    from ml.classifier_heuristic import _heuristic_classify
    from ml.inference import shadow
    lines = []
    class Capture(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())
            print(lines[-1], flush=True)
    shadow.logger.addHandler(Capture())
    shadow.logger.setLevel(logging.INFO)
    samples = ["Navy begins joint military exercises offshore",
               "Flooding closes a freight terminal", "Pirates board a cargo vessel"]
    for text in samples:
        shadow.observe(text, _heuristic_classify(text))
    deadline = monotonic()+180
    while len(lines)<len(samples) and not shadow._failed and monotonic()<deadline:
        sleep(.1)
    if summarize(lines)["unique_inputs"] != len(samples):
        raise SystemExit("Shadow samples unavailable. Check warnings and dependencies.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("logs", nargs="*")
    args = parser.parse_args()
    if args.demo:
        demo()
    elif args.logs:
        import fileinput
        with fileinput.input(args.logs, encoding="utf-8-sig") as stream:
            print(json.dumps(summarize(stream), indent=2))
    else:
        parser.error("Provide --demo or log paths")
