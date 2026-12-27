"""Run without flags to check inputs. --train starts an experimental FP32 CUDA run."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path("data/candidate-ai-staging/colab-deberta-3309")

def load():
    raw = (ROOT / "export-summary.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "1d5210af737a02121d161afff9cf0f9395b0f31feeb774e50bb92480c3af7a66":
        raise ValueError("Manifest changed")
    card = json.loads(raw)
    data = (ROOT / "train_expanded.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != card["files"]["train_expanded.jsonl"]:
        raise ValueError("Training file changed")
    rows = [json.loads(line) for line in data.splitlines()]
    names = card["classes"] + ["relevance"]
    if len(rows) != 3309 or len(set(r["item"] for r in rows)) != 3309:
        raise ValueError("Invalid inventory")
    y, mask = [], []
    for r in rows:
        human = r["review_source"] == "human"
        if (r["review_source"], r["status"]) not in {("ai","ai_reviewed"), ("human","approved")}:
            raise ValueError("Unexpected review status")
        labels = r["labels"]
        y.append([k in labels for k in names[:-1]] + [r["relevance"] == "yes"])
        # A single human approval does not adjudicate the other eleven labels.
        mask.append([k in labels if human else "unknown" not in labels for k in names[:-1]]
                    + [r["relevance"] != "unknown"])
    for j, k in enumerate(names[:-1]):
        pos = sum(v[j] and m[j] for v,m in zip(y,mask))
        if pos != card["positives"][k] or sum(m[j] for m in mask) <= pos:
            raise ValueError(k)
    print("Verified", len(rows), "training rows and 12 supported categories")
    return rows, names, y, mask

BATCH_SIZE = 16
MAX_EPOCHS = 5
PATIENCE = 2
POS_WEIGHT_EXPONENT = 1.0

def partition(rows, names, labels, mask):
    # Select one deterministic training-only fold. Never split a known event.
    from sklearn.model_selection import StratifiedGroupKFold
    groups = [r.get("event_group") or r["item"] for r in rows]
    strata = [min(r["labels"], default="unknown") for r in rows]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fit, val = next(folds.split(rows, strata, groups))
    if set(groups[i] for i in fit) & set(groups[i] for i in val):
        raise ValueError("Overlapping training events")
    for idx in (fit, val):
        for j, name in enumerate(names[:-1]):
            if len({labels[i][j] for i in idx if mask[i][j]}) != 2:
                raise ValueError("Missing fold support: " + name)
    print("Internal fit/validation", len(fit), len(val))
    return fit, val


def train(rows, names, labels, mask, fit, val):
    from sklearn.metrics import average_precision_score
    import torch
    from transformers import AutoModel, AutoTokenizer, set_seed
    from safetensors.torch import save_file

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime")
    out = ROOT / "experimental-ai-fp32"
    out.mkdir(exist_ok=False)
    set_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = "microsoft/deberta-v3-small"
    tok = AutoTokenizer.from_pretrained(base, use_fast=False)
    encoder = AutoModel.from_pretrained(base).float().cuda().train()
    head = torch.nn.Sequential(torch.nn.Dropout(0.0), torch.nn.Linear(encoder.config.hidden_size, len(names))).float().cuda()
    params = list(encoder.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=2e-5)
    y = torch.tensor(labels, dtype=torch.float32)
    w = torch.tensor(mask, dtype=torch.float32) * torch.tensor([r["weight"] for r in rows])[:,None]
    fit_w = w[fit]
    pos = (y[fit]*fit_w).sum(0)
    pw = (((1-y[fit])*fit_w).sum(0)/pos.clamp_min(1e-6)).clamp(1,100).pow(POS_WEIGHT_EXPONENT)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw.cuda(), reduction="none")
    active = torch.as_tensor(fit)[fit_w.sum(1)>0]
    best, stale = -1., 0
    for epoch in range(MAX_EPOCHS):
        encoder.train()
        head.train()
        for ids in active[torch.randperm(len(active))].split(BATCH_SIZE):
            x = tok([rows[i]["headline"] for i in ids.tolist()], padding=True,
                    truncation=True, max_length=96, return_tensors="pt").to("cuda")
            opt.zero_grad(set_to_none=True)
            logits = head(encoder(**x).last_hidden_state[:,0])
            weights = w[ids].cuda()
            loss = (loss_fn(logits,y[ids].cuda())*weights).sum()/weights.sum()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
        encoder.eval()
        head.eval()
        with torch.no_grad():
            predictions = []
            for ids in torch.as_tensor(val).split(BATCH_SIZE):
                x = tok([rows[i]["headline"] for i in ids.tolist()], padding=True,
                        truncation=True, max_length=96, return_tensors="pt").to("cuda")
                predictions.append(head(encoder(**x).last_hidden_state[:,0]).cpu())
            z = torch.cat(predictions)
        ap = []
        for j in range(len(names)-1):
            valid = w[val,j] > 0
            ap.append(average_precision_score(y[val,j][valid].numpy(), z[:,j][valid].numpy(),
                                             sample_weight=w[val,j][valid].numpy()))
        score = float(sum(ap)/len(ap))
        print("Epoch", epoch+1, "internal macro AP", score, flush=True)
        if score > best:
            best, stale, best_epoch = score, 0, epoch+1
            state = [{k:v.detach().cpu().clone() for k,v in module.state_dict().items()}
                     for module in (encoder, head)]
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    encoder.load_state_dict(state[0])
    head.load_state_dict(state[1])
    encoder.save_pretrained(out/"encoder",safe_serialization=True)
    tok.save_pretrained(out/"encoder")
    save_file(head.cpu().state_dict(),str(out/"head.safetensors"))
    (out/"metadata.json").write_text(json.dumps(dict(status="experimental-ai",
        production_eligible=False,output_order=names,seed=42,epochs=epoch+1,best_epoch=best_epoch,internal_macro_ap=best,max_length=96,
        pooling="first token",head="Dropout(0.0) + Linear",dtype="float32",
        calibrated=False,base=base),indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    inputs = load()
    folds = partition(*inputs)
    if args.train:
        train(*inputs, *folds)
