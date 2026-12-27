"""Offline checkpoint verification or fresh export to an unused staging path."""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

from scripts.release_eval import ROOT, rows


class Network(torch.nn.Module):
    def __init__(self, folder):
        super().__init__()
        self.base = AutoModel.from_pretrained(folder / "encoder", local_files_only=True)
        state = {k.split(".")[-1]: v for k,v in load_file(folder / "head.safetensors").items()}
        self.head = torch.nn.Linear(self.base.config.hidden_size, 13)
        self.head.load_state_dict(state)

    def forward(self, input_ids, attention_mask):
        return self.head(self.base(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:,0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path,
        default=ROOT / "experimental-3282/exported_artifacts/DeBERTa-v3-small")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    folder = args.checkpoint.resolve()
    if not folder.is_relative_to(ROOT.resolve()):
        raise ValueError("Use staging only")
    model = Network(folder).float().eval()
    tok = AutoTokenizer.from_pretrained(folder/"encoder", use_fast=False, local_files_only=True)
    path = folder / "model.onnx"
    for i, row in enumerate(rows("kaggle-train-only/dev")[:5]):
        x = tok([row["headline"]], padding="max_length", max_length=96, truncation=True,
                return_tensors="pt")
        inputs = {k: x[k] for k in ("input_ids", "attention_mask")}
        with torch.inference_mode():
            ref = model(**inputs).numpy()
            if i == 0:
                if args.export:
                    if path.exists():
                        raise FileExistsError(path)
                    torch.onnx.export(model, tuple(inputs.values()), str(path), dynamo=False,
                        input_names=list(inputs), output_names=["logits"], opset_version=17)
                session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        pred = session.run(["logits"], {k:v.numpy() for k,v in inputs.items()})[0]
        print(i, "max absolute error", float(abs(pred-ref).max()))
        np.testing.assert_allclose(pred, ref, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    main()
