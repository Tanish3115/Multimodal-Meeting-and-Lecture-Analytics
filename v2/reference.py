"""Explicit frozen V1 embedding comparator, loaded once per evaluation."""

import json

import torch
from torch.nn import functional as F

from v2.retriever import ROOT


class MiniLM:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer

        manifest = json.loads((ROOT / ".cache/models/registry.json").read_text(encoding="utf-8"))
        entry = manifest["embeddings"]
        self.provenance = {"repo": entry["repo"], "revision": entry["revision"],
                           "source": "baseline_external_weights"}
        self.tokenizer = AutoTokenizer.from_pretrained(entry["path"], local_files_only=True)
        self.model = AutoModel.from_pretrained(
            entry["path"], local_files_only=True, low_cpu_mem_usage=True
        ).eval()

    @torch.inference_mode()
    def __call__(self, texts):
        vectors = []
        for start in range(0, len(texts), 4):
            batch = self.tokenizer(texts[start:start + 4], padding=True, truncation=True,
                                   max_length=128, return_tensors="pt")
            output = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            vectors.append(F.normalize((output * mask).sum(1) / mask.sum(1).clamp_min(1), dim=-1))
        return torch.cat(vectors)
