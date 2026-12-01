import re
from collections import Counter

import numpy as np

from .runtime import model_entry, resource_lock, torch_setup

STOP = set("a an the is are was were be been what who when where why how did does do to of and in on for it about this that they we i you which can please tell me said say".split())


def terms(text):
    return [w for w in re.findall(r"[^\W_]+", text.casefold()) if w not in STOP and len(w) > 1]


def embeddings(texts: list[str]):
    from transformers import AutoModel, AutoTokenizer
    entry = model_entry("embeddings")
    with resource_lock():
        torch = torch_setup()
        tokenizer = AutoTokenizer.from_pretrained(entry["path"], local_files_only=True, trust_remote_code=False)
        model = AutoModel.from_pretrained(entry["path"], local_files_only=True, trust_remote_code=False).eval()
        output = []
        try:
            with torch.inference_mode():
                for i in range(0, len(texts), 4):
                    batch = tokenizer(texts[i:i + 4], padding=True, truncation=True, max_length=128,
                                      return_tensors="pt")
                    hidden = model(**batch).last_hidden_state
                    mask = batch["attention_mask"].unsqueeze(-1)
                    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                    output.extend(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().tolist())
            return output, entry["repo"]
        finally:
            del model, tokenizer


def chunk_segments(segments, max_chars=650):
    """Small overlapping chunks fit MiniLM's context, retaining actual segment IDs."""
    chunks, current = [], []
    for segment in segments:
        # A very long corrected segment becomes multiple searchable windows with the same evidence ID.
        pieces = [segment.text[i:i + max_chars] for i in range(0, len(segment.text), max_chars)] or [""]
        for piece in pieces:
            record = {"id": segment.id, "text": piece, "start": segment.start, "end": segment.end}
            if current and sum(len(s["text"]) + 1 for s in current) + len(piece) > max_chars:
                chunks.append(current)
                current = current[-1:] if len(current) > 1 else []
            current.append(record)
    if current:
        chunks.append(current)
    return [{"text": " ".join(s["text"] for s in group),
             "segment_ids": list(dict.fromkeys(s["id"] for s in group)),
             "start": group[0]["start"], "end": group[-1]["end"]} for group in chunks]


def hybrid_rank(question, chunks, query_vector, k=5):
    if not chunks:
        return []
    query_terms = terms(question)
    documents = [terms(c.text) for c in chunks]
    avg_len = sum(map(len, documents)) / max(1, len(documents))
    document_frequency = Counter(t for ts in documents for t in set(ts))
    scored = []
    for chunk, tokens in zip(chunks, documents):
        counts = Counter(tokens)
        lexical = 0.0
        for term in query_terms:
            frequency = counts[term]
            inverse = np.log(1 + (len(chunks) - document_frequency[term] + 0.5) /
                             (document_frequency[term] + 0.5))
            lexical += inverse * frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * len(tokens) / max(avg_len, 1)))
        semantic = float(np.dot(query_vector, chunk.embedding)) if len(query_vector) == len(chunk.embedding) else 0
        overlap = len(set(query_terms) & set(tokens)) / max(1, len(set(query_terms)))
        score = 0.6 * max(0, semantic) + 0.4 * (lexical / (lexical + 1))
        scored.append({"chunk": chunk, "score": score, "semantic": semantic, "overlap": overlap})
    return sorted(scored, key=lambda x: x["score"], reverse=True)[:k]

