"""Real metrics; caller supplies references, provenance and held-out examples."""
import re
import unicodedata


def normalize_asr(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split())


def asr_metrics(references, predictions, audio_seconds, processing_seconds):
    from jiwer import wer, cer
    refs, preds = [normalize_asr(s) for s in references], [normalize_asr(s) for s in predictions]
    return {"wer": wer(refs, preds), "cer": cer(refs, preds),
            "real_time_factor": processing_seconds / max(0.001, audio_seconds),
            "audio_seconds": audio_seconds, "processing_seconds": processing_seconds,
            "samples": len(refs), "normalization": "NFKC, lowercase, punctuation removed, whitespace collapsed"}


def rouge(references, predictions):
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    values = [scorer.score(ref, pred) for ref, pred in zip(references, predictions)]
    return {key: sum(v[key].fmeasure for v in values) / max(1, len(values)) for key in ["rouge1", "rouge2", "rougeL"]}


def translation_metrics(references, predictions):
    import sacrebleu
    return {"chrf": sacrebleu.corpus_chrf(predictions, [references]).score,
            "sacrebleu": sacrebleu.corpus_bleu(predictions, [references]).score,
            "sacrebleu_version": sacrebleu.__version__, "samples": len(references)}


def extraction_metrics(records):
    if not records or any(r.get("human_validated") is not True for r in records):
        raise ValueError("Information extraction metrics require genuinely human-validated reference labels.")
    tp = fp = fn = owner_ok = owner_total = deadline_ok = deadline_total = unsupported = predicted = 0
    for record in records:
        expected = {x["text"].casefold().strip(): x for x in record["reference"]}
        actual = {x["text"].casefold().strip(): x for x in record["prediction"]}
        tp += len(expected.keys() & actual.keys())
        fp += len(actual.keys() - expected.keys())
        fn += len(expected.keys() - actual.keys())
        predicted += len(actual)
        unsupported += sum(not x.get("supported", False) for x in actual.values())
        for key in expected.keys() & actual.keys():
            if expected[key].get("owner"):
                owner_total += 1
                owner_ok += actual[key].get("owner") == expected[key]["owner"]
            if expected[key].get("deadline"):
                deadline_total += 1
                deadline_ok += actual[key].get("deadline") == expected[key]["deadline"]
    precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(1e-12, precision + recall),
            "owner_accuracy": owner_ok / owner_total if owner_total else None,
            "deadline_accuracy": deadline_ok / deadline_total if deadline_total else None,
            "unsupported_claim_rate": unsupported / max(1, predicted)}


def retrieval_metrics(reference_ids, retrieved_ids, k=5):
    scores = [len(set(ref) & set(found[:k])) / max(1, len(set(ref))) for ref, found in zip(reference_ids, retrieved_ids)]
    return {f"recall_at_{k}": sum(scores) / max(1, len(scores)), "samples": len(scores)}


def diarization_error(reference_rttm, prediction_rttm):
    from pyannote.database.util import load_rttm
    from pyannote.metrics.diarization import DiarizationErrorRate
    references, hypotheses = load_rttm(reference_rttm), load_rttm(prediction_rttm)
    metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)
    for recording_id, reference in references.items():
        if recording_id not in hypotheses:
            raise ValueError("Prediction RTTM is missing a reference recording")
        metric(reference, hypotheses[recording_id])
    return {"der": abs(metric), "collar_seconds": 0.25, "overlap_included": True}

