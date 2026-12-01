from .languages import DRAVIDIAN_TOKENS, INDIC_CODES, LANGUAGE_NAMES, opus_task
from .runtime import ModelUnavailable, model_entry, resource_lock, torch_setup


def translate(texts, source, target, provider="opus", progress=lambda *_: None):
    if source not in LANGUAGE_NAMES or target not in LANGUAGE_NAMES:
        raise ValueError("Unsupported translation language. Choose one of the configured languages.")
    if provider not in {"opus", "indictrans2"}:
        raise ValueError("Unsupported translation provider.")
    if source == target:
        return list(texts), "identity/same-language"
    if source != "en" and target != "en":
        # Explicit pivot retains segment order and never claims direct translation.
        first, m1 = translate(texts, source, "en", provider, lambda f, label: progress(f * .5, label))
        second, m2 = translate(first, "en", target, provider, lambda f, label: progress(.5 + f * .5, label))
        return second, m1 + " -> " + m2
    if provider == "indictrans2":
        return indictrans(texts, source, target, progress)
    return opus(texts, source, target, progress)


def opus(texts, source, target, progress):
    from transformers import MarianMTModel, MarianTokenizer
    entry = model_entry(opus_task(source, target))
    with resource_lock():
        torch = torch_setup()
        tokenizer = MarianTokenizer.from_pretrained(entry["path"], local_files_only=True)
        model = MarianMTModel.from_pretrained(entry["path"], local_files_only=True).eval()
        output = []
        try:
            with torch.inference_mode():
                for i, text in enumerate(texts):
                    # en-dra is multilingual and requires the target language token.
                    prefix = f">>{DRAVIDIAN_TOKENS[target]}<< " if source == "en" and target in DRAVIDIAN_TOKENS else ""
                    tokens = tokenizer(prefix + text, return_tensors="pt", truncation=False)
                    if tokens.input_ids.shape[-1] > 450:
                        # Split a long segment into bounded token windows, preserving its alignment.
                        ids = tokenizer.encode(text, add_special_tokens=False)
                        pieces = [tokenizer.decode(ids[j:j + 350], skip_special_tokens=True) for j in range(0, len(ids), 350)]
                    else:
                        pieces = [text]
                    translations = []
                    for piece in pieces:
                        inputs = tokenizer(prefix + piece, return_tensors="pt", truncation=True, max_length=480)
                        generated = model.generate(**inputs, max_new_tokens=480, num_beams=4)
                        translations.append(tokenizer.decode(generated[0], skip_special_tokens=True))
                    output.append(" ".join(translations))
                    progress((i + 1) / len(texts), "Translating aligned segments locally")
            return output, entry["repo"] + "@" + entry["revision"][:12]
        finally:
            del model, tokenizer


def indictrans(texts, source, target, progress):
    """Only a locally reviewed, pinned installation may execute IndicTrans custom code."""
    from pathlib import Path
    import json
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if source not in INDIC_CODES or target not in INDIC_CODES:
        raise ValueError("IndicTrans2 supports the configured Indic languages only; choose OPUS Marian for European languages.")
    task = "indictrans-en-indic" if source == "en" else "indictrans-indic-en"
    entry = model_entry(task)
    path = Path(entry["path"])
    review = path / "code-review.json"
    if not review.is_file() or json.loads(review.read_text()).get("revision") != entry["revision"]:
        raise ModelUnavailable("IndicTrans2 requires accepted model terms and a local code review for this exact revision. "
                               "See docs/TRAINING.md; OPUS is the available local alternative.")
    try:
        from IndicTransToolkit import IndicProcessor
    except ImportError as exc:
        raise ModelUnavailable("Install the reviewed IndicTransToolkit in a compatible isolated environment.") from exc
    with resource_lock():
        torch = torch_setup()
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True, trust_remote_code=True).eval()
        processor = IndicProcessor(inference=True)
        translated = []
        try:
            for i, text in enumerate(texts):
                batch = processor.preprocess_batch([text], src_lang=INDIC_CODES[source], tgt_lang=INDIC_CODES[target])
                inputs = tokenizer(batch, return_tensors="pt", padding=True)
                if inputs.input_ids.shape[-1] > 512:
                    raise ValueError("IndicTrans2 segment exceeds 512 tokens; split the transcript segment first.")
                with torch.inference_mode():
                    out = model.generate(**inputs, max_new_tokens=512, num_beams=4)
                decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
                translated.extend(processor.postprocess_batch(decoded, lang=INDIC_CODES[target]))
                progress((i + 1) / len(texts), "Translating with local IndicTrans2")
            return translated, entry["repo"] + "@" + entry["revision"][:12]
        finally:
            del model, tokenizer

