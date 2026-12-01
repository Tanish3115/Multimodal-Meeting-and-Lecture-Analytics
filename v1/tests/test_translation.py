from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from backend.app.schemas import ExportRequest, Preferences, TranslationRequest
from ml import translation
from ml.languages import LANGUAGE_NAMES, OPUS_ALIASES, opus_task


@pytest.mark.parametrize("language", ["ta", "te", "ml", "fr", "es", "de"])
def test_added_languages_validate_for_translation_settings_and_export(language):
    assert TranslationRequest(source=language, target="en").source == language
    assert TranslationRequest(source="en", target=language).target == language
    assert ExportRequest(format="docx", target=language).target == language
    prefs = Preferences(default_language=language, translation_target=language)
    assert prefs.translation_target == language


def test_unknown_languages_and_providers_do_not_bypass_validation():
    with pytest.raises(ValueError, match="Unsupported"):
        translation.translate(["Hello"], "xx", "xx")
    with pytest.raises(ValueError, match="provider"):
        translation.translate(["Hello"], "en", "en", provider="remote")
    with pytest.raises(ValidationError):
        TranslationRequest(source="ja", target="en")
    with pytest.raises(ValueError, match="IndicTrans2"):
        translation.translate(["Hello"], "en", "fr", provider="indictrans2")


def test_pivot_retains_alignment_and_has_monotonic_progress(monkeypatch):
    calls, progress = [], []
    def direct(texts, source, target, callback):
        calls.append((list(texts), source, target))
        for fraction in (0.5, 1.0):
            callback(fraction, "working")
        return [text + ":" + target for text in texts], source + "-" + target
    monkeypatch.setattr(translation, "opus", direct)
    out, model = translation.translate(["one", "two"], "ta", "fr",
                                       progress=lambda value, _: progress.append(value))
    assert out == ["one:en:fr", "two:en:fr"]
    assert [(source, target) for _, source, target in calls] == [("ta", "en"), ("en", "fr")]
    assert model == "ta-en -> en-fr"
    assert progress == sorted(progress)
    assert progress[0] == 0.25 and progress[-1] == 1.0


@pytest.mark.parametrize("language,token", [("kn", "kan"), ("ta", "tam"), ("te", "tel"), ("ml", "mal")])
def test_shared_dravidian_weights_use_target_token_only(monkeypatch, language, token):
    import transformers
    tasks, inputs = [], []
    class Tokenizer:
        supported_language_codes = [">>kan<<", ">>tam<<", ">>tel<<", ">>mal<<"]
        def __call__(self, text, **kwargs):
            inputs.append(text)
            class Tokens(dict):
                input_ids = SimpleNamespace(shape=(1, 5))
            return Tokens()
        def decode(self, ids, **kwargs):
            return "translated"
    class Model:
        def eval(self): return self
        def generate(self, **kwargs): return [[1]]
    monkeypatch.setattr(transformers.MarianTokenizer, "from_pretrained", lambda *a, **k: Tokenizer())
    monkeypatch.setattr(transformers.MarianMTModel, "from_pretrained", lambda *a, **k: Model())
    monkeypatch.setattr(translation, "resource_lock", nullcontext)
    monkeypatch.setattr(translation, "torch_setup", lambda: SimpleNamespace(inference_mode=nullcontext))
    def entry(task):
        tasks.append(task)
        return {"path": "test", "repo": task, "revision": "123456789012"}
    monkeypatch.setattr(translation, "model_entry", entry)
    assert translation.translate(["Hello"], "en", language)[0] == ["translated"]
    assert tasks == ["en-kn"] and all(text.startswith(">>" + token + "<< ") for text in inputs)
    tasks.clear(); inputs.clear()
    translation.translate(["source"], language, "en")
    assert tasks == ["kn-en"] and inputs == ["source", "source"]


def test_all_configured_languages_have_both_english_routes():
    for language in set(LANGUAGE_NAMES) - {"en"}:
        assert opus_task("en", language)
        assert opus_task(language, "en")
    assert len(set(OPUS_ALIASES.values())) == 2
