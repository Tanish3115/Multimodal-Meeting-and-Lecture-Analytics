"""Supported translation languages and the local checkpoints that serve them."""
from typing import Literal

LanguageCode = Literal["en", "kn", "hi", "ta", "te", "ml", "fr", "es", "de"]
SourceLanguageCode = Literal["auto", "en", "kn", "hi", "ta", "te", "ml", "fr", "es", "de"]

LANGUAGE_NAMES = {
    "en": "English", "kn": "Kannada", "hi": "Hindi", "ta": "Tamil",
    "te": "Telugu", "ml": "Malayalam", "fr": "French", "es": "Spanish", "de": "German",
}
INDIC_CODES = {
    "en": "eng_Latn", "kn": "kan_Knda", "hi": "hin_Deva", "ta": "tam_Taml",
    "te": "tel_Telu", "ml": "mal_Mlym",
}
DRAVIDIAN_TOKENS = {"kn": "kan", "ta": "tam", "te": "tel", "ml": "mal"}
OPUS_MODELS = {
    "en-kn": "Helsinki-NLP/opus-mt-en-dra",
    "kn-en": "Helsinki-NLP/opus-mt-dra-en",
    "en-hi": "Helsinki-NLP/opus-mt-en-hi",
    "hi-en": "Helsinki-NLP/opus-mt-hi-en",
    **{pair: "Helsinki-NLP/opus-mt-" + pair
       for language in ("fr", "es", "de")
       for pair in ("en-" + language, language + "-en")},
}
OPUS_ALIASES = {
    **{"en-" + language: "en-kn" for language in ("ta", "te", "ml")},
    **{language + "-en": "kn-en" for language in ("ta", "te", "ml")},
}


def opus_task(source, target):
    """Resolve a direct English route to its shared registry checkpoint."""
    pair = source + "-" + target
    task = OPUS_ALIASES.get(pair, pair)
    if task not in OPUS_MODELS:
        raise ValueError("No direct OPUS route; translate through English.")
    return task


def translation_inventory():
    """Model inventory rows compatible with the API's task/label/repo list."""
    rows = []
    for task, repo in OPUS_MODELS.items():
        source, target = task.split("-")
        label = LANGUAGE_NAMES[source] + " → " + LANGUAGE_NAMES[target]
        if task == "en-kn":
            label = "English → Kannada, Tamil, Telugu, Malayalam"
        elif task == "kn-en":
            label = "Kannada, Tamil, Telugu, Malayalam → English"
        rows.append((task, label, repo))
    return rows


def language_options():
    return [{"code": code, "name": name} for code, name in LANGUAGE_NAMES.items()]
