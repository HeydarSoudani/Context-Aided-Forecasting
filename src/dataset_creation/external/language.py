"""Language identification with fastText's lid.176 model (fasttext-predict; model CC BY-SA 3.0).

The compressed model (lid.176.ftz, under 1 MB) is fetched once to ``data_raw/corpora/models/``
together with the forecast-news days (``forecast_news.fetch``; compute nodes have no internet).
"""

import re
from pathlib import Path

from utils.paths import CORPUS_ROOT

# dl.fbaipublicfiles.com (the official URL) answers 403; this Hugging Face mirror holds the same file.
MODEL_REPO, MODEL_NAME = "julien-c/fasttext-language-id", "lid.176.ftz"
MODEL_PATH = CORPUS_ROOT / "models" / MODEL_NAME
_model = None


def download(path: Path = MODEL_PATH) -> bool:
    """Fetch the model if it is not there; returns whether it was fetched."""
    if path.is_file():
        return False
    from huggingface_hub import hf_hub_download

    hf_hub_download(MODEL_REPO, MODEL_NAME, local_dir=path.parent)
    return True


def _load(path: Path = MODEL_PATH):
    global _model
    if _model is None:
        import fasttext

        download(path)
        _model = fasttext.load_model(str(path))
    return _model


def english_prob(texts: list[str], chars: int = 1000) -> list[float]:
    """P(English) of each text, judged on its first ``chars`` characters (one line, as fastText expects)."""
    model = _load()
    out = []
    for t in texts:   # one call per text: fasttext-predict returns no probabilities for a list
        labels, probs = model.predict(re.sub(r"\s+", " ", t[:chars]).strip(), k=1)
        out.append(float(probs[0]) if labels and labels[0] == "__label__en" else 0.0)
    return out

