"""Language identification with fastText's lid.176 model (fasttext-predict; model CC BY-SA 3.0).

The compressed model (lid.176.ftz, under 1 MB) is fetched once to ``CAF_CORPUS_ROOT/models/``
(``python -m dataset_creation.corpora.language`` fetches it; compute nodes have no internet).
"""

import logging
import re
from pathlib import Path

from utils.paths import CORPUS_ROOT

log = logging.getLogger(__name__)

# dl.fbaipublicfiles.com (the official URL) answers 403; this Hugging Face mirror holds the same file.
MODEL_REPO, MODEL_NAME = "julien-c/fasttext-language-id", "lid.176.ftz"
MODEL_PATH = CORPUS_ROOT / "models" / MODEL_NAME
_model = None


def _load(path: Path = MODEL_PATH):
    global _model
    if _model is None:
        import fasttext

        if not path.is_file():
            from huggingface_hub import hf_hub_download

            log.info("language: fetching %s/%s -> %s", MODEL_REPO, MODEL_NAME, path.parent)
            hf_hub_download(MODEL_REPO, MODEL_NAME, local_dir=path.parent)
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


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(MODEL_PATH, english_prob(["The central bank raised interest rates again.", "Die Zentralbank hat die Zinsen erhöht."]))
