"""Review text: embeddings for clustering and simple themes for evidence.

Backends
  sentence-transformers  the multilingual model named in config.yaml
  tfidf                  character n-gram TF-IDF + SVD. Offline and lexical: it
                         matches spelling, not meaning. It is NOT a drop-in
                         equivalent of the multilingual model.
  none                   no text features (rating and has_review stay)
"""

from __future__ import annotations

import numpy as np

THEME_WORDS = {
    "delivery": [
        "delivery bahut late", "nahi aaya", "courier", "two weeks", "tracking", "galat address",
        "delivery boy", "wait karna", "delivery late",
    ],
    "quality": [
        "bekar", "toot gaya", "very cheap", "faded", "duplicate", "stopped working",
        "average quality",
    ],
    "packaging": ["tuta", "packing was damaged", "seal open", "leaked", "better packing"],
    "refund and support": ["refund", "return pickup", "customer care", "paise wapas", "support"],
    "size and fit": ["size galat", "wrong size", "fitting", "size thoda"],
}  # fmt: skip


def themes(texts) -> dict[str, int]:
    """Count complaint themes with a small keyword list."""
    counts = {
        name: sum(any(w in t for w in words) for t in (str(x).lower() for x in texts))
        for name, words in THEME_WORDS.items()
    }
    return {k: v for k, v in sorted(counts.items(), key=lambda kv: -kv[1]) if v}


class TextEncoder:
    def __init__(self, backend: str, model: str):
        if backend not in {"sentence-transformers", "tfidf", "none"}:
            raise ValueError(f"Unknown text backend: {backend}")
        self.backend, self.model_name = backend, model
        self._pipe = None

    def fit(self, reference_texts):
        """TF-IDF learns its vocabulary from the reference period only."""
        if self.backend == "tfidf":
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.pipeline import make_pipeline

            texts = list(reference_texts)
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=3)
            width = vec.fit_transform(texts).shape[1]
            svd = TruncatedSVD(min(64, width - 1), random_state=0)
            self._pipe = make_pipeline(vec, svd).fit(texts)
        elif self.backend == "sentence-transformers":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise RuntimeError(
                    "text_backend is sentence-transformers but it is not installed. "
                    'Run: pip install -e ".[text]", or set text_backend: tfidf.'
                ) from e
            self._pipe = SentenceTransformer(self.model_name)
        return self

    def encode(self, texts) -> np.ndarray | None:
        if self.backend == "none":
            return None
        unique, inverse = np.unique(
            np.asarray(texts, dtype=object).astype(str), return_inverse=True
        )
        if self.backend == "tfidf":
            vec = self._pipe.transform(unique)
        else:
            vec = self._pipe.encode(
                list(unique), batch_size=256, normalize_embeddings=True, show_progress_bar=False
            )
        return np.asarray(vec, dtype=np.float32)[inverse]
