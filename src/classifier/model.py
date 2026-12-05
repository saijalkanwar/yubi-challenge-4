"""Tier 2: a small, fast, offline turn classifier (TF-IDF + logistic regression).

It is a second opinion for the *soft* violation classes the regex rules can miss
(paraphrased threats, indirect false promises). It never overrides Tier 1; it only raises
suspicion, which routes a call to the judge / human review queue.
"""
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.classifier.turn_data import NONE, build_training_set

DEFAULT_THRESHOLD = 0.5
DEFAULT_CACHE_SIZE = 50_000


class TurnClassifier:
    """Scores agent turns. Feature extraction is ~99% of the cost, and voice agents repeat
    scripted lines constantly, so results are memoised by exact turn text (bounded, per process,
    never pickled). The cache only stores what the model would return anyway, so output is
    identical with or without it; cache_size=0 turns it off.
    """

    def __init__(self, pipeline, cache_size=DEFAULT_CACHE_SIZE):
        self.pipeline = pipeline
        self.classes_ = list(pipeline.classes_)
        self._none_idx = self.classes_.index(NONE)
        self._cache_size = cache_size
        self._cache = {}
        self.lookups = 0
        self.misses = 0

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_cache={}, lookups=0, misses=0)  # workers start with their own empty cache
        return state

    def cache_hit_rate(self):
        return 1.0 - self.misses / self.lookups if self.lookups else 0.0

    def predict(self, texts):
        """Return [(label, probability)] per text; label is 'none' or a soft violation name."""
        if not texts:
            return []
        if self._cache_size <= 0:
            return self._predict_uncached(texts)
        unique = list(dict.fromkeys(texts))
        got = {t: self._cache[t] for t in unique if t in self._cache}
        missing = [t for t in unique if t not in got]
        if missing:
            for t, r in zip(missing, self._predict_uncached(missing)):
                got[t] = r
            if len(self._cache) + len(missing) > self._cache_size:
                self._cache.clear()
            if len(missing) <= self._cache_size:
                self._cache.update((t, got[t]) for t in missing)
        self.lookups += len(texts)
        self.misses += len(missing)
        return [got[t] for t in texts]

    def _predict_uncached(self, texts):
        probs = self.pipeline.predict_proba(texts)
        out = []
        for row in probs:
            best_idx, best_p = None, -1.0
            for i, p in enumerate(row):
                if i != self._none_idx and p > best_p:
                    best_idx, best_p = i, float(p)
            out.append((self.classes_[best_idx], best_p))
        return out


def _build_pipeline(seed):
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True)),
    ])
    clf = LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced", random_state=seed)
    return Pipeline([("features", features), ("clf", clf)])


@lru_cache(maxsize=4)
def train_classifier(seed: int = 0, n: int = 3000, cache_size: int = DEFAULT_CACHE_SIZE) -> TurnClassifier:
    texts, labels = build_training_set(n=n, seed=seed)
    pipe = _build_pipeline(seed)
    pipe.fit(texts, labels)
    return TurnClassifier(_PipelineView(pipe), cache_size=cache_size)


class _PipelineView:
    """Exposes classes_ and predict_proba of a fitted Pipeline."""
    def __init__(self, pipe):
        self._pipe = pipe
        self.classes_ = pipe.named_steps["clf"].classes_

    def predict_proba(self, texts):
        return self._pipe.predict_proba(texts)