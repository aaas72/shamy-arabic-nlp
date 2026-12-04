"""Baseline Arabic dialect classifier: multinomial Naive Bayes over word and char n-grams.
Pure Python. Trained on a small built-in seed corpus by default; retrain with your own data."""
import json
import math
import re
from typing import Optional
from collections import Counter, defaultdict

from .normalize import normalize
from ._corpus import TRAIN

DIALECTS = ("MSA", "EGY", "GLF", "LEV", "MAG")
_ARABIC_LETTER = re.compile(r"[\u0621-\u064A\u0671-\u06D3\u06EE-\u06EF\u06FA-\u06FF\uFB50-\uFDFF\uFE70-\uFEFF]")


def _features(text, n_range=(2, 4)):
    t = normalize(text, ya=True, repeats=1)
    words = t.split()
    feats = ["w:" + w for w in words]
    for w in words:
        pw = f"^{w}$"
        for n in range(n_range[0], n_range[1] + 1):
            for i in range(len(pw) - n + 1):
                feats.append("c:" + pw[i:i + n])
    return feats


class DialectClassifier:
    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self.labels = []
        self.counts = {}
        self.totals = {}
        self.priors = {}
        self.vocab = set()

    def fit(self, data):
        """data: dict label -> list of sentences, or iterable of (text, label)."""
        if isinstance(data, dict):
            data = [(t, l) for l, ts in data.items() for t in ts]
        counts = defaultdict(Counter)
        docs = Counter()
        for text, label in data:
            docs[label] += 1
            counts[label].update(_features(text))
        self.labels = sorted(counts)
        self.counts = {l: dict(counts[l]) for l in self.labels}
        self.totals = {l: sum(counts[l].values()) for l in self.labels}
        n = sum(docs.values())
        self.priors = {l: math.log(docs[l] / n) for l in self.labels}
        self.vocab = {f for l in self.labels for f in counts[l]}
        return self

    def scores(self, text):
        """Return log-scores per label. Raises ``ValueError`` if the classifier is not fitted."""
        if not self.labels:
            raise ValueError("classifier is not fitted: call fit() first")
        feats = _features(text)
        v = len(self.vocab) or 1
        out = {}
        for l in self.labels:
            c, tot = self.counts[l], self.totals[l]
            s = self.priors[l]
            for f in feats:
                if f in self.vocab:
                    s += math.log((c.get(f, 0) + self.alpha) / (tot + self.alpha * v))
            out[l] = s
        return out

    def predict_proba(self, text):
        sc = self.scores(text)
        m = max(sc.values())
        exps = {l: math.exp(s - m) for l, s in sc.items()}
        z = sum(exps.values())
        return {l: e / z for l, e in exps.items()}

    def predict(self, text):
        sc = self.scores(text)
        return max(sc, key=sc.get)

    def accuracy(self, data):
        """Return the fraction of correct predictions, or ``0.0`` for no pairs."""
        pairs = [(t, l) for l, ts in data.items() for t in ts] if isinstance(data, dict) else list(data)
        if not pairs:
            return 0.0
        return sum(self.predict(t) == l for t, l in pairs) / len(pairs)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"alpha": self.alpha, "counts": self.counts, "priors": self.priors}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"{path} is not a valid saved DialectClassifier model"
            ) from exc

        required_keys = {"alpha", "counts", "priors"}
        if not isinstance(d, dict) or not required_keys.issubset(d):
            raise ValueError(f"{path} is not a valid saved DialectClassifier model")
        c = cls(d["alpha"])
        c.counts, c.priors = d["counts"], d["priors"]
        c.labels = sorted(c.counts)
        c.totals = {l: sum(v.values()) for l, v in c.counts.items()}
        c.vocab = {f for v in c.counts.values() for f in v}
        return c


_default = None


def default_classifier() -> DialectClassifier:
    global _default
    if _default is None:
        _default = DialectClassifier().fit(TRAIN)
    return _default


def predict_dialect(text: str) -> Optional[str]:
    """Predict one of MSA, EGY, GLF, LEV, MAG using the built-in toy baseline.

    Returns None if text has no Arabic letters (empty, whitespace, digits, Latin text, or punctuation)."""
    if not text.strip() or not _ARABIC_LETTER.search(text):
        return None
    return default_classifier().predict(text)
