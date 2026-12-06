"""Trainable language ID for the MLCE hard filter (replaces the stopword heuristic).

CharNgramLangID: multinomial naive Bayes over character 1-3-grams, uniform prior over the
fitted languages. Fit it once on a corpus per language (ideally lyric-like text, one line per
row), save the profile as JSON, then pass it to the filter:

    csi-langid fit es=spanish.txt en=english.txt --out langid.json
    csi-langid check langid.json es "Nunca te dejaré"
    csi-run manifest.json --out results.json --langid langid.json

The model returns P(target language | text) among the FITTED languages only, so fit every
language you expect candidates to drift into (typically the source and target of the pair).
Accuracy on very short strings depends heavily on the training corpus; check it on held-out
lyrics before trusting it.

LangdetectLangID is an optional adapter for the `langdetect` package (UNTESTED here: the
package could not be installed in the build environment).
"""
from __future__ import annotations
import argparse, json, math, re, sys
from collections import Counter

_KEEP = re.compile(r"[^a-záéíóúüñàèìòùâêîôûäëïöçãõ' ]+")


def _normalize(text):
    return _KEEP.sub(" ", text.lower())


def _grams(text, n_max=3):
    out = []
    for word in _normalize(text).split():
        w = f" {word} "
        for n in range(1, n_max + 1):
            out.extend(w[i:i + n] for i in range(len(w) - n + 1))
    return out


class CharNgramLangID:
    def __init__(self, n_max=3, alpha=0.1):
        self.n_max, self.alpha = n_max, alpha
        self.counts = {}      # lang -> Counter of n-grams
        self.totals = {}      # lang -> total n-gram count
        self.vocab = set()

    def fit(self, corpora):
        """corpora: {lang: iterable of text lines}."""
        for lang, lines in corpora.items():
            c = self.counts.setdefault(lang, Counter())
            for line in lines:
                c.update(_grams(line, self.n_max))
            self.totals[lang] = sum(c.values())
            self.vocab.update(c)
        return self

    @property
    def languages(self):
        return sorted(self.counts)

    def log_likelihoods(self, text):
        grams = _grams(text, self.n_max)
        v = len(self.vocab) + 1
        return {lang: sum(math.log((c[g] + self.alpha) / (self.totals[lang] + self.alpha * v)) for g in grams)
                for lang, c in self.counts.items()}

    def posterior(self, text):
        ll = self.log_likelihoods(text)
        if not ll:
            raise ValueError("model has no fitted languages")
        m = max(ll.values())
        w = {k: math.exp(v - m) for k, v in ll.items()}
        z = sum(w.values())
        return {k: v / z for k, v in w.items()}

    def __call__(self, text, lang):
        """P(lang | text); signature matches the `langid` hook in csi.mlce."""
        if lang not in self.counts:
            raise KeyError(f"language '{lang}' was not fitted (have: {self.languages})")
        if not _grams(text, self.n_max):
            return 0.0                      # nothing to judge: never passes the filter
        return self.posterior(text)[lang]

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"n_max": self.n_max, "alpha": self.alpha,
                       "counts": {k: dict(v) for k, v in self.counts.items()}}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        d = json.load(open(path, encoding="utf-8"))
        m = cls(d["n_max"], d["alpha"])
        for lang, c in d["counts"].items():
            m.counts[lang] = Counter(c)
            m.totals[lang] = sum(c.values())
            m.vocab.update(c)
        return m


class LangdetectLangID:
    """Optional adapter (pip install langdetect). UNTESTED here."""

    def __init__(self):
        from langdetect import detect_langs, DetectorFactory
        DetectorFactory.seed = 0
        self._detect = detect_langs

    def __call__(self, text, lang):
        try:
            return {r.lang: r.prob for r in self._detect(text)}.get(lang, 0.0)
        except Exception:
            return 0.0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fit or query a character n-gram language-ID profile")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit from text files, one line per sample")
    f.add_argument("pairs", nargs="+", help="lang=path, e.g. es=spanish.txt en=english.txt")
    f.add_argument("--out", required=True)
    c = sub.add_parser("check", help="print P(lang | text)")
    c.add_argument("profile"); c.add_argument("lang"); c.add_argument("text")
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        corpora = {}
        for item in a.pairs:
            lang, _, path = item.partition("=")
            if not lang or not path:
                print(f"expected lang=path, got '{item}'", file=sys.stderr); return 1
            corpora[lang] = open(path, encoding="utf-8").read().splitlines()
        model = CharNgramLangID().fit(corpora)
        model.save(a.out)
        print(f"fitted {model.languages} ({sum(model.totals.values())} n-grams) -> {a.out}")
        return 0
    model = CharNgramLangID.load(a.profile)
    print(f"P({a.lang} | text) = {model(a.text, a.lang):.4f}   all: " +
          ", ".join(f"{k}={v:.3f}" for k, v in model.posterior(a.text).items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
