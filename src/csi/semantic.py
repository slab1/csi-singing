"""Semantic and naturalness scorers for MLCE v1. All LLM calls go through CachedLLM.

SemanticScorer components (score = mean of those available, each in [0,1]):
  direct   cosine(embed(source), embed(candidate))           needs a multilingual embedder
  back     similarity(source, LLM back-translation of cand)  embedder if given, else lexical char-3gram
  judge    LLM meaning-preservation rating 1-5 -> [0,1]      optional (use_judge=True)
The LLM judge is ONE signal, never the final authority (see plan). Lexical back-translation
similarity penalizes valid paraphrase, so treat the no-embedder mode as a weak fallback.
"""
from __future__ import annotations
import re, unicodedata
import numpy as np

BACK_PROMPT = "Translate this {tgt} song lyric into {src}. Return only the translation.\n\n{text}"
JUDGE_PROMPT = ("Source lyric ({src}): {source}\nTranslation ({tgt}): {cand}\n\n"
                "Rate how well the translation preserves the source's meaning, emotion and key imagery, "
                "from 1 (wrong or very different) to 5 (faithful). Reply with only the number.")
NATURAL_PROMPT = ("Is this {tgt} song lyric natural, fluent, idiomatic {tgt}? Ignore rhyme and meter.\n\n{cand}\n\n"
                  "Rate from 1 (unnatural or ungrammatical) to 5 (native-sounding). Reply with only the number.")


def _strip(s):
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


def _ngrams(s, n=3):
    s = re.sub(r"[^a-z0-9 ]", "", _strip(s))
    s = f"  {s}  "
    v = {}
    for i in range(len(s) - n + 1):
        g = s[i:i + n]; v[g] = v.get(g, 0) + 1
    return v


def lexical_similarity(a, b):
    va, vb = _ngrams(a), _ngrams(b)
    dot = sum(va[g] * vb.get(g, 0) for g in va)
    na, nb = np.sqrt(sum(x * x for x in va.values())), np.sqrt(sum(x * x for x in vb.values()))
    return float(dot / (na * nb)) if na and nb else 0.0


def cosine(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    d = np.linalg.norm(u) * np.linalg.norm(v)
    return float(np.clip(u @ v / d, 0, 1)) if d else 0.0


def parse_rating(text):
    """Return rating mapped to [0,1], or None if no 1-5 digit is found."""
    m = re.search(r"\b([1-5])\b", text or "")
    return (int(m.group(1)) - 1) / 4 if m else None


class SentenceTransformerEmbedder:
    """Optional. Needs `pip install sentence-transformers` and a model download; neither was
    possible in the build sandbox, so this class is UNTESTED here. Verify the model name."""
    def __init__(self, model_name="paraphrase-multilingual-MiniLM-L12-v2"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model_name)

    def __call__(self, text):
        return self.m.encode([text], normalize_embeddings=True)[0]


class SemanticScorer:
    def __init__(self, llm, source, src_lang, tgt_lang, embed_fn=None, use_judge=False):
        self.llm, self.source, self.src, self.tgt = llm, source, src_lang, tgt_lang
        self.embed, self.use_judge = embed_fn, use_judge
        self.detail = {}   # text -> {component: value}, for STIR Evaluation records

    def __call__(self, cand):
        comp = {}
        if self.embed is not None:
            comp["direct"] = cosine(self.embed(self.source), self.embed(cand))
        back = self.llm(BACK_PROMPT.format(src=self.src, tgt=self.tgt, text=cand), tag="back")
        comp["back"] = (cosine(self.embed(self.source), self.embed(back)) if self.embed is not None
                        else lexical_similarity(self.source, back))
        comp["back_text_lexical_only"] = float(self.embed is None)
        if self.use_judge:
            r = parse_rating(self.llm(JUDGE_PROMPT.format(src=self.src, tgt=self.tgt, source=self.source, cand=cand),
                                      tag="judge"))
            if r is not None:
                comp["judge"] = r
        self.detail[cand] = comp
        vals = [comp[k] for k in ("direct", "back", "judge") if k in comp]
        return float(np.mean(vals)) if vals else None


class NaturalnessScorer:
    """LLM fluency rating (the Claude API gives no token log-probs to use instead). Weak signal;
    expected to get a low fitted weight."""
    def __init__(self, llm, tgt_lang):
        self.llm, self.tgt = llm, tgt_lang

    def __call__(self, cand):
        return parse_rating(self.llm(NATURAL_PROMPT.format(tgt=self.tgt, cand=cand), tag="natural"))
