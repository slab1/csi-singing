import sys, json
import numpy as np
from csi.semantic import *
from csi.llm_adapter import CachedLLM
from csi.cli import run_manifest as rm


class FakeBackend:
    """Back-translations come from a dict; ratings are fixed."""
    def __init__(self, back): self.back, self.calls = back, 0
    def complete(self, prompt, system, max_tokens, temperature):
        self.calls += 1
        if "Rate" in prompt:
            return "Rating: 4" if "Source lyric" in prompt else "5"
        for k, v in self.back.items():
            if k in prompt: return v
        return "unrelated words entirely"


def test_parse_rating():
    assert parse_rating("4") == 0.75 and parse_rating("Rating: 5/5") == 1.0
    assert parse_rating("no idea") is None and parse_rating("7") is None


def test_lexical_similarity():
    assert lexical_similarity("I will never leave you", "I will never leave you") > 0.99
    assert lexical_similarity("I will never leave you", "Café ÑANDÚ zebra") < 0.2
    assert lexical_similarity("Nunca", "nunca") > 0.99     # case/accents normalized


def test_scorer_lexical_fallback_ranks_faithful_over_wrong(tmp_path):
    b = FakeBackend({"Nunca te dejaré": "I will never leave you", "Hoy llueve": "Today it rains"})
    llm = CachedLLM(b, cache_dir=tmp_path)
    sc = SemanticScorer(llm, "I will never leave you", "en", "es")
    good, bad = sc("Nunca te dejaré"), sc("Hoy llueve")
    assert good > 0.99 and bad < 0.4 and good > bad
    assert sc.detail["Nunca te dejaré"]["back_text_lexical_only"] == 1.0   # flagged as weak mode


def test_scorer_with_embedder_and_judge(tmp_path):
    vecs = {"I will never leave you": [1, 0], "Nunca te dejaré": [0.9, 0.1], "Today it rains": [0, 1]}
    embed = lambda t: vecs.get(t, [0.5, 0.5])
    b = FakeBackend({"Nunca te dejaré": "I will never leave you"})
    sc = SemanticScorer(CachedLLM(b, cache_dir=tmp_path), "I will never leave you", "en", "es",
                        embed_fn=embed, use_judge=True)
    v = sc("Nunca te dejaré")
    assert set(sc.detail["Nunca te dejaré"]) >= {"direct", "back", "judge"}
    assert 0.8 < v <= 1.0


def test_naturalness_and_cache(tmp_path):
    b = FakeBackend({}); llm = CachedLLM(b, cache_dir=tmp_path)
    n = NaturalnessScorer(llm, "es")
    assert n("Nunca te dejaré") == 1.0 and n("Nunca te dejaré") == 1.0 and b.calls == 1


def test_runner_with_llm_scorers(tmp_path):
    items = [{"id": "p1", "lang": "es", "src_lang": "en", "src": "I will never leave you",
              "durs": [0.4] * 6, "weights": [1, .25, .5, .25, .8, .25], "source_negated": True,
              "candidates": ["Nunca te dejaré", "Jamás me iré de aquí yo", "the love of my life"]}]
    m = tmp_path / "m.json"; m.write_text(json.dumps(items))
    b = FakeBackend({"Nunca te dejaré": "I will never leave you"})
    out = tmp_path / "o.json"
    rc = rm.main([str(m), "--out", str(out), "--llm-scorers", "--judge", "--cache-dir", str(tmp_path / "c"),
                  "--csv", str(tmp_path / "o.csv")], backend=b)
    assert rc == 0
    r = json.load(open(out))[0]
    sel = next(x for x in r["records"] if x["status"] in ("selected", "escalated"))
    assert sel["scores"]["semantic"] is not None and sel["scores"]["naturalness"] is not None
    assert "semantic_detail" in sel
    rejected = [x for x in r["records"] if x["status"] == "rejected_hard"]
    assert rejected and all("semantic_detail" not in x for x in rejected)     # no API spend on rejects
    assert "semantic" in (tmp_path / "o.csv").read_text().splitlines()[0]


def test_runner_requires_src_for_llm_scorers(tmp_path, capsys):
    m = tmp_path / "m.json"
    m.write_text(json.dumps([{"id": "p1", "lang": "es", "durs": [0.5] * 5, "candidates": ["Te quiero mucho"]}]))
    rc = rm.main([str(m), "--out", str(tmp_path / "o.json"), "--llm-scorers", "--cache-dir", str(tmp_path / "c")],
                 backend=FakeBackend({}))
    assert rc == 1 and "needs 'src'" in capsys.readouterr().err
