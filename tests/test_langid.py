import json
import pytest
from csi.langid import CharNgramLangID, main as langid_main
from csi.mlce import PhraseSpec, Note, hard_filters, rank
from _corpora import ES, EN, HELD_ES, HELD_EN


@pytest.fixture(scope="module")
def model():
    return CharNgramLangID().fit({"es": ES, "en": EN})


def test_heldout_lines_classified(model):
    for t in HELD_ES:
        assert model(t, "es") > 0.9, t
    for t in HELD_EN:
        assert model(t, "en") > 0.9, t


def test_posterior_sums_to_one_and_is_target_specific(model):
    p = model.posterior("te quiero mucho")
    assert abs(sum(p.values()) - 1) < 1e-9
    assert model("the love of my life", "es") < 0.1


def test_unfitted_language_and_empty_text(model):
    with pytest.raises(KeyError, match="not fitted"):
        model("hola", "fr")
    assert model("", "es") == 0.0 and model("123 !!!", "es") == 0.0     # nothing to judge -> never passes


def test_save_load_roundtrip(model, tmp_path):
    p = tmp_path / "p.json"; model.save(p)
    m2 = CharNgramLangID.load(p)
    assert m2.languages == ["en", "es"]
    for t in HELD_ES + HELD_EN:
        assert m2(t, "es") == pytest.approx(model(t, "es"))


def notes(n=6):
    return [Note(i * 0.5, (i + 1) * 0.5, 0.5) for i in range(n)]


def test_filter_uses_model_and_fixes_stopword_gap(model):
    spec = PhraseSpec(notes(6), "es", budget=6)
    # a valid Spanish line with no stopwords: the old heuristic judged this by luck, the model by evidence
    assert not any(r.startswith("language") for r in hard_filters("Nunca te dejaré", spec, langid=model))
    assert "language:not_target" in hard_filters("I will never leave you", spec, langid=model)


def test_rank_accepts_model(model):
    spec = PhraseSpec(notes(6), "es", budget=6)
    res = rank(["Nunca te dejaré", "I will never leave you"], spec, langid=model)
    st = {r["text"]: r["status"] for r in res["records"]}
    assert st["I will never leave you"] == "rejected_hard" and st["Nunca te dejaré"] != "rejected_hard"


def test_cli_fit_and_check(tmp_path, capsys):
    es, en = tmp_path / "es.txt", tmp_path / "en.txt"
    es.write_text("\n".join(ES), encoding="utf-8"); en.write_text("\n".join(EN), encoding="utf-8")
    out = tmp_path / "p.json"
    assert langid_main(["fit", f"es={es}", f"en={en}", "--out", str(out)]) == 0
    assert langid_main(["check", str(out), "es", "te quiero mucho"]) == 0
    assert "P(es | text)" in capsys.readouterr().out
    assert langid_main(["fit", "badarg", "--out", str(out)]) == 1


def test_runner_langid_flag(tmp_path, model):
    import csi.cli.run_manifest as rm
    prof = tmp_path / "p.json"; model.save(prof)
    m = tmp_path / "m.json"
    m.write_text(json.dumps([{"id": "a", "lang": "es", "durs": [0.5] * 6,
                              "candidates": ["Nunca te dejaré", "I will never leave you"]}]))
    assert rm.main([str(m), "--out", str(tmp_path / "o.json"), "--langid", str(prof)]) == 0
    rec = {r["text"]: r["status"] for r in json.load(open(tmp_path / "o.json"))[0]["records"]}
    assert rec["I will never leave you"] == "rejected_hard"
