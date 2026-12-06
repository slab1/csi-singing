import pytest
from csi.syllables import (EnglishLexicon, syllabify_phones, analyze, count_syllables, set_default_lexicon,
                           get_default_lexicon, lexicon_misses)
from csi.mlce import PhraseSpec, Note, score_prosody, score_phonetic

CMU = """;;; comment line, ignored
COUNTRY  K AH1 N T R IY0
COUNTRY(2)  K AH1 N T R IY2
HELLO  HH AH0 L OW1
EXTRA  EH1 K S T R AH0
SING  S IH1 NG
LOVE  L AH1 V
STRENGTH  S T R EH1 NG K TH
BEAUTIFUL  B Y UW1 T AH0 F AH0 L
NEVER  N EH1 V ER0
LEAVE  L IY1 V
YOU  Y UW1
DON'T  D OW1 N T
INSPIRE  IH2 N S P AY1 ER0
HMM  HH M
"""


@pytest.fixture
def lex(tmp_path):
    p = tmp_path / "cmu.dict"; p.write_text(CMU, encoding="latin-1")
    return EnglishLexicon.from_cmudict_file(p)


@pytest.fixture(autouse=True)
def _reset_default():
    yield
    set_default_lexicon(None)


def test_parse_skips_comments_and_keeps_first_variant(lex):
    assert len(lex) == 13 and "country" in lex and "Country" in lex
    assert lex.entries["country"][-1] == "IY0"          # not the (2) variant


def test_maximal_onset_syllabification():
    s = syllabify_phones("K AH1 N T R IY0".split())
    assert [x.text for x in s] == ["K AH N", "T R IY"]
    assert [(x.onset, x.coda) for x in s] == [("K", "N"), ("T R", "")]
    s = syllabify_phones("EH1 K S T R AH0".split())
    assert [(x.onset, x.coda) for x in s] == [("", "K"), ("S T R", "")]     # STR is a legal onset
    s = syllabify_phones("IH2 N S P AY1 ER0".split())
    assert [(x.onset, x.coda) for x in s] == [("", "N"), ("S P", ""), ("", "")]   # in-SPY-er: NSP is not an onset, SP is


def test_stress_and_monosyllables(lex):
    c = lex.lookup("country")
    assert [x.stressed for x in c] == [True, False]
    h = lex.lookup("hello")
    assert [x.stressed for x in h] == [False, True]
    assert lex.lookup("love")[0].stressed is None          # monosyllable: no contrast
    assert lex.lookup("zzz") is None


def test_cluster_sizes_use_phonemes(lex):
    s = lex.lookup("strength")[0]
    assert (s.n_onset, s.n_coda) == (3, 3)                 # S T R / NG K TH, not letter counts
    assert lex.lookup("sing")[0].n_coda == 1               # 'ng' is ONE phoneme


def test_nucleus_less_word(lex):
    s = lex.lookup("hmm")
    assert len(s) == 1 and s[0].stressed is None


def test_analyze_with_and_without_lexicon(lex):
    words = analyze("beautiful country", "en", lexicon=lex)
    assert [len(w) for w in words] == [3, 2] and not any(s.guessed for w in words for s in w)
    guessed = analyze("beautiful country", "en")          # no lexicon: letter-based guess
    assert all(s.guessed and s.stressed is None for w in guessed for s in w)
    assert count_syllables("don't leave", "en", lexicon=lex) == 2     # apostrophe form found


def test_oov_word_falls_back_and_is_flagged(lex):
    w = analyze("zorbblat love", "en", lexicon=lex)
    assert all(s.guessed for s in w[0]) and not any(s.guessed for s in w[1])
    assert lexicon_misses("zorbblat love you", lex) == ["zorbblat"]
    assert lexicon_misses("anything") == ["anything"]      # no lexicon -> every word is a guess


def test_default_lexicon_is_used_and_clearable(lex):
    assert get_default_lexicon() is None
    set_default_lexicon(lex)
    assert count_syllables("country", "en") == 2 and not analyze("country", "en")[0][0].guessed
    set_default_lexicon(None)
    assert analyze("country", "en")[0][0].guessed


def test_spanish_unaffected_by_english_lexicon(lex):
    set_default_lexicon(lex)
    assert count_syllables("te quiero mucho", "es") == 5
    assert [s.stressed for s in analyze("cantar", "es")[0]] == [False, True]


def notes(durs, w):
    t, out = 0.0, []
    for d, x in zip(durs, w):
        out.append(Note(t, t + d, x)); t += d
    return out


def test_english_prosody_now_scored_with_lexicon(lex):
    spec_good = PhraseSpec(notes([0.5, 0.5], [1.0, 0.25]), "en", budget=2)     # 'COUNtry': stress on strong beat
    spec_bad = PhraseSpec(notes([0.5, 0.5], [0.25, 1.0]), "en", budget=2)
    assert score_prosody("country", spec_good)[0] is None                       # no lexicon: no stress info
    set_default_lexicon(lex)
    g, b = score_prosody("country", spec_good)[0], score_prosody("country", spec_bad)[0]
    assert g is not None and g > b


def test_phonetic_penalty_uses_phoneme_clusters(lex):
    set_default_lexicon(lex)
    fast = PhraseSpec(notes([0.15], [0.5]), "en", budget=1)
    slow = PhraseSpec(notes([0.6], [0.5]), "en", budget=1)
    s_fast, reasons = score_phonetic("strength", fast)
    s_slow, _ = score_phonetic("strength", slow)
    assert s_fast < s_slow and any("cluster" in r for r in reasons)
