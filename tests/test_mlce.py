import pytest
from csi.syllables import count_syllables, analyze, syllabify_word
from csi.mlce import *


def notes(durs, weights=None):
    t, out = 0.0, []
    for i, d in enumerate(durs):
        out.append(Note(t, t + d, (weights or [0.5] * len(durs))[i])); t += d
    return out


def test_es_syllable_counts():
    assert count_syllables("hola", "es") == 2
    assert count_syllables("corazón", "es") == 3
    assert count_syllables("tiempo", "es") == 2       # diphthong ie
    assert count_syllables("país", "es") == 2         # hiatus a-í
    assert count_syllables("poeta", "es") == 3        # hiatus o-e
    assert count_syllables("te quiero mucho", "es") == 5


def test_es_stress():
    w = analyze("corazón", "es")[0]
    assert [s.stressed for s in w] == [False, False, True]
    w = analyze("casa", "es")[0]
    assert [s.stressed for s in w] == [True, False]
    w = analyze("cantar", "es")[0]
    assert [s.stressed for s in w] == [False, True]


def test_es_onsets_codas():
    s = syllabify_word("pueblo", "es")
    assert [x.text for x in s] == ["pue", "blo"]      # bl is a valid onset cluster
    s = syllabify_word("cantar", "es")
    assert [x.text for x in s] == ["can", "tar"]


def test_en_approx():
    assert count_syllables("love", "en") == 1         # silent e
    assert count_syllables("heart beat", "en") == 2


def test_assign_notes():
    assert assign_notes(2, notes([0.5] * 5)) == [[0, 1, 2], [3, 4]]
    assert assign_notes(6, notes([0.5] * 5)) is None


def test_filters_pass_and_fail():
    spec = PhraseSpec(notes([0.5] * 6), "es", required_concepts=["quiero"])
    assert hard_filters("te quiero mucho", spec) == []           # 5 syl, budget 6, ok (+-1)
    assert any(r.startswith("syllable_budget") for r in hard_filters("te quiero", spec))
    assert any(r.startswith("concept:missing") for r in hard_filters("el amor de la vida", spec))
    assert any("unmapped" in r for r in hard_filters("te quiero 愛", spec))
    assert "language:not_target" in hard_filters("the love of my life", spec)


def test_negation_filter():
    spec = PhraseSpec(notes([0.5] * 5), "es", source_negated=True)
    assert "concept:negation_dropped" in hard_filters("yo te quiero mucho", spec)
    assert not any("negation" in r for r in hard_filters("no te quiero mas", spec))


def test_timing_infeasible():
    # 5 syllables into very short notes (0.05s each) -> infeasible
    spec = PhraseSpec(notes([0.05] * 5), "es", budget=5)
    assert any(r.startswith("timing:infeasible") for r in hard_filters("te quiero mucho", spec))


def test_singability_prefers_exact_fit():
    spec = PhraseSpec(notes([0.5] * 5), "es", budget=5)
    exact, _ = score_singability("te quiero mucho", spec)           # 5 syllables
    off, _ = score_singability("te quiero mucho más", spec)         # 6 -> impossible? 6>5 -> 0
    assert exact > off


def test_phonetic_cluster_penalty():
    fast = PhraseSpec(notes([0.15] * 3), "es", budget=3)
    slow = PhraseSpec(notes([0.6] * 3), "es", budget=3)
    s_fast, r = score_phonetic("tres brazos", fast)
    s_slow, _ = score_phonetic("tres brazos", slow)
    assert s_fast < s_slow


def test_prosody_soft_and_none():
    # 'cantar' (stress on last syl): strong beat on last note scores higher
    good = PhraseSpec(notes([0.5, 0.5], [0.25, 1.0]), "es", budget=2)
    bad = PhraseSpec(notes([0.5, 0.5], [1.0, 0.25]), "es", budget=2)
    assert score_prosody("cantar", good)[0] > score_prosody("cantar", bad)[0]
    assert score_prosody("love you", PhraseSpec(notes([0.5] * 2), "en"))[0] is None


def test_rank_keeps_rejected_and_selects():
    spec = PhraseSpec(notes([0.5] * 5, [1.0, 0.25, 0.8, 0.25, 0.5]), "es", budget=5,
                      required_concepts=["quiero"])
    cands = ["te quiero mucho", "the love of my life", "yo te quiero hoy", "quiero"]
    sem = lambda t: 0.9 if "quiero" in t else 0.2
    res = rank(cands, spec, semantic_fn=sem, naturalness_fn=lambda t: 0.5)
    assert len(res["records"]) == 4                      # nothing discarded
    statuses = {r["text"]: r["status"] for r in res["records"]}
    assert statuses["the love of my life"] == "rejected_hard"
    assert res["selected"] is not None
    assert res["unfitted_standardizer"] is True


def test_rank_escalates_on_close_call_and_empty():
    spec = PhraseSpec(notes([0.5] * 5), "es", budget=5)
    res = rank(["xyz abc"], spec)
    assert res["selected"] is None and res["escalate"]
    res = rank(["te quiero mucho", "te quiero mucho"], spec,
               semantic_fn=lambda t: 0.5, naturalness_fn=lambda t: 0.5)
    assert "top2_gap_below_epsilon" in res["escalation_reasons"]
    res = rank(["te quiero mucho"], spec, source_conf=0.2)
    assert "low_source_alignment_confidence" in res["escalation_reasons"]


def test_langid_no_evidence_not_rejected():
    spec = PhraseSpec(notes([0.5] * 5), "es", budget=5)
    assert not any(r.startswith("language") for r in hard_filters("Nunca te dejaré", spec))
    assert "language:not_target" in hard_filters("the love of my life", spec)
    assert default_langid("", "es") == 0.0


def test_es_synalepha():
    assert count_syllables("te amo", "es") == 2
    assert count_syllables("te amo", "es", synalepha=False) == 3
    assert count_syllables("te, amo", "es") == 3          # punctuation blocks synalepha
    assert count_syllables("mi alma", "es") == 2
    assert count_syllables("de oro", "es") == 2


def test_assign_notes_unequal_durations():
    # Two syllables: first needs >= 0.12s, second needs >= 0.12s.
    # Notes [0.08, 0.08, 0.50] require assigning [0, 1] -> 0.16s to syl 0 and [2] -> 0.50s to syl 1.
    ns = notes([0.08, 0.08, 0.50])
    assert assign_notes(2, ns) == [[0, 1], [2]]
    spec = PhraseSpec(ns, "es", budget=2)
    assert hard_filters("hola", spec) == []


def test_punctuation_in_concepts_and_negations():
    spec = PhraseSpec(notes([0.5] * 4), "es", budget=4, required_concepts=["corazón"], source_negated=True)
    assert hard_filters("¡No, corazón!", spec) == []
    spec_en = PhraseSpec(notes([0.5] * 3), "en", budget=3, source_negated=True)
    assert hard_filters("I don't know!", spec_en) == []


def test_high_note_closed_vowel_penalty():
    low = PhraseSpec([Note(0.0, 0.5, 0.5, pitch_midi=60.0), Note(0.5, 1.0, 0.5, pitch_midi=62.0)], "es", budget=2)
    high = PhraseSpec([Note(0.0, 0.5, 0.5, pitch_midi=76.0), Note(0.5, 1.0, 0.5, pitch_midi=77.0)], "es", budget=2)
    s_low, r_low = score_phonetic("mi luz", low)
    s_high, r_high = score_phonetic("mi luz", high)
    assert s_high < s_low
    assert not r_low and any(r.startswith("high_closed_vowel:") for r in r_high)


def test_rank_relaxed_budget_fallback():
    spec = PhraseSpec(notes([0.5] * 5), "es", budget=5)
    res = rank(["quiero ver"], spec)                     # 3 syllables: fails +-1, passes +-2
    assert res["strict_empty"] is True
    assert res["relaxed"] is True
    assert res["selected"] is not None and res["selected"]["text"] == "quiero ver"
