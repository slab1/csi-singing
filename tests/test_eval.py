import numpy as np
import pytest
from csi.metrics import *
from csi.bradley_terry import rank_systems, fit_lambdas
from csi import baselines as bl


def test_f0_perfect_and_octave():
    ref = np.full(100, 220.0)
    m = f0_metrics(ref, ref)
    assert m["rpa"] == 1.0 and m["octave_error_rate"] == 0.0
    est = ref.copy(); est[:20] *= 2          # 20 octave errors
    m = f0_metrics(ref, est)
    assert m["rpa"] == pytest.approx(0.8) and m["rca"] == 1.0
    assert m["octave_error_rate"] == pytest.approx(0.2)


def test_f0_voicing():
    ref = np.r_[np.full(50, 200.0), np.zeros(50)]
    est = np.r_[np.full(25, 200.0), np.zeros(25), np.full(25, 200.0), np.zeros(25)]
    m = f0_metrics(ref, est)
    assert m["voicing_recall"] == pytest.approx(0.5)
    assert m["voicing_false_alarm"] == pytest.approx(0.5)


def test_onset_f1():
    r = onset_f1([1.0, 2.0, 3.0], [1.02, 2.2, 3.01])
    assert r["recall"] == pytest.approx(2 / 3) and r["precision"] == pytest.approx(2 / 3)
    assert onset_f1([], [])["f1"] == 0.0


def test_wer_cer():
    assert wer("hola mundo", "hola mundo") == 0
    assert wer("hola mundo", "hola") == 0.5
    assert cer("abc", "abd") == pytest.approx(1 / 3)
    assert wer("¡Hola, Mundo!", "hola mundo") == 0   # punctuation/case normalized


def test_alignment_stats():
    s = boundary_error_stats([1, 2, 3, 4], [1.01, 2.02, 3.3, 4.0])
    assert s["median"] == pytest.approx(0.015)
    c = confidence_informativeness([0.01, 0.3], [0.9, 0.2])
    assert c["bad_caught"] == 1.0


def test_krippendorff():
    perfect = [[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]]
    assert krippendorff_alpha_interval(perfect) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    noise = rng.integers(1, 6, (3, 200)).astype(float)
    assert abs(krippendorff_alpha_interval(noise)) < 0.15
    miss = np.array([[1, 2, np.nan, 4], [1, 2, 3, 4]], float)
    assert krippendorff_alpha_interval(miss) == pytest.approx(1.0)


def test_bt_ranking():
    # system 2 > 1 > 0 > 3 in strength
    W = np.array([[0, 3, 2, 8], [7, 0, 3, 9], [8, 7, 0, 9], [2, 1, 1, 0]])
    p = rank_systems(W)
    assert p.sum() == pytest.approx(1.0)
    assert list(np.argsort(-p)) == [2, 0, 1, 3] or p[2] > p[1] > p[3]
    # consistency: higher win share -> higher strength
    assert p[2] > p[3]


def test_fit_lambdas_recovers_weights():
    rng = np.random.default_rng(1)
    true = np.array([2.0, 1.0, 0.0, 0.5, 0.0])
    X = rng.normal(size=(3000, 5))
    y = (rng.random(3000) < 1 / (1 + np.exp(-X @ true))).astype(float)
    r = fit_lambdas(X, y, n_boot=50)
    assert np.abs(r["weights_raw"] - true).max() < 0.25
    assert r["ci95_low"][0] < true[0] < r["ci95_high"][0]


def fake_llm(prompt):
    return "uno dos tres cuatro cinco seis"


def fake_syl(text, lang):
    return len(text.split())


def test_baselines_wiring():
    p = bl.Phrase("one two three", 4, 4, "en", "es")
    assert bl.b0(p, fake_llm, fake_syl) == "uno dos tres cuatro cinco seis"  # no truncation
    assert bl.b1(p, fake_llm)
    assert bl.b2(p, fake_llm, fake_syl)


def test_b0_picks_closest_syllable_count_without_truncating():
    outs = iter(["uno dos tres cuatro cinco seis", "uno dos tres cuatro", "uno dos"])
    llm = lambda prompt: next(outs)
    p = bl.Phrase("x", 4, 4, "en", "es")
    assert bl.b0(p, llm, fake_syl, k=3) == "uno dos tres cuatro"
