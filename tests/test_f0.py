import numpy as np
import pytest
from _synth import synth, truth_track, add_noise
from csi.audio import load_wav, write_wav, resample
from csi.f0 import yin_f0, F0Track, save_f0_csv, load_f0, resample_track
from csi.metrics import f0_metrics

NOTES = [(0.2, 0.8, 60), (0.8, 1.4, 64), (1.5, 2.2, 67), (2.4, 3.0, 72), (3.0, 3.6, 55)]
SR = 16000


def metrics(x, ref, **kw):
    tr = yin_f0(x, SR, **kw)
    n = min(len(ref), len(tr.f0))
    return f0_metrics(ref[:n], tr.f0[:n]), tr


def test_clean_tracking_is_accurate():
    x, f, a = synth(NOTES); _, ref = truth_track(f, a, SR)
    m, _ = metrics(x, ref)
    assert m["rpa"] > 0.98 and m["octave_error_rate"] == 0 and m["median_abs_cents"] < 5
    assert m["voicing_recall"] > 0.98


def test_vibrato_and_moderate_noise():
    x, f, a = synth(NOTES, vibrato=(6, 0.5)); _, ref = truth_track(f, a, SR)
    assert metrics(x, ref)[0]["rpa"] > 0.98
    assert metrics(add_noise(x, 10), ref)[0]["rpa"] > 0.95        # 10 dB SNR white noise


def test_silence_is_unvoiced():
    tr = yin_f0(np.zeros(SR), SR)
    assert not tr.voiced.any() and (tr.confidence == 0).all()
    tr = yin_f0(add_noise(np.zeros(SR, np.float32) + 1e-9, 0), SR)   # near-silent noise floor
    assert tr.voiced.mean() < 0.2


def test_csv_roundtrip_and_npy(tmp_path):
    x, f, a = synth(NOTES); tr = yin_f0(x, SR)
    p = tmp_path / "f0.csv"; save_f0_csv(tr, p)
    back = load_f0(p)
    assert np.allclose(back.times, tr.times, atol=1e-4) and np.allclose(back.f0, tr.f0, atol=1e-2)
    np.save(tmp_path / "f.npy", tr.f0)
    with pytest.raises(ValueError, match="hop_s"):
        load_f0(tmp_path / "f.npy")
    b2 = load_f0(tmp_path / "f.npy", hop_s=0.01)
    assert np.allclose(b2.f0, tr.f0) and abs(b2.hop - 0.01) < 1e-9


def test_csv_without_header_or_confidence(tmp_path):
    p = tmp_path / "f.csv"; p.write_text("0.00,0\n0.01,220.0\n0.02,221.5\n")
    t = load_f0(p)
    assert t.f0.tolist() == [0.0, 220.0, 221.5] and t.confidence.tolist() == [0.0, 1.0, 1.0]
    (tmp_path / "bad.csv").write_text("a,b\n")
    with pytest.raises(ValueError):
        load_f0(tmp_path / "bad.csv")


def test_resample_track_to_other_hop():
    t = F0Track(np.arange(0, 1, 0.02), np.full(50, 200.0), np.ones(50))
    r = resample_track(t, np.arange(0, 1.2, 0.01))
    assert (r.f0[:95] == 200.0).all() and (r.f0[-10:] == 0).all()      # beyond the end: unvoiced


def test_wav_roundtrip_stereo_and_resample(tmp_path):
    x, _, _ = synth(NOTES)
    write_wav(tmp_path / "a.wav", x, SR)
    y, sr = load_wav(tmp_path / "a.wav")
    assert sr == SR and len(y) == len(x) and np.abs(y - x).max() < 1e-3
    y8, sr8 = load_wav(tmp_path / "a.wav", target_sr=8000)
    assert sr8 == 8000 and abs(len(y8) - len(x) // 2) <= 1
    from scipy.io import wavfile
    wavfile.write(tmp_path / "st.wav", SR, np.stack([(x * 20000).astype(np.int16)] * 2, axis=1))
    z, _ = load_wav(tmp_path / "st.wav")
    assert z.ndim == 1 and np.abs(z - x * 20000 / 32768).max() < 1e-3
    tr = yin_f0(y8, sr8)                                  # still tracks after downsampling
    assert tr.voiced.sum() > 200
