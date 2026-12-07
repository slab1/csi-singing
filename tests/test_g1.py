import json
import numpy as np
from csi import g1
from csi.audio import write_wav
from csi.phase0 import gate_g1, THRESHOLDS
from _synth import synth as tones

NOTES = [{"start_seconds": 0.0, "end_seconds": 0.5, "pitch_midi": 60}, {"start_seconds": 0.5, "end_seconds": 1.0, "pitch_midi": 64}]


def good(text, notes, path):
    x, *_ = tones([(n["start_seconds"], n["end_seconds"], n["pitch_midi"]) for n in notes])
    write_wav(path, x, 16000)


def flat(text, notes, path):  # wrong pitch: a fifth too high
    x, *_ = tones([(n["start_seconds"], n["end_seconds"], n["pitch_midi"] + 7) for n in notes])
    write_wav(path, x, 16000)


def boom(text, notes, path):
    raise RuntimeError("model crashed")


def asr(path):  # fake: perfect for "good", garbled for others
    return "la luna" if "good" in path else "la lana"


def test_run_scores_and_failures(tmp_path):
    ref = tmp_path / "ref.wav"; good("", NOTES, str(ref))
    items = [{"clip_id": "c1", "text": "la luna", "notes": NOTES, "ref_wav": str(ref)}]
    rows = g1.run(items, {"good": good, "flat": flat, "boom": boom}, lambda p: "la luna" if ("good" in p or "ref" in p) else "la lana", tmp_path)
    by = {r["arm"]: r for r in rows}
    assert by["REF"]["cer"] == 0 and by["REF"]["f0_cents"] == ""
    assert by["good"]["cer"] == 0 and by["good"]["f0_cents"] < 50
    assert by["flat"]["cer"] > 0 and 600 < by["flat"]["f0_cents"] < 800
    assert by["boom"]["error"].startswith("synth") and by["boom"]["cer"] == ""


def test_cli_and_gate(tmp_path):
    plug = tmp_path / "plug.py"
    plug.write_text("import sys; sys.path.insert(0, %r)\nfrom test_g1 import good, asr\ndef a(p):\n    return 'la luna'\n" % str(__import__('pathlib').Path(__file__).parent))
    ref = tmp_path / "ref.wav"; good("", NOTES, str(ref))
    items = tmp_path / "items.json"
    items.write_text(json.dumps([{"clip_id": f"c{i}", "text": "la luna", "notes": NOTES, "ref_wav": str(ref)} for i in range(3)]))
    out = tmp_path / "clips.csv"
    assert g1.main([str(items), "--synth", f"S1={plug}:good", "--asr", f"{plug}:a", "--out-dir", str(tmp_path / "w"), "--out", str(out)]) == 0
    rep = gate_g1(str(out), THRESHOLDS["g1"])
    assert rep["arms"]["S1"]["criteria"]["cer_over_ref"]["status"] == "pass"
    assert rep["arms"]["S1"]["criteria"]["median_f0_error_cents"]["status"] == "pass"
    assert rep["arms"]["S1"]["criteria"]["mean_intelligibility"]["status"] == "missing"  # needs human ratings


def test_cli_errors(tmp_path, capsys):
    items = tmp_path / "i.json"; items.write_text("[]")
    assert g1.main([str(items), "--asr", "x:y", "--out-dir", str(tmp_path), "--out", str(tmp_path / "o.csv")]) == 1
    assert g1.main([str(items), "--synth", "REF=a:b", "--asr", "x:y", "--out-dir", str(tmp_path), "--out", "o"]) == 1


def test_faster_whisper_asr_uses_env_and_caches(monkeypatch, tmp_path):
    import sys, types
    calls = []

    class Seg:
        def __init__(self, t): self.text = t

    class FakeModel:
        def __init__(self, name, device, compute_type): calls.append((name, device, compute_type))
        def transcribe(self, path, language=None, beam_size=5): return [Seg(" la"), Seg("luna ")], None

    mod = types.ModuleType("faster_whisper"); mod.WhisperModel = FakeModel
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    monkeypatch.setattr(g1, "_WHISPER", {})
    monkeypatch.setenv("CSI_WHISPER_MODEL", "/models/small"); monkeypatch.setenv("CSI_ASR_LANG", "es")
    assert g1.faster_whisper_asr("x.wav") == "la luna"
    g1.faster_whisper_asr("y.wav")
    assert calls == [("/models/small", "cpu", "int8")]  # model loaded once


def test_faster_whisper_asr_missing_package_message(monkeypatch):
    import sys, pytest
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(ImportError, match="pip install faster-whisper"):
        g1.faster_whisper_asr("x.wav")

def test_render_intelligibility_injectable_and_none_when_no_asr(tmp_path):
    w = tmp_path / "a.wav"; good("", NOTES, str(w))
    ok = g1.render_intelligibility(w, "la luna", "es", transcribe=lambda p, language=None: ({"text": "la lana"}, [], "fake"))
    assert ok["asr_method"] == "fake" and 0 < ok["cer"] < 0.5 and ok["heard"] == "la lana"
    assert g1.render_intelligibility(w, "la luna", "es", transcribe=lambda p, language=None: (None, [], "none")) is None
