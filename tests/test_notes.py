import json
from pathlib import Path
import numpy as np
import pytest
from _synth import synth, add_noise
from csi.f0 import yin_f0, F0Track
from csi.notes import (segment_notes, to_stir_notes, split_phrases, manifest_items, provenance, hz_to_midi)

SR = 16000
TRUTH = [(0.2, 0.8, 60), (0.8, 1.4, 64), (1.4, 2.0, 67), (2.9, 3.5, 72), (3.5, 4.1, 55)]


def notes_of(x, **kw):
    return segment_notes(yin_f0(x, SR), **kw)


def test_hz_to_midi():
    assert hz_to_midi(440.0) == pytest.approx(69.0) and hz_to_midi(261.6256) == pytest.approx(60.0, abs=1e-3)


def test_segments_match_truth_without_vibrato():
    x, _, _ = synth(TRUTH)
    ns = notes_of(x)
    assert len(ns) == len(TRUTH)
    for n, (s, e, m) in zip(ns, TRUTH):
        assert abs(n["start"] - s) < 0.03 and abs(n["end"] - e) < 0.03 and abs(n["midi"] - m) < 0.1
        assert n["vibrato"] == {"detected": False}


def test_vibrato_does_not_split_notes_and_is_measured():
    x, _, _ = synth(TRUTH, vibrato=(6, 0.5))
    ns = notes_of(x)
    assert len(ns) == len(TRUTH)
    for n in ns:
        v = n["vibrato"]
        assert v["detected"] and abs(v["rate_hz"] - 6) < 0.5 and abs(v["depth_semitones"] - 0.5) < 0.1


def test_noise_robustness_at_10db():
    x, _, _ = synth(TRUTH)
    ns = notes_of(add_noise(x, 10))
    assert [round(n["midi"]) for n in ns] == [m for _, _, m in TRUTH]


def test_short_blips_are_dropped():
    x, _, _ = synth([(0.2, 0.8, 60), (0.8, 0.84, 70), (0.84, 1.4, 60)])
    ns = notes_of(x)
    assert len(ns) == 1 and abs(ns[0]["midi"] - 60) < 0.1            # a 40 ms excursion is not a note


def test_known_limit_repeated_pitch_without_rest_merges():
    """Pitch alone cannot see a re-articulation of the same note; onsets must come from the audio or
    the alignment step. This test pins the behaviour so a change is noticed."""
    x, _, _ = synth([(0.2, 0.8, 64), (0.8, 1.4, 64)])
    assert len(notes_of(x)) == 1


def test_all_unvoiced_gives_no_notes():
    assert segment_notes(F0Track(np.arange(100) * 0.01, np.zeros(100), np.zeros(100))) == []


def test_stir_notes_validate_against_schema():
    jsonschema = pytest.importorskip("jsonschema")
    x, _, _ = synth(TRUTH, vibrato=(6, 0.5))
    ns = notes_of(x)
    schema = json.loads((Path(__file__).resolve().parent.parent / "schemas" / "stir_v0.1.schema.json").read_text())
    prov = provenance({"jump_cents": 80}, input_sha256="a" * 64)
    inst = {"stir_version": "0.1.0",
            "song": {"song_id": "s", "source_language": "en",
                     "rights": {"status": "owned", "licensor": "me", "permitted_uses": ["research"]}},
            "stems": [{"stem_id": "stem1", "kind": "lead_vocal", "uri": "v.wav", "sha256": "b" * 64}],
            "notes": to_stir_notes(ns), "provenance": [prov]}
    jsonschema.Draft202012Validator(schema).validate(inst)
    assert inst["notes"][0]["note_id"] == "n001" and inst["notes"][0]["vibrato"]["detected"] is True
    plain = to_stir_notes(notes_of(synth(TRUTH)[0]))
    assert plain[0]["vibrato"] == {"detected": False}               # no null rate/depth fields


def test_split_phrases_and_manifest_items():
    ns = [{"start": 0.0, "end": 0.5, "midi": 60, "confidence": 1, "vibrato": {"detected": False}},
          {"start": 0.5, "end": 1.0, "midi": 62, "confidence": 1, "vibrato": {"detected": False}},
          {"start": 2.5, "end": 3.0, "midi": 64, "confidence": 1, "vibrato": {"detected": False}}]
    assert [len(p) for p in split_phrases(ns, 0.6)] == [2, 1]
    items = manifest_items(ns, tempo_bpm=120, downbeat_s=0.0, phrase_gap_s=0.6, lang="es")
    assert [i["id"] for i in items] == ["p001", "p002"] and items[1]["phrase_start_seconds"] == 2.5
    assert items[1]["notes"][0]["start"] == 0.0                       # relative to the phrase
    # 120 bpm: beat = 0.5 s; t=0 is a downbeat (1.0), t=0.5 is beat 2 of 4 (0.5), t=2.5 is beat 6 -> beat 2 (0.5)
    assert items[0]["notes"][0]["beat_weight"] == 1.0 and items[0]["notes"][1]["beat_weight"] == 0.5
    assert manifest_items(ns, tempo_bpm=None)[0]["notes"][0]["beat_weight"] == 0.5


def test_manifest_items_feed_the_runner(tmp_path):
    import csi.cli.run_manifest as rm
    x, _, _ = synth([(0.2, 0.6, 60), (0.6, 1.0, 62), (1.0, 1.4, 64), (1.4, 1.8, 65), (1.8, 2.2, 67), (2.2, 2.6, 69)])
    items = manifest_items(notes_of(x), tempo_bpm=100, lang="es")
    assert len(items) == 1 and len(items[0]["notes"]) == 6
    items[0]["candidates"] = ["Nunca te dejaré", "Te quiero mucho"]
    m = tmp_path / "m.json"; m.write_text(json.dumps(items))
    assert rm.main([str(m), "--out", str(tmp_path / "o.json")]) == 0
    assert json.load(open(tmp_path / "o.json"))[0]["selected"] is not None
