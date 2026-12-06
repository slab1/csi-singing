"""Unit tests for Module 2 transcription/alignment, Module 3 F0 wrapper,
Module 4 REFFLY critique loop, and Module 6/7 post-render pitch evaluation."""
from __future__ import annotations

import importlib.util
import sys
import pytest

from csi.transcription import _from_whisper_payload, align_phrases_with_words


def test_whisper_payload_and_phrase_alignment():
    raw = {
        "language": "en",
        "segments": [
            {
                "text": "Hold on tight",
                "words": [
                    {"word": "Hold", "start": 0.10, "end": 0.45, "score": 0.92},
                    {"word": "on", "start": 0.50, "end": 0.75, "score": 0.88},
                    {"word": "tight", "start": 0.80, "end": 1.25, "score": 0.96},
                ],
            }
        ],
    }
    transcript, segments, method = _from_whisper_payload(
        raw, language="en", provenance_id="p1", method="whisperx"
    )
    assert method == "whisperx"
    assert transcript["language"] == "en"
    assert transcript["text"] == "Hold on tight"
    assert transcript["verified"] is False
    assert abs(transcript["asr_confidence"] - 0.92) < 1e-3
    assert len(segments) == 3
    assert [s["segment_id"] for s in segments] == ["w0001", "w0002", "w0003"]

    manifest_items = [
        {
            "id": "p001",
            "lang": "es",
            "phrase_start_seconds": 0.0,
            "notes": [
                {"start": 0.1, "end": 0.45, "pitch_midi": 60},
                {"start": 0.5, "end": 0.75, "pitch_midi": 62},
                {"start": 0.8, "end": 1.25, "pitch_midi": 64},
            ],
        }
    ]
    align_phrases_with_words(manifest_items, segments, src_lang="en")
    assert manifest_items[0]["src"] == "Hold on tight"
    assert manifest_items[0]["src_lang"] == "en"
    assert abs(manifest_items[0]["source_conf"] - 0.92) < 1e-3


def test_extract_f0_yin_and_rmvpe_cmd(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    from _synth import synth
    from csi.audio import write_wav
    from csi.f0 import extract_f0

    x, _, _ = synth([(0.1, 0.6, 60), (0.6, 1.1, 64)])
    wav_path = tmp_path / "f0_test.wav"
    write_wav(str(wav_path), x, 16000)

    tr_yin, sr, name = extract_f0(wav_path, sr=16000, hop_s=0.01, tracker="yin")
    assert name == "yin"
    assert sr == 16000
    assert (tr_yin.f0 > 0).sum() > 20

    script = tmp_path / "fake_rmvpe.py"
    script.write_text(
        "import sys\n"
        "with open(sys.argv[1], 'w') as f:\n"
        "    f.write('time_s,f0_hz,confidence\\n0.00,261.63,0.95\\n0.01,261.63,0.95\\n')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CSI_RMVPE_CMD", f"{sys.executable} {script} {{out_csv}}")
    tr_rmvpe, _, name_rmvpe = extract_f0(wav_path, sr=16000, hop_s=0.01, tracker="auto")
    assert name_rmvpe == "rmvpe"
    assert len(tr_rmvpe.f0) == 2
    assert abs(tr_rmvpe.f0[0] - 261.63) < 0.05


def test_critique_and_revise_loop():
    pytest.importorskip("numpy")
    from csi.mlce import Note, PhraseSpec, critique_and_revise

    notes = [Note(0.0, 0.4, 0.9), Note(0.4, 0.8, 0.3), Note(0.8, 1.2, 0.8), Note(1.2, 1.6, 0.2)]
    spec = PhraseSpec(notes, "es", budget=4)

    calls = []

    def fake_llm(prompt: str) -> str:
        calls.append(prompt)
        return "Te quiero hoy"  # 4 syllables in Spanish, passes strict hard_filters

    # Initial candidate has 8 syllables -> violates budget, triggers REFFLY critique loop
    pool = critique_and_revise(
        ["Quiero decirte que te quiero mucho"],
        spec,
        fake_llm,
        src_text="I love you now",
        src_lang="en",
        max_rounds=2,
    )
    assert len(calls) == 1
    assert "Te quiero hoy" in pool
    assert "exceeds_budget" in calls[0] or "outside_budget" in calls[0]


def test_evaluate_render_pitch_and_stir(tmp_path):
    pytest.importorskip("numpy")
    from csi.mlce import Note
    from csi.phonetics import text_to_phonetic_sequence
    from csi.stir import build_stir_document, validate_stir_document
    from csi.synthesis import SineFormantDevSynthesizer, build_alignment, evaluate_render_pitch, to_stir_render

    notes = [
        Note(0.0, 0.45, 0.9, 60.0),
        Note(0.45, 0.9, 0.4, 62.0),
        Note(0.9, 1.35, 0.8, 64.0),
        Note(1.35, 1.8, 0.3, 67.0),
    ]
    note_ids = ["n0001", "n0002", "n0003", "n0004"]
    seq, roles = text_to_phonetic_sequence("Te quiero hoy", "es", sequence_id="seq001", candidate_id="c0001")
    aln = build_alignment(
        text="Te quiero hoy",
        lang="es",
        phonetic_sequence=seq,
        roles=roles,
        notes=notes,
        note_ids=note_ids,
        alignment_id="aln001",
    )
    wav_path = tmp_path / "render.wav"
    SineFormantDevSynthesizer().synthesize(
        text="Te quiero hoy",
        lang="es",
        phonetic_sequence=seq,
        alignment=aln,
        notes=notes,
        out_wav=wav_path,
    )
    eval_rec = evaluate_render_pitch(render_id="ren001", wav_path=wav_path, notes=notes, evaluation_id="er001")
    assert eval_rec["gate_decision"] == "pass"
    assert eval_rec["metrics"]["rpa"] >= 0.8
    assert eval_rec["metrics"]["f0_cents_median"] <= 50.0

    ren = to_stir_render(render_id="ren001", alignment_id="aln001", wav_path=wav_path, synthesizer="sine_formant_dev")
    doc = build_stir_document(
        [{"id": "p001", "lang": "es", "notes": [{"start": n.start, "end": n.end, "pitch_midi": n.pitch_midi} for n in notes]}],
        [{"id": "p001", "records": [{"text": "Te quiero hoy", "status": "selected", "reasons": [], "scores": {}}]}],
        phonetic_sequences=[seq],
        alignments=[aln],
        renders=[ren],
        transcript={"language": "en", "text": "I love you", "verified": False, "asr_confidence": 0.9, "provenance_id": "p1"},
        segments=[{"segment_id": "w0001", "level": "word", "text": "I", "ipa": None, "parent_id": None, "start_seconds": 0.0, "end_seconds": 0.4, "voiced": None, "boundary_uncertainty_seconds": 0.005, "confidence": 0.9, "provenance_id": "p1"}],
    )
    doc["evaluations"].append(eval_rec)
    if importlib.util.find_spec("jsonschema") is not None:
        validate_stir_document(doc)
