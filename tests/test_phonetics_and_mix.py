import json
from pathlib import Path
import numpy as np
import pytest

from csi.audio import load_wav, write_wav
from csi.mlce import Note
from csi.mixing import mix_vocals_and_instrumental, pause_aware_time_fit, rms
from csi.phonetics import text_to_phonetic_sequence
from csi.stir import build_stir_document, validate_stir_document
from csi.syllables import EnglishLexicon
from csi.synthesis import SineFormantDevSynthesizer, build_alignment, to_stir_render


def test_es_and_en_phonetic_sequences(tmp_path):
    seq_es, roles_es = text_to_phonetic_sequence("mi corazón", "es", sequence_id="seq1", candidate_id="c0001")
    assert seq_es["language"] == "es"
    assert len(seq_es["phonemes"]) == len(roles_es)
    assert any(p["stress"] == "primary" for p in seq_es["phonemes"])

    cmu = tmp_path / "cmu.dict"
    cmu.write_text("LOVE  L AH1 V\nYOU  Y UW1\n", encoding="latin-1")
    lex = EnglishLexicon.from_cmudict_file(cmu)
    seq_en, _ = text_to_phonetic_sequence(
        "love you", "en", sequence_id="seq2", candidate_id="c0002",
        lexicon=lex, supported_inventory={"l", "ʌ", "v", "j"},
    )
    assert seq_en["g2p_tool"] == "csi.phonetics.arpabet_ipa"
    assert any(p["ipa"] == "u" and p["mapped_ipa"] is not None for p in seq_en["phonemes"])


def test_alignment_synthesis_mixing_and_stir_schema(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    notes = [Note(0.0, 0.4, 1.0, 60.0), Note(0.4, 0.8, 0.5, 64.0)]
    seq, roles = text_to_phonetic_sequence("hola", "es", sequence_id="seq001", candidate_id="c0001")
    aln = build_alignment(
        text="hola", lang="es", phonetic_sequence=seq, roles=roles,
        notes=notes, note_ids=["n0001", "n0002"], alignment_id="aln001",
    )
    assert aln["valid"] is True and len(aln["links"]) == len(seq["phonemes"])

    vocal_wav = tmp_path / "vocal.wav"
    SineFormantDevSynthesizer().synthesize(
        text="hola", lang="es", phonetic_sequence=seq, alignment=aln,
        notes=notes, out_wav=vocal_wav, sr=16000,
    )
    assert vocal_wav.exists()

    inst_wav = tmp_path / "inst.wav"
    t = np.arange(16000, dtype=np.float32) / 16000.0
    write_wav(str(inst_wav), 0.1 * np.sin(2 * np.pi * 110.0 * t), 16000)

    mix_wav = tmp_path / "mix.wav"
    mix_vocals_and_instrumental(vocal_wav, inst_wav, mix_wav, sr=16000)
    mixed, sr = load_wav(str(mix_wav), 16000)
    assert len(mixed) == 16000 and rms(mixed) > 0.01

    ren = to_stir_render(render_id="ren001", alignment_id="aln001", wav_path=mix_wav, synthesizer="sine_formant_dev")
    manifest = [{"id": "p001", "lang": "es", "src_lang": "en", "durs": [0.4, 0.4], "pitches": [60.0, 64.0], "candidates": ["hola"]}]
    res = [{"id": "p001", "records": [{"text": "hola", "status": "selected", "reasons": [], "scores": {"singability": 1.0}, "total": 1.0}]}]
    doc = build_stir_document(
        manifest, res,
        phonetic_sequences=[seq], alignments=[aln], renders=[ren],
    )
    validate_stir_document(doc)


def test_pause_aware_time_fit_preserves_silence():
    sr = 1000
    sig = np.concatenate([np.ones(200, dtype=np.float32) * 0.5, np.zeros(300, dtype=np.float32), np.ones(200, dtype=np.float32) * 0.5])
    out = pause_aware_time_fit(sig, sr, target_samples=900, min_silence_s=0.1)
    assert len(out) == 900
    assert np.allclose(out[300:600], 0.0, atol=1e-4)
