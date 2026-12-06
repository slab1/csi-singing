"""Module 6 — Melody-conditioned singing synthesis adapters and STIR Alignment builder.

Provides:
  - build_alignment(): maps a PhoneticSequence + MLCE Note assignment into STIR v0.1 Alignment
  - SoulXSingerAdapter: score-conditioned external CLI/HTTP runner hook
  - YingMusicSingerAdapter: annotation-free melody-conditioned fallback hook
  - SineFormantMockSynthesizer: deterministic numpy/scipy audio synthesizer for offline CI/dev smoke tests
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Protocol

import numpy as np

from csi.audio import write_wav
from csi.mlce import Note, assign_notes
from csi.syllables import analyze


class SynthesizerBackend(Protocol):
    name: str

    def synthesize(
        self,
        *,
        text: str,
        lang: str,
        phonetic_sequence: dict,
        alignment: dict,
        notes: list[Note],
        out_wav: Path,
        seed: int = 0,
        voice_ref: str = "default",
        sr: int = 16000,
    ) -> Path:
        ...


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_alignment(
    *,
    text: str,
    lang: str,
    phonetic_sequence: dict,
    roles: list[str],
    notes: list[Note],
    note_ids: list[str],
    alignment_id: str = "aln1",
    provenance_id: str = "p1",
    phrase_offset_s: float = 0.0,
    method: str = "mlce_dp_monotone",
) -> dict:
    """Create a STIR v0.1 Alignment linking phonemes to note_ids."""
    sylls = [s for w in analyze(text, lang) for s in w]
    assign = assign_notes(len(sylls), notes, syllables=sylls)
    violations: list[str] = []
    if assign is None:
        violations.append("more_syllables_than_notes")
        assign = [[min(i, len(notes) - 1)] for i in range(len(sylls))] if notes else [[] for _ in sylls]

    links: list[dict] = []
    for ph_idx, (ph, role) in enumerate(zip(phonetic_sequence["phonemes"], roles)):
        s_idx = int(ph.get("syllable_index", 0))
        n_idxs = assign[s_idx] if s_idx < len(assign) else []
        mapped_note_ids = [note_ids[k] for k in n_idxs if k < len(note_ids)]
        if n_idxs:
            t_start = phrase_offset_s + notes[n_idxs[0]].start
            t_end = phrase_offset_s + notes[n_idxs[-1]].end
        else:
            t_start, t_end = phrase_offset_s, phrase_offset_s

        links.append({
            "phoneme_index": ph_idx,
            "syllable_index": s_idx,
            "note_ids": mapped_note_ids if role != "coda" or mapped_note_ids else [],
            "role": role if role in ("onset", "nucleus", "coda", "sustain") else "nucleus",
            "start_seconds": round(max(0.0, t_start), 4),
            "end_seconds": round(max(0.0, t_end), 4),
            "precedes_note_onset": (role == "onset"),
            "uncertain": False,
            "confidence": 1.0 if not violations else 0.5,
        })

    return {
        "alignment_id": alignment_id,
        "sequence_id": phonetic_sequence["sequence_id"],
        "method": method,
        "links": links,
        "valid": not violations,
        "violations": violations,
        "provenance_id": provenance_id,
    }


class SoulXSingerAdapter:
    """External score-conditioned SoulX-Singer CLI adapter.

    Requires CSI_SOULX_CMD (e.g. 'python /opt/SoulX-Singer/infer.py --score {score_json} --out {out_wav} --seed {seed}').
    """

    name = "soulx-singer"

    def __init__(self, cmd_template: str | None = None):
        self.cmd_template = cmd_template or os.environ.get("CSI_SOULX_CMD")

    def synthesize(self, *, text: str, lang: str, phonetic_sequence: dict, alignment: dict,
                   notes: list[Note], out_wav: Path, seed: int = 0, voice_ref: str = "default",
                   sr: int = 16000) -> Path:
        if not self.cmd_template:
            raise RuntimeError("CSI_SOULX_CMD is not configured for SoulX-Singer synthesis.")
        score_json = out_wav.with_suffix(".score.json")
        import json
        score_json.write_text(json.dumps({
            "text": text, "lang": lang, "voice_ref": voice_ref, "seed": seed,
            "phonetic_sequence": phonetic_sequence, "alignment": alignment,
            "notes": [{"start": n.start, "end": n.end, "pitch_midi": n.pitch_midi or 60.0} for n in notes],
        }, ensure_ascii=False, indent=2))
        cmd = self.cmd_template.format(score_json=str(score_json), out_wav=str(out_wav), seed=seed, voice_ref=voice_ref)
        subprocess.run(cmd, shell=True, check=True)
        return out_wav


class YingMusicSingerAdapter:
    """External melody-conditioned YingMusic-Singer fallback CLI adapter.

    Requires CSI_YINGMUSIC_CMD.
    """

    name = "yingmusic-singer"

    def __init__(self, cmd_template: str | None = None):
        self.cmd_template = cmd_template or os.environ.get("CSI_YINGMUSIC_CMD")

    def synthesize(self, *, text: str, lang: str, phonetic_sequence: dict, alignment: dict,
                   notes: list[Note], out_wav: Path, seed: int = 0, voice_ref: str = "default",
                   sr: int = 16000) -> Path:
        if not self.cmd_template:
            raise RuntimeError("CSI_YINGMUSIC_CMD is not configured for YingMusic-Singer synthesis.")
        spec_json = out_wav.with_suffix(".ying.json")
        import json
        spec_json.write_text(json.dumps({
            "text": text, "lang": lang, "voice_ref": voice_ref, "seed": seed,
            "notes": [{"start": n.start, "end": n.end, "pitch_midi": n.pitch_midi or 60.0} for n in notes],
        }, ensure_ascii=False, indent=2))
        cmd = self.cmd_template.format(spec_json=str(spec_json), out_wav=str(out_wav), seed=seed, voice_ref=voice_ref)
        subprocess.run(cmd, shell=True, check=True)
        return out_wav


class SineFormantDevSynthesizer:
    """Deterministic numpy/scipy harmonic vocal-contour synthesizer for offline dev/CI verification.

    Produces pitched harmonic tones following the Note sequence (not neural singing).
    """

    name = "sine_formant_dev"

    def synthesize(self, *, text: str, lang: str, phonetic_sequence: dict, alignment: dict,
                   notes: list[Note], out_wav: Path, seed: int = 0, voice_ref: str = "dev_sine",
                   sr: int = 16000) -> Path:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        total_s = max((n.end for n in notes), default=0.5)
        n_samp = max(1, int(round(total_s * sr)))
        y = np.zeros(n_samp, dtype=np.float32)

        for n in notes:
            i0 = max(0, int(round(n.start * sr)))
            i1 = min(n_samp, int(round(n.end * sr)))
            if i1 <= i0:
                continue
            midi = 60.0 if n.pitch_midi is None else float(n.pitch_midi)
            f0 = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
            t = np.arange(i1 - i0, dtype=np.float32) / sr
            sig = 0.35 * np.sin(2 * np.pi * f0 * t) + 0.15 * np.sin(2 * np.pi * 2 * f0 * t)
            fade = min(int(0.01 * sr), len(sig) // 4)
            if fade > 0:
                env = np.ones_like(sig)
                env[:fade] = np.linspace(0.0, 1.0, fade)
                env[-fade:] = np.linspace(1.0, 0.0, fade)
                sig *= env
            y[i0:i1] += sig

        write_wav(str(out_wav), y, sr)
        return out_wav


def get_synthesizer(kind: str = "auto") -> SynthesizerBackend:
    if kind == "soulx":
        return SoulXSingerAdapter()
    if kind == "yingmusic":
        return YingMusicSingerAdapter()
    if kind == "dev":
        return SineFormantDevSynthesizer()
    if os.environ.get("CSI_SOULX_CMD"):
        return SoulXSingerAdapter()
    if os.environ.get("CSI_YINGMUSIC_CMD"):
        return YingMusicSingerAdapter()
    return SineFormantDevSynthesizer()


def to_stir_render(
    *,
    render_id: str,
    alignment_id: str,
    wav_path: Path,
    synthesizer: str,
    seed: int = 0,
    voice_ref: str = "default",
    provenance_id: str = "p1",
) -> dict:
    return {
        "render_id": render_id,
        "alignment_id": alignment_id,
        "uri": str(wav_path),
        "sha256": _sha256_file(wav_path),
        "synthesizer": synthesizer,
        "voice_ref": voice_ref,
        "seed": int(seed),
        "provenance_id": provenance_id,
    }


def evaluate_render_pitch(
    *,
    render_id: str,
    wav_path: Path,
    notes: list[Note],
    evaluation_id: str = "er1",
    provenance_id: str = "p1",
    max_median_cents: float = 50.0,
    min_rpa: float = 0.80,
    tracker: str = "auto",
) -> dict:
    """Objective scoreboard check on a synthesized vocal WAV against target Note pitches."""
    from csi.f0 import extract_f0
    from csi.metrics import f0_metrics

    tr, _sr, _tname = extract_f0(wav_path, sr=16000, hop_s=0.01, tracker=tracker)
    ref_hz = np.zeros_like(tr.times)
    for n in notes:
        midi = 60.0 if n.pitch_midi is None else float(n.pitch_midi)
        f0 = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
        mask = (tr.times >= n.start) & (tr.times <= n.end)
        ref_hz[mask] = f0

    m = f0_metrics(ref_hz, tr.f0)
    both = (ref_hz > 0) & (tr.f0 > 0)
    if both.sum() > 0:
        cents = 1200.0 * np.log2(tr.f0[both] / ref_hz[both])
        f0_rmse_cents = float(np.sqrt(np.mean(cents ** 2)))
    else:
        f0_rmse_cents = float("nan")

    med = m["median_abs_cents"]
    passed = (
        not np.isnan(med)
        and med <= max_median_cents
        and m["rpa"] >= min_rpa
    )
    metrics_out = {
        "rpa": round(float(m["rpa"]), 4),
        "rca": round(float(m["rca"]), 4),
        "octave_error_rate": round(float(m["octave_error_rate"]), 4),
        "voicing_recall": round(float(m["voicing_recall"]), 4),
    }
    if not np.isnan(med):
        metrics_out["f0_cents_median"] = round(float(med), 3)
    if not np.isnan(f0_rmse_cents):
        metrics_out["f0_rmse_cents"] = round(f0_rmse_cents, 3)

    return {
        "evaluation_id": evaluation_id,
        "target_id": render_id,
        "kind": "automatic",
        "metrics": metrics_out,
        "failure_modes": [] if passed else ["off_melody"],
        "gate_decision": "pass" if passed else "fail",
        "provenance_id": provenance_id,
    }
