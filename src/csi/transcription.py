"""Module 2 — Vocal transcription and forced word-level alignment (WhisperX / faster-whisper).

Emits STIR v0.1 `Transcript` and word-level `Segment` records and maps word
boundaries onto segmented melody phrases (`manifest_items`) to populate source
text (`src`, `src_lang`) and alignment confidence (`source_conf`).
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path


def transcribe_and_align(
    audio_path: Path,
    *,
    language: str | None = None,
    provenance_id: str = "p1",
) -> tuple[dict | None, list[dict], str]:
    """Transcribe and align `audio_path` using WhisperX or faster-whisper (or CSI_WHISPERX_CMD).

    Returns (transcript_dict_or_none, word_segments_list, method_name).
    If no ASR backend is installed/configured, returns (None, [], "none").
    """
    cmd_tmpl = os.environ.get("CSI_WHISPERX_CMD")
    if cmd_tmpl:
        out_json = audio_path.with_suffix(".whisperx.json")
        cmd = cmd_tmpl.format(audio=str(audio_path), out_json=str(out_json), language=(language or ""))
        subprocess.run(cmd, shell=True, check=True)
        raw = json.loads(out_json.read_text(encoding="utf-8"))
        return _from_whisper_payload(raw, language=language, provenance_id=provenance_id, method="whisperx_cli")

    if importlib.util.find_spec("whisperx") is not None:
        import whisperx
        device = os.environ.get("CSI_DEVICE", "cpu")
        compute = "float16" if device.startswith("cuda") else "int8"
        model = whisperx.load_model("base", device, compute_type=compute, language=language)
        audio = whisperx.load_audio(str(audio_path))
        result = model.transcribe(audio, batch_size=8)
        det_lang = language or result.get("language", "und")
        model_a, metadata = whisperx.load_align_model(language_code=det_lang, device=device)
        aligned = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
        return _from_whisper_payload(
            {"language": det_lang, "segments": aligned.get("segments", [])},
            language=det_lang,
            provenance_id=provenance_id,
            method="whisperx",
        )

    if importlib.util.find_spec("faster_whisper") is not None:
        from faster_whisper import WhisperModel
        model = WhisperModel(os.environ.get("CSI_WHISPER_MODEL", "base"), device=os.environ.get("CSI_DEVICE", "cpu"))
        segs, info = model.transcribe(str(audio_path), language=language, word_timestamps=True)
        seg_list = []
        for s in segs:
            words = [
                {"word": w.word.strip(), "start": float(w.start), "end": float(w.end), "score": float(w.probability)}
                for w in (s.words or []) if w.word.strip()
            ]
            seg_list.append({"text": s.text.strip(), "words": words})
        det_lang = language or getattr(info, "language", "und")
        return _from_whisper_payload(
            {"language": det_lang, "segments": seg_list},
            language=det_lang,
            provenance_id=provenance_id,
            method="faster_whisper",
        )

    return None, [], "none"


def _from_whisper_payload(
    raw: dict,
    *,
    language: str | None,
    provenance_id: str,
    method: str,
) -> tuple[dict, list[dict], str]:
    det_lang = language or raw.get("language", "und")
    full_texts: list[str] = []
    segments_out: list[dict] = []
    confs: list[float] = []
    idx = 1

    for seg in raw.get("segments", []):
        txt = (seg.get("text") or "").strip()
        if txt:
            full_texts.append(txt)
        for w in seg.get("words", []):
            wtxt = (w.get("word") or w.get("text") or "").strip()
            if not wtxt or w.get("start") is None or w.get("end") is None:
                continue
            conf = float(w.get("score", w.get("confidence", 0.5)))
            conf = min(1.0, max(0.0, conf))
            confs.append(conf)
            segments_out.append({
                "segment_id": f"w{idx:04d}",
                "level": "word",
                "text": wtxt,
                "ipa": None,
                "parent_id": None,
                "start_seconds": round(max(0.0, float(w["start"])), 4),
                "end_seconds": round(max(0.0, float(w["end"])), 4),
                "voiced": None,
                "boundary_uncertainty_seconds": round(0.05 * (1.0 - conf), 4),
                "confidence": round(conf, 4),
                "provenance_id": provenance_id,
            })
            idx += 1

    transcript = {
        "language": det_lang,
        "text": " ".join(full_texts).strip(),
        "verified": False,
        "asr_confidence": round(sum(confs) / len(confs), 4) if confs else None,
        "provenance_id": provenance_id,
    }
    return transcript, segments_out, method


def align_phrases_with_words(
    manifest_items: list[dict],
    word_segments: list[dict],
    *,
    src_lang: str,
    tol_s: float = 0.15,
) -> None:
    """Populate `src`, `src_lang`, and `source_conf` on manifest_items using word segment timestamps."""
    if not word_segments:
        return
    for it in manifest_items:
        notes = it.get("notes") or []
        if not notes:
            continue
        t0 = float(it.get("phrase_start_seconds", 0.0))
        p_start = t0 + float(notes[0]["start"]) - tol_s
        p_end = t0 + float(notes[-1]["end"]) + tol_s
        matched = [
            w for w in word_segments
            if 0.5 * (w["start_seconds"] + w["end_seconds"]) >= p_start
            and 0.5 * (w["start_seconds"] + w["end_seconds"]) <= p_end
        ]
        if matched and not it.get("src"):
            it["src"] = " ".join(w["text"] for w in matched)
            it["src_lang"] = src_lang
            it["source_conf"] = round(sum(w["confidence"] for w in matched) / len(matched), 4)
