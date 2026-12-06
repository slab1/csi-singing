"""Assemble and validate STIR v0.1 JSON documents from manifest items and MLCE run results."""
from __future__ import annotations
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from csi import __version__

_ID_RE = re.compile(r"^[a-z]+[0-9]+$")
_DIMS = ("semantic", "singability", "phonetic", "prosody", "naturalness")


def _stir_id(prefix: str, raw_id: str | None, fallback_idx: int) -> str:
    if raw_id and _ID_RE.match(raw_id):
        return raw_id
    digits = "".join(ch for ch in (raw_id or "") if ch.isdigit())
    return f"{prefix}{int(digits) if digits else fallback_idx:03d}"


def build_stir_document(
    manifest_items: list[dict],
    run_results: list[dict],
    song_id: str = "song1",
    source_language: str | None = None,
    rights: dict | None = None,
    stems: list[dict] | None = None,
    generator: str = "B3",
    provenance_component: str = "csi.mlce",
    phonetic_sequences: list[dict] | None = None,
    alignments: list[dict] | None = None,
    renders: list[dict] | None = None,
    transcript: dict | None = None,
    segments: list[dict] | None = None,
) -> dict:
    """Convert manifest items + csi-run results into a STIR v0.1-compliant document."""
    by_id = {r["id"]: r for r in run_results}
    src_lang = source_language or next((it.get("src_lang") for it in manifest_items if it.get("src_lang")), "und")
    cfg_hash = hashlib.sha256(
        json.dumps({"items": len(manifest_items), "generator": generator}, sort_keys=True).encode()
    ).hexdigest()
    prov_id = "p1"
    provenance = [{
        "provenance_id": prov_id,
        "component": provenance_component,
        "version": __version__,
        "config_hash": cfg_hash,
        "seed": None,
        "input_hashes": [hashlib.sha256(json.dumps(manifest_items, sort_keys=True).encode()).hexdigest()],
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }]

    notes_out = []
    phrases_out = []
    candidates_out = []
    evaluations_out = []

    note_counter = 1
    cand_counter = 1
    eval_counter = 1
    used_phrase_ids: set[str] = set()

    for p_idx, it in enumerate(manifest_items, 1):
        pid = _stir_id("p", it.get("id"), p_idx)
        while pid in used_phrase_ids:
            p_idx += 1
            pid = f"p{p_idx:03d}"
        used_phrase_ids.add(pid)

        phrase_offset = float(it.get("phrase_start_seconds", 0.0))
        phrase_note_ids = []
        raw_notes = it.get("notes")
        if raw_notes is None:
            t = 0.0
            raw_notes = []
            pitches = it.get("pitches") or []
            for idx_d, d in enumerate(it.get("durs", [])):
                nd = {"start": t, "end": t + float(d)}
                if idx_d < len(pitches) and pitches[idx_d] is not None:
                    nd["pitch_midi"] = pitches[idx_d]
                raw_notes.append(nd)
                t += float(d)

        conf = min(1.0, max(0.0, float(it.get("source_conf", 1.0))))
        for n in raw_notes:
            nid = f"n{note_counter:04d}"
            note_counter += 1
            phrase_note_ids.append(nid)
            pitch = float(n.get("pitch_midi", 60.0))
            pitch = min(127.0, max(0.0, pitch))
            notes_out.append({
                "note_id": nid,
                "start_seconds": round(phrase_offset + float(n["start"]), 4),
                "end_seconds": round(phrase_offset + float(n["end"]), 4),
                "pitch_midi": round(pitch, 3),
                "voiced": True,
                "confidence": round(conf, 4),
                "vibrato": {"detected": False},
                "provenance_id": prov_id,
            })

        if phrase_note_ids:
            phrases_out.append({
                "phrase_id": pid,
                "note_ids": phrase_note_ids,
                "start_seconds": notes_out[-len(phrase_note_ids)]["start_seconds"],
                "end_seconds": notes_out[-1]["end_seconds"],
            })

        res = by_id.get(it.get("id"))
        if not res:
            continue
        for rec in res.get("records", []):
            cid = f"c{cand_counter:04d}"
            cand_counter += 1
            cand_entry = {
                "candidate_id": cid,
                "phrase_id": pid,
                "language": it.get("lang", "und"),
                "text": rec["text"],
                "generator": generator,
                "status": rec["status"],
                "provenance_id": prov_id,
            }
            if rec.get("reasons"):
                cand_entry["rejection_reasons"] = list(rec["reasons"])
            if rec.get("scores"):
                cand_entry["scores"] = {
                    d: (None if rec["scores"].get(d) is None else float(rec["scores"][d]))
                    for d in _DIMS
                }
            candidates_out.append(cand_entry)

            if rec.get("total") is not None:
                eid = f"e{eval_counter:04d}"
                eval_counter += 1
                decision = "escalate" if rec["status"] == "escalated" else ("pass" if rec["status"] == "selected" else None)
                evaluations_out.append({
                    "evaluation_id": eid,
                    "target_id": cid,
                    "kind": "automatic",
                    "metrics": {"mlce_total": float(rec["total"])},
                    "gate_decision": decision,
                    "provenance_id": prov_id,
                })

    doc = {
        "stir_version": "0.1.0",
        "song": {
            "song_id": song_id,
            "source_language": src_lang,
            "rights": rights or {
                "status": "unverified",
                "licensor": "",
                "permitted_uses": ["research"],
            },
        },
        "stems": stems or [],
        "notes": notes_out,
        "phrases": phrases_out,
        "translation_candidates": candidates_out,
        "evaluations": evaluations_out,
        "provenance": provenance,
    }
    if phonetic_sequences is not None:
        doc["phonetic_sequences"] = phonetic_sequences
    if alignments is not None:
        doc["alignments"] = alignments
    if renders is not None:
        doc["renders"] = renders
    if transcript is not None:
        doc["transcript"] = transcript
    if segments is not None:
        doc["segments"] = segments
    return doc


def validate_stir_document(doc: dict, schema_path: Path | None = None) -> None:
    """Validate `doc` against schemas/stir_v0.1.schema.json (requires jsonschema)."""
    import jsonschema
    path = schema_path or (Path(__file__).resolve().parent.parent.parent / "schemas" / "stir_v0.1.schema.json")
    schema = json.loads(path.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(doc)
