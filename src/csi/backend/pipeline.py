"""End-to-end audio-to-STIR pipeline runner shared by FastAPI and Celery workers."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_demucs_separation(
    audio_path: Path,
    out_dir: Path,
    model: str = "htdemucs",
    allow_passthrough: bool = True,
) -> dict:
    """Separate `audio_path` into lead_vocal and instrumental stems using Demucs.

    If Demucs is not installed and `allow_passthrough` is True, treats the uploaded
    audio as a solo lead vocal stem (`separator="passthrough"`) without fabricating
    an instrumental stem.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stem_tag = _sha256_file(audio_path)[:16]
    has_demucs = importlib.util.find_spec("demucs") is not None

    if has_demucs:
        demucs_out = out_dir / f"demucs_{stem_tag}"
        cmd = [
            sys.executable, "-m", "demucs",
            "--two-stems=vocals",
            "-n", model,
            "-o", str(demucs_out),
            str(audio_path),
        ]
        subprocess.run(cmd, check=True)
        track_dir = demucs_out / model / audio_path.stem
        vocals = track_dir / "vocals.wav"
        no_vocals = track_dir / "no_vocals.wav"
        if not vocals.exists():
            raise FileNotFoundError(f"Demucs did not produce expected vocals stem at {vocals}")
        res = {"lead_vocal": vocals, "separator": f"demucs:{model}"}
        if no_vocals.exists():
            res["instrumental"] = no_vocals
        return res

    if not allow_passthrough:
        raise RuntimeError("Demucs is not installed in this environment (install 'demucs' or allow passthrough).")

    vocal_copy = out_dir / f"{stem_tag}_lead_vocal.wav"
    if not vocal_copy.exists():
        vocal_copy.write_bytes(audio_path.read_bytes())
    return {"lead_vocal": vocal_copy, "separator": "passthrough"}


def run_pipeline(
    audio_file_path: Path,
    work_dir: Path,
    *,
    song_id: str = "song1",
    source_language: str = "en",
    target_language: str = "es",
    tempo_bpm: float = 100.0,
    lexicon_path: Optional[str] = None,
    langid_path: Optional[str] = None,
    candidates_by_phrase: Optional[dict[str, list[str]]] = None,
    source_lyrics: Optional[list[str]] = None,
    llm_model: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    allow_passthrough: bool = True,
    f0_tracker: str = "auto",
    revise_rounds: int = 2,
    synthesize: bool = False,
    synthesizer: str = "auto",
    seed: int = 0,
    rights: Optional[dict] = None,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> dict:
    """Execute separation -> ASR alignment -> F0 -> note segmentation -> MLCE/REFFLY -> optional Modules 5-7 -> STIR v0.1."""
    def _prog(p: float) -> None:
        if progress_cb is not None:
            progress_cb(p)

    _prog(0.1)
    stems_info = run_demucs_separation(audio_file_path, work_dir, allow_passthrough=allow_passthrough)
    _prog(0.25)

    from csi.f0 import extract_f0
    from csi.notes import segment_notes, manifest_items
    from csi.mlce import PhraseSpec, Note, rank, default_langid, critique_and_revise
    from csi.stir import build_stir_document, validate_stir_document
    from csi.transcription import transcribe_and_align, align_phrases_with_words
    from csi.backend.storage import get_storage

    storage = get_storage(work_dir)
    tr, sr, tracker_name = extract_f0(stems_info["lead_vocal"], sr=16000, hop_s=0.01, tracker=f0_tracker)
    ns = segment_notes(tr)
    manifest_list = manifest_items(ns, tempo_bpm=tempo_bpm, lang=target_language)
    _prog(0.4)

    try:
        transcript, word_segments, asr_method = transcribe_and_align(
            stems_info["lead_vocal"], language=source_language
        )
    except Exception as exc:  # an ASR that is installed but cannot load/run must not fail the whole job
        import logging
        logging.getLogger("csi.pipeline").warning("ASR failed, continuing without transcript: %s: %s", type(exc).__name__, exc)
        transcript, word_segments, asr_method = None, [], "none"
    if word_segments:
        align_phrases_with_words(manifest_list, word_segments, src_lang=source_language)
    _prog(0.5)

    if lexicon_path:
        lp = Path(lexicon_path)
        if not lp.exists():
            raise FileNotFoundError(f"Lexicon file not found: {lexicon_path}")
        from csi.syllables import EnglishLexicon, set_default_lexicon
        set_default_lexicon(EnglishLexicon.from_cmudict_file(str(lp)))

    langid_fn = default_langid
    if langid_path:
        lidp = Path(langid_path)
        if not lidp.exists():
            raise FileNotFoundError(f"LangID profile not found: {langid_path}")
        from csi.langid import CharNgramLangID
        langid_fn = CharNgramLangID.load(str(lidp))

    llm = None
    has_src_phrases = bool(source_lyrics) or any(it.get("src") for it in manifest_list)
    if has_src_phrases and os.environ.get("ANTHROPIC_API_KEY"):
        from csi.llm_adapter import CachedLLM, AnthropicBackend, DEFAULT_MODEL
        eff_model = llm_model or DEFAULT_MODEL
        llm = CachedLLM(
            AnthropicBackend(eff_model),
            cache_dir=str(cache_dir or (work_dir / "llm_cache")),
            model=eff_model,
        )

    run_results = []
    for idx, it in enumerate(manifest_list):
        pid = it["id"]
        notes_obj = [
            Note(n["start"], n["end"], n.get("beat_weight", 0.5), n.get("pitch_midi"))
            for n in it["notes"]
        ]
        spec = PhraseSpec(notes_obj, it["lang"], budget=it.get("budget", len(notes_obj)))

        cands = (candidates_by_phrase or {}).get(pid) or (candidates_by_phrase or {}).get("*")
        if not cands and llm is not None:
            from csi.cli.gen_candidates import pool
            from csi import baselines as bl
            src_txt = (source_lyrics[idx] if source_lyrics and idx < len(source_lyrics) else it.get("src"))
            if src_txt:
                it["src"] = src_txt
                it["src_lang"] = source_language
                ph = bl.Phrase(src_txt, len(notes_obj), spec.budget, source_language, target_language)
                cands = pool(llm, ph, n_per_variant=4)
                if revise_rounds > 0:
                    cands = critique_and_revise(
                        cands, spec, llm, src_text=src_txt, src_lang=source_language,
                        max_rounds=revise_rounds, langid=langid_fn,
                    )
        it["candidates"] = cands or []

        res = rank(it["candidates"], spec, langid=langid_fn, source_conf=it.get("source_conf", 1.0))
        run_results.append({
            "id": pid,
            "escalate": res["escalate"],
            "escalation_reasons": res["escalation_reasons"],
            "unfitted_standardizer": res["unfitted_standardizer"],
            "relaxed": res["relaxed"],
            "strict_empty": res["strict_empty"],
            "selected": res["selected"]["text"] if res["selected"] else None,
            "records": res["records"],
        })
    _prog(0.75)

    vocal_uri = storage.put_file(stems_info["lead_vocal"], f"stems/{stems_info['lead_vocal'].name}")
    stem_entries = [
        {
            "stem_id": "stem1",
            "kind": "lead_vocal",
            "uri": vocal_uri,
            "sha256": _sha256_file(stems_info["lead_vocal"]),
            "sample_rate": int(sr),
        }
    ]
    if "instrumental" in stems_info:
        inst_uri = storage.put_file(stems_info["instrumental"], f"stems/{stems_info['instrumental'].name}")
        stem_entries.append({
            "stem_id": "stem2",
            "kind": "instrumental",
            "uri": inst_uri,
            "sha256": _sha256_file(stems_info["instrumental"]),
            "sample_rate": int(sr),
        })

    stir_doc = build_stir_document(
        manifest_list,
        run_results,
        song_id=song_id,
        source_language=source_language,
        rights=rights,
        stems=stem_entries,
        provenance_component=f"{stems_info['separator']}+{asr_method}+csi.f0.{tracker_name}+csi.mlce",
        transcript=transcript,
        segments=word_segments or None,
    )

    if synthesize:
        from csi.phonetics import text_to_phonetic_sequence
        from csi.synthesis import (
            YingMusicSingerAdapter,
            build_alignment,
            evaluate_render_pitch,
            get_synthesizer,
            to_stir_render,
        )
        from csi.mixing import mix_vocals_and_instrumental

        synth_backend = get_synthesizer(synthesizer)
        notes_by_id = {n["note_id"]: n for n in stir_doc["notes"]}
        phrases_by_id = {p["phrase_id"]: p for p in stir_doc["phrases"]}
        selected_cands = [c for c in stir_doc["translation_candidates"] if c["status"] in ("selected", "escalated")]

        phonetic_sequences = []
        alignments = []
        renders = []
        for idx, cand in enumerate(selected_cands, 1):
            ph = phrases_by_id.get(cand["phrase_id"])
            if not ph:
                continue
            ph_note_ids = ph["note_ids"]
            ph_notes = [
                Note(
                    notes_by_id[nid]["start_seconds"] - ph["start_seconds"],
                    notes_by_id[nid]["end_seconds"] - ph["start_seconds"],
                    0.5,
                    notes_by_id[nid]["pitch_midi"],
                )
                for nid in ph_note_ids
            ]
            seq_id = f"seq{idx:03d}"
            aln_id = f"aln{idx:03d}"
            ren_id = f"ren{idx:03d}"

            seq, roles = text_to_phonetic_sequence(
                cand["text"],
                cand["language"],
                sequence_id=seq_id,
                candidate_id=cand["candidate_id"],
            )
            aln = build_alignment(
                text=cand["text"],
                lang=cand["language"],
                phonetic_sequence=seq,
                roles=roles,
                notes=ph_notes,
                note_ids=ph_note_ids,
                alignment_id=aln_id,
                phrase_offset_s=ph["start_seconds"],
            )
            raw_wav = work_dir / f"{song_id}_{ren_id}_vocal.wav"
            used_synth = synth_backend
            used_synth.synthesize(
                text=cand["text"],
                lang=cand["language"],
                phonetic_sequence=seq,
                alignment=aln,
                notes=ph_notes,
                out_wav=raw_wav,
                seed=seed,
                sr=int(sr),
            )
            eval_rec = evaluate_render_pitch(
                render_id=ren_id,
                wav_path=raw_wav,
                notes=ph_notes,
                evaluation_id=f"er{idx:03d}",
                tracker=f0_tracker,
            )
            # Blueprint fallback: if primary SoulX fails pitch gate, fall back to YingMusic-Singer when configured
            if (
                eval_rec["gate_decision"] == "fail"
                and synthesizer == "auto"
                and used_synth.name == "soulx-singer"
                and os.environ.get("CSI_YINGMUSIC_CMD")
            ):
                used_synth = YingMusicSingerAdapter()
                used_synth.synthesize(
                    text=cand["text"],
                    lang=cand["language"],
                    phonetic_sequence=seq,
                    alignment=aln,
                    notes=ph_notes,
                    out_wav=raw_wav,
                    seed=seed,
                    sr=int(sr),
                )
                eval_rec = evaluate_render_pitch(
                    render_id=ren_id,
                    wav_path=raw_wav,
                    notes=ph_notes,
                    evaluation_id=f"er{idx:03d}",
                    tracker=f0_tracker,
                )

            # G1-style intelligibility: ASR on the dry render vs the sung text. Reported, not gated
            # (the CER threshold is relative to real recordings, see Phase 0 protocol); absent if no ASR.
            try:
                from csi.g1 import render_intelligibility
                intel = render_intelligibility(raw_wav, cand["text"], cand["language"])
            except Exception as exc:  # ASR failure must not fail the job
                intel = None
                eval_rec.setdefault("notes", f"intelligibility not measured: {type(exc).__name__}")
            if intel:
                eval_rec["metrics"]["cer"] = round(intel["cer"], 4)
                eval_rec["metrics"]["wer"] = round(intel["wer"], 4)
                eval_rec["asr_heard"] = intel["heard"]

            mix_wav = work_dir / f"{song_id}_{ren_id}_mix.wav"
            mix_vocals_and_instrumental(raw_wav, stems_info.get("instrumental"), mix_wav, sr=int(sr))
            stored_uri = storage.put_file(mix_wav, f"renders/{mix_wav.name}")
            ren = to_stir_render(
                render_id=ren_id,
                alignment_id=aln_id,
                wav_path=mix_wav,
                synthesizer=used_synth.name,
                seed=seed,
            )
            ren["uri"] = stored_uri
            phonetic_sequences.append(seq)
            alignments.append(aln)
            renders.append(ren)
            stir_doc["evaluations"].append(eval_rec)

        stir_doc["phonetic_sequences"] = phonetic_sequences
        stir_doc["alignments"] = alignments
        stir_doc["renders"] = renders

    if importlib.util.find_spec("jsonschema") is not None:
        validate_stir_document(stir_doc)

    _prog(1.0)
    return stir_doc
