"""FastAPI service for CSI production pipeline:
  - Dispatches audio -> Demucs -> F0 -> Notes -> MLCE -> STIR v0.1 jobs
  - Supports Celery+Redis workers when CSI_USE_CELERY=1, or FastAPI BackgroundTasks locally
  - Persists job status JSON on disk so status survives worker restarts
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from csi.backend.pipeline import run_pipeline

app = FastAPI(title="CSI Production API", version="0.1.0")

UPLOAD_DIR = Path(os.environ.get("CSI_UPLOAD_DIR", "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path(os.environ.get("CSI_CACHE_DIR", "llm_cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
USE_CELERY = os.environ.get("CSI_USE_CELERY", "0") == "1"


class JobStatus(BaseModel):
    job_id: str
    status: str  # pending, processing, completed, failed
    progress: float = 0.0
    result_uri: Optional[str] = None
    error: Optional[str] = None


class PhraseRankRequest(BaseModel):
    song_id: str = "song1"
    source_language: str = "en"
    items: list[dict]
    lexicon_path: Optional[str] = None
    langid_path: Optional[str] = None
    epsilon: float = 0.15
    emit_stir: bool = False


def _status_path(job_id: str) -> Path:
    return UPLOAD_DIR / f"{job_id}.status.json"


def _write_status(job_id: str, status: str, progress: float, result_uri: str | None = None, error: str | None = None) -> dict:
    payload = {
        "job_id": job_id,
        "status": status,
        "progress": progress,
        "result_uri": result_uri,
        "error": error,
    }
    _status_path(job_id).write_text(json.dumps(payload, indent=2))
    return payload


def _read_status(job_id: str) -> dict:
    p = _status_path(job_id)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    return json.loads(p.read_text())


def _run_local_job(job_id: str, audio_file_path: Path, payload: dict) -> None:
    _write_status(job_id, "processing", 0.05)
    try:
        doc = run_pipeline(
            audio_file_path,
            UPLOAD_DIR,
            song_id=payload["song_id"],
            source_language=payload["source_language"],
            target_language=payload["target_language"],
            tempo_bpm=payload["tempo_bpm"],
            lexicon_path=payload.get("lexicon_path"),
            langid_path=payload.get("langid_path"),
            candidates_by_phrase=payload.get("candidates_by_phrase"),
            source_lyrics=payload.get("source_lyrics"),
            cache_dir=CACHE_DIR,
            allow_passthrough=payload.get("allow_passthrough", True),
            synthesize=payload.get("synthesize", False),
            synthesizer=payload.get("synthesizer", "auto"),
            progress_cb=lambda p: _write_status(job_id, "processing", p),
        )
        out_path = UPLOAD_DIR / f"{job_id}_stir.json"
        out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))
        _write_status(job_id, "completed", 1.0, result_uri=str(out_path))
    except Exception as exc:
        _write_status(job_id, "failed", 0.0, error=str(exc))


@app.get("/health")
def health():
    return {"status": "ok", "celery_enabled": USE_CELERY}


@app.post("/api/v1/jobs", response_model=JobStatus)
async def submit_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    song_id: str = Form("song1"),
    source_language: str = Form("en"),
    target_language: str = Form("es"),
    tempo_bpm: float = Form(100.0),
    lexicon_path: Optional[str] = Form(None),
    langid_path: Optional[str] = Form(None),
    candidates_json: Optional[str] = Form(None),
    source_lyrics_json: Optional[str] = Form(None),
    allow_passthrough: bool = Form(True),
    synthesize: bool = Form(False),
    synthesizer: str = Form("auto"),
):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    job_id = hashlib.sha256(os.urandom(32)).hexdigest()[:12]
    safe_name = Path(file.filename or "audio.wav").name
    file_path = UPLOAD_DIR / f"{job_id}_{safe_name}"
    file_path.write_bytes(await file.read())

    candidates_by_phrase = json.loads(candidates_json) if candidates_json else None
    source_lyrics = json.loads(source_lyrics_json) if source_lyrics_json else None

    payload = {
        "song_id": song_id,
        "source_language": source_language,
        "target_language": target_language,
        "tempo_bpm": tempo_bpm,
        "lexicon_path": lexicon_path,
        "langid_path": langid_path,
        "candidates_by_phrase": candidates_by_phrase,
        "source_lyrics": source_lyrics,
        "allow_passthrough": allow_passthrough,
        "synthesize": synthesize,
        "synthesizer": synthesizer,
    }
    status = _write_status(job_id, "pending", 0.0)

    if USE_CELERY:
        from csi.backend.worker import process_song_task
        if process_song_task is None:
            raise HTTPException(status_code=503, detail="Celery is not installed")
        process_song_task.delay(job_id, str(file_path), str(UPLOAD_DIR), payload)
    else:
        background_tasks.add_task(_run_local_job, job_id, file_path, payload)

    return JobStatus(**status)


@app.get("/api/v1/jobs/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str):
    return JobStatus(**_read_status(job_id))


@app.get("/api/v1/jobs/{job_id}/result")
async def get_job_result(job_id: str):
    job = _read_status(job_id)
    if job["status"] != "completed" or not job["result_uri"]:
        raise HTTPException(status_code=400, detail=f"Job not completed (status: {job['status']})")
    path = Path(job["result_uri"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Result file missing")
    return json.loads(path.read_text())


@app.post("/api/v1/mlce/rank")
def rank_manifest_items(req: PhraseRankRequest):
    """Synchronous MLCE v1 ranking endpoint for pre-segmented manifest items."""
    from csi.cli.run_manifest import build_notes, validate
    from csi.mlce import PhraseSpec, rank, default_langid
    from csi.stir import build_stir_document

    if req.lexicon_path:
        from csi.syllables import EnglishLexicon, set_default_lexicon
        set_default_lexicon(EnglishLexicon.from_cmudict_file(req.lexicon_path))

    langid_fn = default_langid
    if req.langid_path:
        from csi.langid import CharNgramLangID
        langid_fn = CharNgramLangID.load(req.langid_path)

    results = []
    for it in req.items:
        errs = validate(it)
        if errs:
            raise HTTPException(status_code=422, detail=f"{it.get('id', '?')}: {'; '.join(errs)}")
        spec = PhraseSpec(
            build_notes(it),
            it["lang"],
            budget=it.get("budget"),
            required_concepts=it.get("required_concepts", []),
            source_negated=it.get("source_negated", False),
        )
        res = rank(it["candidates"], spec, langid=langid_fn, epsilon=req.epsilon, source_conf=it.get("source_conf", 1.0))
        results.append({
            "id": it["id"],
            "escalate": res["escalate"],
            "escalation_reasons": res["escalation_reasons"],
            "unfitted_standardizer": res["unfitted_standardizer"],
            "relaxed": res["relaxed"],
            "strict_empty": res["strict_empty"],
            "selected": res["selected"]["text"] if res["selected"] else None,
            "records": res["records"],
        })

    out = {"results": results}
    if req.emit_stir:
        out["stir"] = build_stir_document(req.items, results, song_id=req.song_id, source_language=req.source_language)
    return out
