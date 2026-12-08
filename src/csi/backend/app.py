"""FastAPI service for CSI production pipeline:
  - Dispatches audio -> Demucs -> F0 -> Notes -> MLCE -> STIR v0.1 jobs
  - Supports Celery+Redis workers when CSI_USE_CELERY=1, or FastAPI BackgroundTasks locally
  - Persists job status JSON on disk so status survives worker restarts
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from csi.backend.pipeline import run_pipeline
from csi.backend import clips as clip_library

app = FastAPI(title="CSI Production API", version="0.1.0")
app.include_router(clip_library.router)

STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

UPLOAD_DIR = Path(os.environ.get("CSI_UPLOAD_DIR", "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path(os.environ.get("CSI_CACHE_DIR", "llm_cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
USE_CELERY = os.environ.get("CSI_USE_CELERY", "0") == "1"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class JobStatus(BaseModel):
    job_id: str
    status: str  # pending, processing, completed, failed
    progress: float = 0.0
    result_uri: Optional[str] = None
    error: Optional[str] = None
    song_id: Optional[str] = None
    updated_at: Optional[str] = None


class PhraseRankRequest(BaseModel):
    song_id: str = "song1"
    source_language: str = "en"
    items: list[dict]
    lexicon_path: Optional[str] = None
    langid_path: Optional[str] = None
    weights_path: Optional[str] = None
    epsilon: float = 0.15
    emit_stir: bool = False


def _resolve_asset_path(raw_path: Optional[str], label: str) -> Optional[Path]:
    if not raw_path:
        return None
    p = Path(raw_path).resolve()
    assets_dir = os.environ.get("CSI_ASSETS_DIR")
    if assets_dir:
        root = Path(assets_dir).resolve()
        if not p.is_relative_to(root):
            raise HTTPException(status_code=400, detail=f"{label} must reside inside CSI_ASSETS_DIR")
    if not p.is_file():
        raise HTTPException(status_code=422, detail=f"{label} not found: {raw_path}")
    return p


def _status_path(job_id: str) -> Path:
    if not _SAFE_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job_id format")
    return UPLOAD_DIR / f"{job_id}.status.json"


def _write_status(
    job_id: str,
    status: str,
    progress: float,
    result_uri: str | None = None,
    error: str | None = None,
    song_id: str | None = None,
) -> dict:
    p = _status_path(job_id)
    prev_song_id = song_id
    if prev_song_id is None and p.exists():
        try:
            prev_song_id = json.loads(p.read_text()).get("song_id")
        except Exception:
            prev_song_id = None
    payload = {
        "job_id": job_id,
        "status": status,
        "progress": progress,
        "result_uri": result_uri,
        "error": error,
        "song_id": prev_song_id,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    p.write_text(json.dumps(payload, indent=2))
    return payload


def _read_status(job_id: str) -> dict:
    p = _status_path(job_id)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    return json.loads(p.read_text())


_VALID_RIGHTS_STATUS = ("owned", "licensed", "public_domain", "unverified")
_VALID_PERMITTED_USES = ("research", "internal_demo", "commercial_release")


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
            f0_tracker=payload.get("f0_tracker", "auto"),
            revise_rounds=int(payload.get("revise_rounds", 2)),
            synthesize=payload.get("synthesize", False),
            synthesizer=payload.get("synthesizer", "auto"),
            rights=payload.get("rights"),
            progress_cb=lambda p: _write_status(job_id, "processing", p),
        )
        out_path = UPLOAD_DIR / f"{job_id}_stir.json"
        out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))
        _write_status(job_id, "completed", 1.0, result_uri=str(out_path))
    except Exception as exc:
        _write_status(job_id, "failed", 0.0, error=str(exc))


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend UI not found")
    return FileResponse(index_path, media_type="text/html")


@app.get("/health")
def health():
    import importlib.util as iu
    has = lambda m: iu.find_spec(m) is not None
    asr = ("whisperx_cli" if os.environ.get("CSI_WHISPERX_CMD") else
           "whisperx" if has("whisperx") else "faster_whisper" if has("faster_whisper") else "none")
    synth = ("soulx-singer" if os.environ.get("CSI_SOULX_CMD") else
             "yingmusic-singer" if os.environ.get("CSI_YINGMUSIC_CMD") else "dev-sine (not a real singer)")
    return {"status": "ok", "celery_enabled": USE_CELERY, "version": app.version, "mode": "live",
            "capabilities": {"separation": "demucs" if has("demucs") else "passthrough", "asr": asr,
                             "synthesizer": synth, "llm": bool(os.environ.get("ANTHROPIC_API_KEY"))}}


def main(argv=None):
    """`csi-serve`: run the API (and the legacy static UI) with uvicorn."""
    import argparse
    import uvicorn
    ap = argparse.ArgumentParser(description="Run the CSI production API")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    uvicorn.run(app, host=a.host, port=a.port)


@app.post("/api/v1/jobs", response_model=JobStatus)
async def submit_job(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(None),
    clip_id: Optional[str] = Form(None),
    song_id: str = Form("song1"),
    source_language: str = Form("en"),
    target_language: str = Form("es"),
    tempo_bpm: float = Form(100.0),
    lexicon_path: Optional[str] = Form(None),
    langid_path: Optional[str] = Form(None),
    candidates_json: Optional[str] = Form(None),
    source_lyrics_json: Optional[str] = Form(None),
    allow_passthrough: bool = Form(True),
    f0_tracker: str = Form("auto"),
    revise_rounds: int = Form(2),
    synthesize: bool = Form(False),
    synthesizer: str = Form("auto"),
    rights_status: str = Form("unverified"),
    licensor: str = Form(""),
    license_ref: Optional[str] = Form(None),
    permitted_uses_json: str = Form('["research"]'),
    voice_consent_ref: Optional[str] = Form(None),
    require_rights_attestation: bool = Form(True),
):
    if rights_status not in _VALID_RIGHTS_STATUS:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid rights_status '{rights_status}'; expected one of {_VALID_RIGHTS_STATUS}",
        )
    try:
        permitted_uses = json.loads(permitted_uses_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid permitted_uses_json: {exc}") from exc
    if not isinstance(permitted_uses, list) or any(u not in _VALID_PERMITTED_USES for u in permitted_uses):
        raise HTTPException(
            status_code=422,
            detail=f"permitted_uses must be a list of {_VALID_PERMITTED_USES}",
        )

    if require_rights_attestation and not clip_id:
        if rights_status == "unverified":
            raise HTTPException(
                status_code=422,
                detail="Upload requires rights attestation (owned, licensed, or public_domain)",
            )
        if rights_status == "licensed" and not licensor.strip():
            raise HTTPException(
                status_code=422,
                detail="Licensed audio requires a non-empty licensor",
            )

    try:
        candidates_by_phrase = json.loads(candidates_json) if candidates_json else None
        source_lyrics = json.loads(source_lyrics_json) if source_lyrics_json else None
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid JSON form field: {exc}") from exc

    rights = {
        "status": rights_status,
        "licensor": licensor.strip(),
        "permitted_uses": permitted_uses,
    }
    if license_ref:
        rights["license_ref"] = license_ref
    if voice_consent_ref is not None:
        rights["voice_consent_ref"] = voice_consent_ref

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    job_id = hashlib.sha256(os.urandom(32)).hexdigest()[:12]
    if clip_id:
        # Run on a library clip: its stored rights, language and lyrics apply.
        clip = clip_library.get_clip(clip_id)
        file_path = UPLOAD_DIR / f"{job_id}_{clip['id']}.wav"
        shutil.copyfile(clip_library.clip_wav_path(clip), file_path)
        source_language = clip["language"]
        rights = {"status": clip["rights"]["status"], "licensor": clip["rights"]["licensor"],
                  "permitted_uses": permitted_uses}
        if clip["rights"].get("license_ref"):
            rights["license_ref"] = clip["rights"]["license_ref"]
        if source_lyrics is None and clip.get("lyrics"):
            source_lyrics = clip["lyrics"]
    elif file is not None:
        safe_name = Path(file.filename or "audio.wav").name
        file_path = UPLOAD_DIR / f"{job_id}_{safe_name}"
        file_path.write_bytes(await file.read())
    else:
        raise HTTPException(status_code=422, detail="Provide an audio file or a clip_id")

    lex_resolved = _resolve_asset_path(lexicon_path, "lexicon_path")
    lid_resolved = _resolve_asset_path(langid_path, "langid_path")

    payload = {
        "song_id": song_id,
        "source_language": source_language,
        "target_language": target_language,
        "tempo_bpm": tempo_bpm,
        "lexicon_path": str(lex_resolved) if lex_resolved else None,
        "langid_path": str(lid_resolved) if lid_resolved else None,
        "candidates_by_phrase": candidates_by_phrase,
        "source_lyrics": source_lyrics,
        "allow_passthrough": allow_passthrough,
        "f0_tracker": f0_tracker,
        "revise_rounds": revise_rounds,
        "synthesize": synthesize,
        "synthesizer": synthesizer,
        "rights": rights,
    }
    status = _write_status(job_id, "pending", 0.0, song_id=song_id)

    if USE_CELERY:
        from csi.backend.worker import process_song_task
        if process_song_task is None:
            raise HTTPException(status_code=503, detail="Celery is not installed")
        process_song_task.delay(job_id, str(file_path), str(UPLOAD_DIR), payload)
    else:
        background_tasks.add_task(_run_local_job, job_id, file_path, payload)

    return JobStatus(**status)


@app.get("/api/v1/jobs", response_model=list[JobStatus])
async def list_jobs(limit: int = 25):
    if not UPLOAD_DIR.exists():
        return []
    files = sorted(UPLOAD_DIR.glob("*.status.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    items: list[JobStatus] = []
    for p in files[: max(1, min(limit, 100))]:
        try:
            items.append(JobStatus(**json.loads(p.read_text())))
        except Exception:
            continue
    return items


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


@app.get("/api/v1/jobs/{job_id}/audio/{artifact_id}")
async def get_job_audio(job_id: str, artifact_id: str):
    if not _SAFE_ID_RE.match(artifact_id):
        raise HTTPException(status_code=400, detail="Invalid artifact_id")
    job = _read_status(job_id)
    if job["status"] != "completed" or not job["result_uri"]:
        raise HTTPException(status_code=400, detail=f"Job not completed (status: {job['status']})")
    doc_path = Path(job["result_uri"])
    if not doc_path.exists():
        raise HTTPException(status_code=404, detail="Result file missing")
    doc = json.loads(doc_path.read_text())

    uri = None
    for s in doc.get("stems", []):
        if s.get("stem_id") == artifact_id:
            uri = s.get("uri")
            break
    if uri is None:
        for r in doc.get("renders", []):
            if r.get("render_id") == artifact_id:
                uri = r.get("uri")
                break
    if not uri:
        raise HTTPException(status_code=404, detail=f"Artifact '{artifact_id}' not found")
    if uri.startswith("s3://"):
        raise HTTPException(status_code=501, detail="Direct streaming is only supported for local storage URIs")

    target = Path(uri).resolve()
    root = UPLOAD_DIR.resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise HTTPException(status_code=404, detail="Audio file unavailable")
    return FileResponse(target, media_type="audio/wav", filename=target.name)


@app.post("/api/v1/mlce/rank")
def rank_manifest_items(req: PhraseRankRequest):
    """Synchronous MLCE v1 ranking endpoint for pre-segmented manifest items."""
    from csi.cli.run_manifest import build_notes, validate
    from csi.mlce import DIMS, PhraseSpec, Standardizer, rank, default_langid
    from csi.stir import build_stir_document
    from csi.syllables import EnglishLexicon, _REQUEST_LEXICON

    lex_token = None
    if req.lexicon_path:
        lex_p = _resolve_asset_path(req.lexicon_path, "lexicon_path")
        lex_token = _REQUEST_LEXICON.set(EnglishLexicon.from_cmudict_file(str(lex_p)))

    try:
        langid_fn = default_langid
        if req.langid_path:
            from csi.langid import CharNgramLangID
            lid_p = _resolve_asset_path(req.langid_path, "langid_path")
            langid_fn = CharNgramLangID.load(str(lid_p))

        weights = std = None
        if req.weights_path:
            w_p = _resolve_asset_path(req.weights_path, "weights_path")
            wj = json.loads(w_p.read_text(encoding="utf-8"))
            weights = {d: wj["weights_to_use"].get(d, 0.0) for d in DIMS}
            std = Standardizer()
            std.mu, std.sd = wj["standardizer"]["mu"], wj["standardizer"]["sd"]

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
            res = rank(
                it["candidates"],
                spec,
                weights=weights,
                standardizer=std,
                langid=langid_fn,
                epsilon=req.epsilon,
                source_conf=it.get("source_conf", 1.0),
            )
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
    finally:
        if lex_token is not None:
            _REQUEST_LEXICON.reset(lex_token)
