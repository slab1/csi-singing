"""Optional Celery + Redis worker for asynchronous CSI pipeline jobs.

Start worker:
    celery -A csi.backend.worker.celery_app worker --loglevel=info
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from csi.backend.pipeline import run_pipeline

BROKER_URL = os.environ.get("CSI_CELERY_BROKER", "redis://localhost:6379/0")
RESULT_BACKEND = os.environ.get("CSI_CELERY_BACKEND", BROKER_URL)

try:
    from celery import Celery
except ImportError:
    celery_app = None
else:
    celery_app = Celery("csi", broker=BROKER_URL, backend=RESULT_BACKEND)

    @celery_app.task(bind=True, name="csi.process_song")
    def process_song_task(self, job_id: str, audio_path: str, work_dir: str, payload: dict) -> dict:
        status_file = Path(work_dir) / f"{job_id}.status.json"

        def _write_status(status: str, progress: float, result_uri: str | None = None, error: str | None = None) -> None:
            status_file.write_text(json.dumps({
                "job_id": job_id,
                "status": status,
                "progress": progress,
                "result_uri": result_uri,
                "error": error,
            }))

        _write_status("processing", 0.05)
        try:
            doc = run_pipeline(
                Path(audio_path),
                Path(work_dir),
                song_id=payload.get("song_id", "song1"),
                source_language=payload.get("source_language", "en"),
                target_language=payload.get("target_language", "es"),
                tempo_bpm=float(payload.get("tempo_bpm", 100.0)),
                lexicon_path=payload.get("lexicon_path"),
                langid_path=payload.get("langid_path"),
                candidates_by_phrase=payload.get("candidates_by_phrase"),
                source_lyrics=payload.get("source_lyrics"),
                allow_passthrough=bool(payload.get("allow_passthrough", True)),
                f0_tracker=payload.get("f0_tracker", "auto"),
                revise_rounds=int(payload.get("revise_rounds", 2)),
                synthesize=bool(payload.get("synthesize", False)),
                synthesizer=payload.get("synthesizer", "auto"),
                rights=payload.get("rights"),
                progress_cb=lambda p: _write_status("processing", p),
            )
            out_path = Path(work_dir) / f"{job_id}_stir.json"
            out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))
            _write_status("completed", 1.0, result_uri=str(out_path))
            return {"job_id": job_id, "result_uri": str(out_path)}
        except Exception as exc:
            _write_status("failed", 0.0, error=str(exc))
            raise
