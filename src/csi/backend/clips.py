"""Clip library: a small on-disk collection of test recordings with lyrics and rights metadata.

Clips arrive by upload or by URL (the server fetches the URL, so it is guarded: http/https only, no
private/loopback addresses, no redirects to them, size and time limits). Audio is normalised to mono 16 kHz
WAV with ffmpeg when available; without ffmpeg only plain WAV files are accepted. Every clip records who owns
the rights, because a clip can later be sent to the pipeline (and possibly to external services)."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

router = APIRouter(prefix="/api/v1/clips", tags=["clips"])

MAX_BYTES = 40 * 1024 * 1024
MAX_SECONDS = 120.0
RIGHTS = ("owned", "licensed", "public_domain")
_ID_RE = re.compile(r"^[a-f0-9]{12}$")


def library_dir() -> Path:
    d = Path(os.environ.get("CSI_CLIPS_DIR", "clips"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _index_path() -> Path:
    return library_dir() / "clips.json"


def load_index() -> list[dict]:
    p = _index_path()
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return []


def _save_index(items: list[dict]) -> None:
    tmp = _index_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(items, indent=1, ensure_ascii=False))
    tmp.replace(_index_path())


def get_clip(clip_id: str) -> dict:
    if not _ID_RE.match(clip_id):
        raise HTTPException(status_code=400, detail="Invalid clip id")
    for c in load_index():
        if c["id"] == clip_id:
            return c
    raise HTTPException(status_code=404, detail="Clip not found")


def clip_wav_path(clip: dict) -> Path:
    return library_dir() / clip["filename"]


# ------------------------------------------------------------------ safe URL fetch
def _check_public_host(host: str) -> None:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise HTTPException(status_code=422, detail=f"Cannot resolve host {host!r}: {e}") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast
                or ip.is_unspecified):
            raise HTTPException(status_code=422, detail="URL points to a private or local address; refused")


def fetch_url(url: str, max_redirects: int = 3) -> tuple[bytes, str]:
    """Download `url` (guarded). Returns (bytes, filename). Tests replace this function."""
    import httpx
    for _ in range(max_redirects + 1):
        u = urlparse(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise HTTPException(status_code=422, detail="Only http(s) URLs are accepted")
        _check_public_host(u.hostname)
        try:
            with httpx.stream("GET", url, timeout=30.0, follow_redirects=False,
                              headers={"User-Agent": "csi-studio/0.1 (research clip fetch)"}) as r:
                if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("location"):
                    url = urljoin(url, r.headers["location"])
                    continue
                if r.status_code != 200:
                    raise HTTPException(status_code=422, detail=f"Download failed: HTTP {r.status_code}")
                if int(r.headers.get("content-length", 0) or 0) > MAX_BYTES:
                    raise HTTPException(status_code=413, detail="File too large (limit 40 MB)")
                buf = bytearray()
                for chunk in r.iter_bytes():
                    buf += chunk
                    if len(buf) > MAX_BYTES:
                        raise HTTPException(status_code=413, detail="File too large (limit 40 MB)")
                return bytes(buf), Path(urlparse(url).path).name or "clip"
        except httpx.HTTPError as e:
            raise HTTPException(status_code=422, detail=f"Download failed: {type(e).__name__}: {e}") from e
    raise HTTPException(status_code=422, detail="Too many redirects")


# ------------------------------------------------------------------ audio normalisation
def normalise_to_wav(data: bytes, filename: str, out_path: Path) -> dict:
    """Write mono 16 kHz WAV (<= MAX_SECONDS) to out_path; return {"duration_s", "sr", "trimmed"}."""
    from csi.audio import load_wav, write_wav, resample
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / ("in" + (Path(filename).suffix[:8] or ".bin"))
        src.write_bytes(data)
        if shutil.which("ffmpeg"):
            r = subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1",
                                "-ar", "16000", "-t", str(MAX_SECONDS), str(out_path)],
                               capture_output=True, text=True, timeout=120)
            if r.returncode != 0 or not out_path.exists():
                raise HTTPException(status_code=422, detail=f"Could not decode audio: {r.stderr.strip()[:200]}")
            x, sr = load_wav(out_path)
        else:
            try:
                x, sr = load_wav(src)
            except Exception as e:
                raise HTTPException(status_code=422, detail="Only WAV files are supported on this server "
                                    "(install ffmpeg to accept mp3/ogg/flac/m4a)") from e
            if sr != 16000:
                x, sr = resample(x, sr, 16000), 16000
            write_wav(out_path, x[: int(MAX_SECONDS * sr)], sr)
    dur = len(x) / sr
    if dur < 0.5:
        out_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail="Clip is shorter than 0.5 s")
    return {"duration_s": round(min(dur, MAX_SECONDS), 2), "sr": int(sr), "trimmed": dur > MAX_SECONDS}


# ------------------------------------------------------------------ endpoints
def _validate_meta(title, language, rights_status, licensor):
    if not title.strip():
        raise HTTPException(status_code=422, detail="Title is required")
    if language not in ("en", "es"):
        raise HTTPException(status_code=422, detail="language must be 'en' or 'es'")
    if rights_status not in RIGHTS:
        raise HTTPException(status_code=422, detail=f"rights_status must be one of {RIGHTS}")
    if rights_status == "licensed" and not licensor.strip():
        raise HTTPException(status_code=422, detail="Licensed audio requires a licensor")


def _store(data: bytes, filename: str, *, title, language, lyrics, rights_status, licensor, license_ref,
           source_url) -> dict:
    cid = hashlib.sha256(data + title.encode()).hexdigest()[:12]
    if any(c["id"] == cid for c in load_index()):
        raise HTTPException(status_code=409, detail="This clip is already in the library")
    out = library_dir() / f"{cid}.wav"
    info = normalise_to_wav(data, filename, out)
    entry = {"id": cid, "title": title.strip(), "language": language, "filename": out.name,
             "lyrics": [ln.strip() for ln in lyrics.splitlines() if ln.strip()],
             "rights": {"status": rights_status, "licensor": licensor.strip(), "license_ref": license_ref or None},
             "source_url": source_url or None, "added_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **info}
    items = load_index(); items.append(entry); _save_index(items)
    return entry


@router.get("")
def list_clips():
    return load_index()


@router.post("")
async def add_clip_upload(file: UploadFile = File(...), title: str = Form(...), language: str = Form("es"),
                          lyrics: str = Form(""), rights_status: str = Form(...), licensor: str = Form(""),
                          license_ref: Optional[str] = Form(None), source_url: Optional[str] = Form(None)):
    _validate_meta(title, language, rights_status, licensor)
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="File too large (limit 40 MB)")
    return _store(data, file.filename or "clip", title=title, language=language, lyrics=lyrics,
                  rights_status=rights_status, licensor=licensor, license_ref=license_ref, source_url=source_url)


@router.post("/from-url")
def add_clip_from_url(body: dict):
    url = str(body.get("url", "")).strip()
    title, language = str(body.get("title", "")), str(body.get("language", "es"))
    rights_status, licensor = str(body.get("rights_status", "")), str(body.get("licensor", ""))
    _validate_meta(title, language, rights_status, licensor)
    if not url:
        raise HTTPException(status_code=422, detail="url is required")
    data, name = fetch_url(url)
    return _store(data, name, title=title, language=language, lyrics=str(body.get("lyrics", "")),
                  rights_status=rights_status, licensor=licensor, license_ref=body.get("license_ref"),
                  source_url=url)


@router.get("/{clip_id}/audio")
def clip_audio(clip_id: str):
    c = get_clip(clip_id)
    p = clip_wav_path(c)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Audio file missing")
    return FileResponse(p, media_type="audio/wav")


@router.delete("/{clip_id}")
def delete_clip(clip_id: str):
    c = get_clip(clip_id)
    clip_wav_path(c).unlink(missing_ok=True)
    _save_index([x for x in load_index() if x["id"] != clip_id])
    return {"deleted": clip_id}
