import json, time
import pytest

pytest.importorskip("fastapi"); pytest.importorskip("httpx"); pytest.importorskip("multipart")
from fastapi.testclient import TestClient
from fastapi import HTTPException
from _synth import synth
from csi.audio import write_wav
from csi.backend import app as backend_app, clips


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("CSI_CLIPS_DIR", str(tmp_path / "clips"))
    monkeypatch.setattr(backend_app, "UPLOAD_DIR", tmp_path / "up")
    x, *_ = synth([(0.2, 0.7, 60), (0.7, 1.2, 64), (1.2, 1.7, 67)])
    wav = tmp_path / "t.wav"; write_wav(str(wav), x, 16000)
    return TestClient(backend_app.app), wav


META = {"title": "Tono de prueba", "language": "es", "lyrics": "la luna\nel mar", "rights_status": "owned"}


def test_upload_list_audio_delete(env):
    c, wav = env
    with open(wav, "rb") as f:
        r = c.post("/api/v1/clips", files={"file": ("t.wav", f, "audio/wav")}, data=META)
    assert r.status_code == 200, r.text
    clip = r.json()
    assert clip["lyrics"] == ["la luna", "el mar"] and clip["sr"] == 16000 and clip["duration_s"] > 1
    assert [x["id"] for x in c.get("/api/v1/clips").json()] == [clip["id"]]
    assert c.get(f"/api/v1/clips/{clip['id']}/audio").content[:4] == b"RIFF"
    with open(wav, "rb") as f:   # duplicate rejected
        assert c.post("/api/v1/clips", files={"file": ("t.wav", f, "audio/wav")}, data=META).status_code == 409
    assert c.delete(f"/api/v1/clips/{clip['id']}").status_code == 200
    assert c.get("/api/v1/clips").json() == []
    assert c.get(f"/api/v1/clips/{clip['id']}/audio").status_code == 404


def test_metadata_validation(env):
    c, wav = env
    for bad in ({"rights_status": "unverified"}, {"rights_status": "licensed"}, {"language": "fr"}, {"title": " "}):
        with open(wav, "rb") as f:
            r = c.post("/api/v1/clips", files={"file": ("t.wav", f, "audio/wav")}, data={**META, **bad})
        assert r.status_code == 422, bad
    with open(wav, "rb") as f:   # not audio
        r = c.post("/api/v1/clips", files={"file": ("x.wav", b"not audio", "audio/wav")}, data=META)
    assert r.status_code == 422


def test_from_url_uses_guarded_fetch(env, monkeypatch):
    c, wav = env
    monkeypatch.setattr(clips, "fetch_url", lambda url: (wav.read_bytes(), "song.wav"))
    r = c.post("/api/v1/clips/from-url", json={**META, "url": "https://example.org/song.wav"})
    assert r.status_code == 200 and r.json()["source_url"] == "https://example.org/song.wav"
    assert c.post("/api/v1/clips/from-url", json={**META, "title": "x", "url": ""}).status_code == 422


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000/x.wav", "http://localhost/x", "http://10.0.0.5/a.wav",
                                 "http://169.254.169.254/latest", "file:///etc/passwd", "ftp://example.org/a.wav"])
def test_fetch_refuses_private_and_non_http(url):
    with pytest.raises(HTTPException) as e:
        clips.fetch_url(url)
    assert e.value.status_code == 422


def test_job_on_clip_uses_stored_rights_and_lyrics(env):
    c, wav = env
    with open(wav, "rb") as f:
        clip = c.post("/api/v1/clips", files={"file": ("t.wav", f, "audio/wav")},
                      data={**META, "rights_status": "public_domain"}).json()
    r = c.post("/api/v1/jobs", data={"clip_id": clip["id"], "song_id": "fromclip",
                                      "candidates_json": json.dumps({"*": ["Mi corazón"]})})
    assert r.status_code == 200, r.text   # no rights fields given: the clip's rights apply
    jid = r.json()["job_id"]
    for _ in range(100):
        if c.get(f"/api/v1/jobs/{jid}").json()["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert c.get(f"/api/v1/jobs/{jid}").json()["status"] == "completed"
    doc = c.get(f"/api/v1/jobs/{jid}/result").json()
    assert doc["song"]["rights"]["status"] == "public_domain" and doc["song"]["source_language"] == "es"
    assert c.post("/api/v1/jobs", data={"clip_id": "0" * 12}).status_code == 404
    assert c.post("/api/v1/jobs", data={"song_id": "x", "rights_status": "owned", "licensor": "me"}).status_code == 422


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="ffmpeg not installed")
def test_non_wav_formats_are_converted_with_ffmpeg(env, tmp_path):
    import subprocess
    c, wav = env
    ogg = tmp_path / "t.ogg"
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(wav), "-ar", "44100", "-ac", "2", str(ogg)], check=True)
    with open(ogg, "rb") as f:
        r = c.post("/api/v1/clips", files={"file": ("t.ogg", f, "audio/ogg")}, data=META)
    assert r.status_code == 200 and r.json()["sr"] == 16000
