import json
import time
import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient
from _synth import synth
from csi.audio import write_wav
from csi.backend import app as backend_app


def test_health():
    client = TestClient(backend_app.app)
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok" and body["mode"] == "live"
    assert {"separation", "asr", "synthesizer", "llm"} <= set(body["capabilities"])


def test_frontend_ui_served():
    client = TestClient(backend_app.app)
    res = client.get("/")
    assert res.status_code == 200
    assert "CSI Studio" in res.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_mlce_rank_endpoint():
    client = TestClient(backend_app.app)
    res = client.post(
        "/api/v1/mlce/rank",
        json={
            "song_id": "s1",
            "source_language": "en",
            "emit_stir": True,
            "items": [{
                "id": "p001",
                "lang": "es",
                "durs": [0.4] * 5,
                "pitches": [60, 62, 64, 65, 67],
                "candidates": ["Te quiero mucho", "the love of my life"],
            }],
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["results"][0]["selected"] == "Te quiero mucho"
    assert body["stir"]["stir_version"] == "0.1.0"


def test_api_job_lifecycle(tmp_path, monkeypatch):
    pytest.importorskip("multipart")
    monkeypatch.setattr(backend_app, "UPLOAD_DIR", tmp_path)

    x, _, _ = synth([(0.2, 0.7, 60), (0.7, 1.2, 64), (1.2, 1.7, 67)])
    wav_path = tmp_path / "test.wav"
    write_wav(str(wav_path), x, 16000)

    client = TestClient(backend_app.app)

    # Unverified upload rejected by default rights attestation gate
    with open(wav_path, "rb") as f:
        bad_unverified = client.post(
            "/api/v1/jobs",
            files={"file": ("test.wav", f, "audio/wav")},
            data={"song_id": "test_song"},
        )
    assert bad_unverified.status_code == 422

    # Licensed audio requires non-empty licensor
    with open(wav_path, "rb") as f:
        bad_licensed = client.post(
            "/api/v1/jobs",
            files={"file": ("test.wav", f, "audio/wav")},
            data={"song_id": "test_song", "rights_status": "licensed", "licensor": ""},
        )
    assert bad_licensed.status_code == 422

    with open(wav_path, "rb") as f:
        response = client.post(
            "/api/v1/jobs",
            files={"file": ("test.wav", f, "audio/wav")},
            data={
                "song_id": "test_song",
                "source_language": "en",
                "target_language": "es",
                "tempo_bpm": "120.0",
                "candidates_json": json.dumps({"*": ["Te amo", "Corazón"]}),
                "synthesize": "true",
                "synthesizer": "dev",
                "rights_status": "owned",
                "licensor": "Test Owner",
                "permitted_uses_json": json.dumps(["research", "internal_demo"]),
                "voice_consent_ref": "consent-ref-1",
            },
        )
    assert response.status_code == 200
    job_id = response.json()["job_id"]

    for _ in range(20):
        res = client.get(f"/api/v1/jobs/{job_id}")
        if res.json()["status"] == "completed":
            break
        time.sleep(0.05)

    final_res = client.get(f"/api/v1/jobs/{job_id}")
    assert final_res.json()["status"] == "completed"

    doc_res = client.get(f"/api/v1/jobs/{job_id}/result")
    assert doc_res.status_code == 200
    doc = doc_res.json()
    assert doc["stir_version"] == "0.1.0"
    assert doc["song"]["song_id"] == "test_song"
    assert doc["song"]["rights"]["status"] == "owned"
    assert doc["song"]["rights"]["licensor"] == "Test Owner"
    assert doc["song"]["rights"]["voice_consent_ref"] == "consent-ref-1"
    assert doc["stems"][0]["stem_id"] == "stem1"
    assert len(doc["notes"]) == 3
    assert len(doc["renders"]) >= 1
    assert any(
        e["kind"] == "automatic" and e["target_id"].startswith("ren")
        for e in doc["evaluations"]
    )

    jobs_res = client.get("/api/v1/jobs")
    assert jobs_res.status_code == 200
    assert any(j["job_id"] == job_id and j["song_id"] == "test_song" for j in jobs_res.json())

    stem_audio = client.get(f"/api/v1/jobs/{job_id}/audio/stem1")
    assert stem_audio.status_code == 200
    assert stem_audio.content[:4] == b"RIFF"

    render_id = doc["renders"][0]["render_id"]
    render_audio = client.get(f"/api/v1/jobs/{job_id}/audio/{render_id}")
    assert render_audio.status_code == 200
    assert render_audio.content[:4] == b"RIFF"

    assert client.get(f"/api/v1/jobs/{job_id}/audio/missing99").status_code == 404




def test_job_survives_asr_failure(tmp_path, monkeypatch):
    pytest.importorskip("multipart")
    monkeypatch.setattr(backend_app, "UPLOAD_DIR", tmp_path)
    x, _, _ = synth([(0.2, 0.7, 60), (0.7, 1.2, 64), (1.2, 1.7, 67)])
    wav = tmp_path / "t.wav"; write_wav(str(wav), x, 16000)
    import csi.transcription as tr

    def boom(*a, **k):
        raise RuntimeError("model download blocked")
    monkeypatch.setattr(tr, "transcribe_and_align", boom)
    client = TestClient(backend_app.app)
    with open(wav, "rb") as f:
        r = client.post("/api/v1/jobs", files={"file": ("t.wav", f, "audio/wav")},
                        data={"song_id": "asrfail", "rights_status": "owned", "licensor": "Me",
                              "candidates_json": json.dumps({"*": ["Te amo"]})})
    jid = r.json()["job_id"]
    for _ in range(100):
        if client.get(f"/api/v1/jobs/{jid}").json()["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert client.get(f"/api/v1/jobs/{jid}").json()["status"] == "completed"
    doc = client.get(f"/api/v1/jobs/{jid}/result").json()
    assert len(doc["notes"]) == 3 and "+none+" in doc["provenance"][0]["component"]


def _run_job(client, wav_path, job_id_hint="g1"):
    with open(wav_path, "rb") as f:
        r = client.post("/api/v1/jobs", files={"file": ("t.wav", f, "audio/wav")}, data={
            "song_id": job_id_hint, "source_language": "en", "target_language": "es", "tempo_bpm": "120",
            "candidates_json": json.dumps({"*": ["Te amo", "Corazón"]}), "synthesize": "true", "synthesizer": "dev",
            "rights_status": "owned", "licensor": "Me"})
    assert r.status_code == 200
    jid = r.json()["job_id"]
    for _ in range(100):
        if client.get(f"/api/v1/jobs/{jid}").json()["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert client.get(f"/api/v1/jobs/{jid}").json()["status"] == "completed"
    return client.get(f"/api/v1/jobs/{jid}/result").json()


def test_render_evaluation_carries_cer_when_asr_present(tmp_path, monkeypatch):
    pytest.importorskip("multipart")
    monkeypatch.setattr(backend_app, "UPLOAD_DIR", tmp_path)
    x, _, _ = synth([(0.2, 0.7, 60), (0.7, 1.2, 64), (1.2, 1.7, 67)])
    wav = tmp_path / "t.wav"; write_wav(str(wav), x, 16000)
    import csi.g1 as g1
    monkeypatch.setattr(g1, "render_intelligibility",
                        lambda p, text, lang=None, transcribe=None: {"cer": 0.2, "wer": 0.5, "asr_method": "fake", "heard": "te amo"})
    doc = _run_job(TestClient(backend_app.app), wav)
    evs = [e for e in doc["evaluations"] if e["target_id"].startswith("ren")]
    assert evs and all(e["metrics"]["cer"] == 0.2 and e["metrics"]["wer"] == 0.5 for e in evs)


def test_render_evaluation_has_no_cer_without_asr(tmp_path, monkeypatch):
    pytest.importorskip("multipart")
    monkeypatch.setattr(backend_app, "UPLOAD_DIR", tmp_path)
    x, _, _ = synth([(0.2, 0.7, 60), (0.7, 1.2, 64), (1.2, 1.7, 67)])
    wav = tmp_path / "t.wav"; write_wav(str(wav), x, 16000)
    import csi.g1 as g1
    monkeypatch.setattr(g1, "render_intelligibility", lambda *a, **k: None)
    doc = _run_job(TestClient(backend_app.app), wav, "g2")
    evs = [e for e in doc["evaluations"] if e["target_id"].startswith("ren")]
    assert evs and all("cer" not in e["metrics"] for e in evs)
