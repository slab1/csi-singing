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
    assert res.json()["status"] == "ok"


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
    assert doc["stems"][0]["stem_id"] == "stem1"
    assert len(doc["notes"]) == 3
    assert len(doc["renders"]) >= 1
