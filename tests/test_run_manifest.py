import json, sys, subprocess
from csi.cli import run_manifest as rm
from pathlib import Path
EX = Path(__file__).resolve().parent.parent / "examples"

def test_end_to_end(tmp_path):
    out, csvp = tmp_path / "o.json", tmp_path / "o.csv"
    rc = rm.main([str(EX / "manifest.json"), "--out", str(out), "--csv", str(csvp)])
    assert rc == 0
    res = {r["id"]: r for r in json.load(open(out))}
    assert res["p001"]["selected"] is not None
    assert any(rec["status"] == "rejected_hard" for rec in res["p001"]["records"])   # english line rejected
    assert "low_source_alignment_confidence" in res["p003_low_conf"]["escalation_reasons"]
    assert len(res["p002"]["records"]) == 4                                        # nothing discarded
    assert csvp.read_text().startswith("id,candidate,status")

def test_bad_manifest_reports_errors(tmp_path, capsys):
    p = tmp_path / "m.json"; p.write_text(json.dumps([{"id": "x", "lang": "fr"}]))
    rc = rm.main([str(p), "--out", str(tmp_path / "o.json")])
    assert rc == 1 and "need 'notes' or 'durs'" in capsys.readouterr().err


def test_stir_export_validates(tmp_path):
    import pytest
    pytest.importorskip("jsonschema")
    from csi.stir import validate_stir_document
    out, stirp = tmp_path / "o.json", tmp_path / "stir.json"
    rc = rm.main([str(EX / "manifest.json"), "--out", str(out), "--stir", str(stirp)])
    assert rc == 0
    doc = json.loads(stirp.read_text())
    validate_stir_document(doc)
    assert len(doc["phrases"]) == 3 and len(doc["translation_candidates"]) >= 10
