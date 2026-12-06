import copy, json
from pathlib import Path
import pytest

jsonschema = pytest.importorskip("jsonschema")
SCHEMA = json.loads((Path(__file__).resolve().parent.parent / "schemas" / "stir_v0.1.schema.json").read_text())

INSTANCE = {
    "stir_version": "0.1.0",
    "song": {"song_id": "s1", "source_language": "en",
             "rights": {"status": "owned", "licensor": "me", "permitted_uses": ["research"]}},
    "stems": [{"stem_id": "stem1", "kind": "lead_vocal", "uri": "v.wav", "sha256": "a" * 64}],
    "notes": [{"note_id": "n1", "start_seconds": 1.2, "end_seconds": 1.85, "pitch_midi": 64.0, "voiced": True,
               "confidence": 0.9, "vibrato": {"detected": True, "rate_hz": 5.5, "depth_semitones": 0.4},
               "provenance_id": "p1"}],
    "provenance": [{"provenance_id": "p1", "component": "rmvpe", "version": "x", "config_hash": "h",
                    "timestamp": "2026-11-28T10:00:00Z"}],
}


def validator():
    return jsonschema.Draft202012Validator(SCHEMA)


def test_schema_is_valid_draft_2020_12():
    jsonschema.Draft202012Validator.check_schema(SCHEMA)


def test_sample_instance_validates():
    validator().validate(INSTANCE)


def test_vibrato_detected_requires_rate_and_depth():
    bad = copy.deepcopy(INSTANCE); bad["notes"][0]["vibrato"] = {"detected": True}
    with pytest.raises(jsonschema.ValidationError):
        validator().validate(bad)
    ok = copy.deepcopy(INSTANCE); ok["notes"][0]["vibrato"] = {"detected": False}
    validator().validate(ok)


def test_required_top_level_fields():
    for key in ("song", "stems", "notes", "provenance"):
        bad = copy.deepcopy(INSTANCE); del bad[key]
        with pytest.raises(jsonschema.ValidationError):
            validator().validate(bad)
