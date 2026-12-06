import json
import pytest
from csi.sensitivity import analyse, main, pooled_standardizer, select, schemes


def rec(text, **scores):
    full = {"semantic": None, "singability": None, "phonetic": None, "prosody": None, "naturalness": None}
    full.update(scores)
    return {"text": text, "status": "ranked", "reasons": [], "scores": full}


def phrase(pid, *cands, rejected=0):
    recs = list(cands) + [{"text": f"x{i}", "status": "rejected_hard", "reasons": ["r"], "scores": {}} for i in range(rejected)]
    return {"id": pid, "records": recs}


# A and B mirror each other (A better on semantics, B on singability). With the two dimensions weighted
# 1.0 vs 0.9 the winner depends on the weights, so it flips when either weight moves by 50%.
FRAGILE = phrase("p1", rec("A", semantic=0.8, singability=0.5), rec("B", semantic=0.5, singability=0.8), rejected=1)
# STABLE: C dominates D on every dimension, so no reweighting can change the winner.
STABLE = phrase("p2", rec("C", semantic=0.9, singability=0.9), rec("D", semantic=0.2, singability=0.2))
SINGLE = phrase("p3", rec("E", semantic=0.5, singability=0.5))
NONE = phrase("p4", rejected=3)


def test_select_and_standardizer():
    mu, sd = pooled_standardizer([FRAGILE, STABLE, SINGLE, NONE])
    assert set(sd) == {"semantic", "singability"}           # all-None dimensions are skipped
    i, live = select(STABLE, {"semantic": 1, "singability": 1}, mu, sd)
    assert live[i]["text"] == "C"


def test_schemes_include_equal_only_when_base_differs():
    assert "equal" not in schemes({d: 1.0 for d in ["semantic", "singability"]}, ["semantic", "singability"])
    s = schemes({"semantic": 2.0, "singability": 0.5}, ["semantic", "singability"])
    assert "equal" in s and s["semantic x0.5"]["semantic"] == 1.0 and s["singability x1.5"]["singability"] == 0.75


def test_stability_and_fragile_detection():
    rep = analyse([FRAGILE, STABLE, SINGLE, NONE], {"semantic": 1.0, "singability": 0.9})
    assert rep["n_phrases"] == 4 and rep["n_contested"] == 2            # singles and empties excluded
    sem_half = rep["schemes"]["semantic x0.5"]
    assert sem_half["changed_phrases"] == ["p1"] and sem_half["stable_fraction"] == 0.5
    assert rep["schemes"]["semantic x1.5"]["changed_phrases"] == []        # more semantic weight keeps A
    assert rep["schemes"]["singability x1.5"]["changed_phrases"] == ["p1"]  # 1.35 > 1.0 hands it to B
    assert all("p2" not in s["changed_phrases"] for s in rep["schemes"].values())
    assert [p["id"] for p in rep["fragile_phrases"]] == ["p1"] and rep["min_stable_fraction"] == 0.5


def test_all_stable_when_one_candidate_dominates():
    rep = analyse([STABLE], None)
    assert rep["min_stable_fraction"] == 1.0 and rep["fragile_phrases"] == []


def test_no_contested_phrases():
    rep = analyse([SINGLE, NONE])
    assert rep["n_contested"] == 0 and rep["min_stable_fraction"] is None


def test_cli_with_weights_file_and_errors(tmp_path, capsys):
    r = tmp_path / "r.json"; r.write_text(json.dumps([FRAGILE, STABLE]))
    w = tmp_path / "w.json"
    w.write_text(json.dumps({"weights_to_use": {"semantic": 1.0, "singability": 0.9},
                             "standardizer": {"mu": {"semantic": 0.575, "singability": 0.575},
                                              "sd": {"semantic": 0.3, "singability": 0.3}}}))
    out = tmp_path / "o.json"
    assert main([str(r), "--weights", str(w), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "standardizer: provided" in text and "fragile phrases" in text
    assert json.load(open(out))["base_weights"]["singability"] == 0.9
    (tmp_path / "e.json").write_text("[]")
    assert main([str(tmp_path / "e.json")]) == 1 and main([str(tmp_path / "missing.json")]) == 1


def test_runs_on_real_runner_output(tmp_path):
    import csi.cli.run_manifest as rm
    m = tmp_path / "m.json"
    m.write_text(json.dumps([{"id": "a", "lang": "es", "durs": [0.5] * 6, "weights": [1, .25, .5, .25, .8, .25],
                              "candidates": ["Nunca te dejaré", "Jamás te dejaré yo", "Siempre te querré", "Te quiero mucho"]}]))
    assert rm.main([str(m), "--out", str(tmp_path / "r.json")]) == 0
    rep = analyse(json.load(open(tmp_path / "r.json")))
    assert rep["n_phrases"] == 1 and "singability" in rep["dimensions_used"]
