import csv, json
import numpy as np
import pytest
from _synth import synth, truth_track, add_noise
from csi.audio import write_wav
from csi.f0 import F0Track, save_f0_csv, yin_f0
from csi.phase0 import main, gate_g1, gate_g2, gate_g3, criterion, overall, THRESHOLDS

SR = 16000
NOTES = [(0.2, 0.8, 60), (0.8, 1.4, 64), (1.5, 2.2, 67), (2.4, 3.0, 72)]


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def test_criterion_and_overall():
    assert criterion(0.9, ">=", 0.85)["status"] == "pass" and criterion(0.8, ">=", 0.85)["status"] == "fail"
    assert criterion(0.06, "<=", 0.05)["status"] == "fail" and criterion(None, "<=", 1)["status"] == "missing"
    assert criterion(float("nan"), "<=", 1)["status"] == "missing"
    assert overall({"a": {"status": "pass"}, "b": {"status": "missing"}}) == "incomplete"
    assert overall({"a": {"status": "fail"}, "b": {"status": "missing"}}) == "fail"


def make_g2(tmp_path, snr_list):
    rows = []
    for i, snr in enumerate(snr_list):
        x, f, a = synth(NOTES); t, ref = truth_track(f, a, SR)
        y = x if snr is None else add_noise(x, snr)
        save_f0_csv(F0Track(t, ref, (ref > 0).astype(float)), tmp_path / f"ref{i}.csv")
        save_f0_csv(yin_f0(y, SR), tmp_path / f"est{i}.csv")
        rows.append([f"s{i}", f"ref{i}.csv", f"est{i}.csv", "" if snr is None or snr >= 10 else "bleed"])
    write_csv(tmp_path / "pairs.csv", ["song_id", "ref_f0", "est_f0", "cause"], rows)
    return tmp_path / "pairs.csv"


def test_g2_pass_and_fail(tmp_path, capsys):
    ok = gate_g2(make_g2(tmp_path, [None, 20, 10]), THRESHOLDS["g2"])
    assert ok["overall"] == "pass" and ok["n_songs"] == 3 and ok["songs_below_threshold"] == []
    bad = gate_g2(make_g2(tmp_path, [None, 5, 5]), THRESHOLDS["g2"])          # 5 dB white noise breaks YIN
    assert bad["overall"] == "fail" and {s["cause"] for s in bad["songs_below_threshold"]} == {"bleed"}
    out = tmp_path / "g2.json"
    assert main(["g2", str(tmp_path / "pairs.csv"), "--out", str(out)]) == 0
    assert "Gate G2: FAIL" in capsys.readouterr().out and json.load(open(out))["thresholds"]["min_rpa"] == 0.85


def test_g2_threshold_override_and_errors(tmp_path, capsys):
    p = make_g2(tmp_path, [None, 5])
    th = tmp_path / "th.json"; th.write_text(json.dumps({"g2": {"min_rpa": 0.2, "max_octave_error": 0.9}}))
    assert main(["g2", str(p), "--thresholds", str(th)]) == 0
    assert "Gate G2: PASS" in capsys.readouterr().out
    write_csv(tmp_path / "bad.csv", ["song_id"], [["x"]])
    assert main(["g2", str(tmp_path / "bad.csv")]) == 1 and "missing columns" in capsys.readouterr().err
    assert main(["g2", str(tmp_path / "nope.csv")]) == 1


def test_g3_boundaries_and_confidence(tmp_path):
    rng = np.random.default_rng(0)
    ref = np.sort(rng.uniform(0, 60, 200)); err = rng.normal(0, 0.02, 200)
    err[:30] = 0.3                                         # 15% gross errors
    conf = np.where(np.arange(200) < 30, 0.2, 0.9)         # ... which the confidence flags catch
    write_csv(tmp_path / "w.csv", ["song_id", "ref_onset", "est_onset", "confidence"],
              [["s", r, r + e, c] for r, e, c in zip(ref, err, conf)])
    rep = gate_g3(tmp_path / "w.csv", THRESHOLDS["g3"])
    assert rep["criteria"]["bad_boundaries_flagged"]["value"] == 1.0 and rep["n_bad_boundaries"] == 30
    assert rep["criteria"]["median_error_s"]["status"] == "pass"
    assert rep["criteria"]["p90_error_s"]["status"] == "fail"          # 15% of errors are 0.3 s, so the 90th percentile is one of them
    # uninformative confidence: same errors, constant confidence
    write_csv(tmp_path / "w2.csv", ["song_id", "ref_onset", "est_onset", "confidence"],
              [["s", r, r + e, 0.9] for r, e in zip(ref, err)])
    assert gate_g3(tmp_path / "w2.csv", THRESHOLDS["g3"])["criteria"]["bad_boundaries_flagged"]["status"] == "fail"
    # no confidence column -> that criterion is missing and the gate cannot pass
    write_csv(tmp_path / "w3.csv", ["song_id", "ref_onset", "est_onset"], [["s", r, r + 0.01] for r in ref])
    r3 = gate_g3(tmp_path / "w3.csv", THRESHOLDS["g3"])
    assert r3["criteria"]["bad_boundaries_flagged"]["status"] == "missing" and r3["overall"] == "incomplete"


def clips(tmp_path, a1_cer=0.12, a1_int=4.0, a1_cents=30):
    rows = []
    for k in range(10):
        rows.append(["REF", f"c{k}", 0.05, 4.8, 10])
        rows.append(["A1", f"c{k}", a1_cer, a1_int, a1_cents])
        rows.append(["A2", f"c{k}", 0.40, 2.0, 120])
    write_csv(tmp_path / "clips.csv", ["arm", "clip_id", "cer", "intelligibility", "f0_cents"], rows)
    return tmp_path / "clips.csv"


def test_g1_arms(tmp_path):
    rep = gate_g1(clips(tmp_path), THRESHOLDS["g1"])
    assert rep["arms"]["A1"]["overall"] == "incomplete"            # alpha needs the ratings file; never "pass" silently
    assert rep["arms"]["A2"]["overall"] == "fail" and rep["overall"] == "incomplete" and rep["passing_arms"] == []
    rep2 = gate_g1(clips(tmp_path, a1_cer=0.30), THRESHOLDS["g1"])
    assert rep2["arms"]["A1"]["criteria"]["cer_over_ref"]["status"] == "fail" and rep2["arms"]["A1"]["overall"] == "fail"


def test_g1_with_ratings_and_alpha(tmp_path):
    rng = np.random.default_rng(1)
    rows = []
    for arm, mu in (("A1", 4.2), ("A2", 2.0)):
        for k in range(12):
            base = np.clip(mu + rng.normal(0, 0.6), 1, 5)
            for r in range(3):
                rows.append([arm, f"c{k}", f"r{r}", float(np.clip(round(base + rng.normal(0, 0.3)), 1, 5))])
    write_csv(tmp_path / "ratings.csv", ["arm", "clip_id", "rater_id", "rating"], rows)
    rep = gate_g1(clips(tmp_path), THRESHOLDS["g1"], tmp_path / "ratings.csv")
    a1 = rep["arms"]["A1"]["criteria"]
    assert a1["rater_alpha"]["status"] == "pass" and a1["mean_intelligibility"]["status"] == "pass"
    assert rep["arms"]["A1"]["overall"] == "pass" and rep["passing_arms"] == ["A1"] and rep["overall"] == "pass"
    assert rep["arms"]["A2"]["overall"] == "fail"


def test_g1_requires_ref_arm(tmp_path):
    write_csv(tmp_path / "c.csv", ["arm", "clip_id", "cer"], [["A1", "c", 0.1]])
    assert main(["g1", str(tmp_path / "c.csv")]) == 1


def test_f0_and_notes_commands_end_to_end(tmp_path, capsys):
    x, _, _ = synth([(0.2, 0.6, 60), (0.6, 1.0, 62), (1.0, 1.4, 64), (1.4, 1.8, 65), (1.8, 2.2, 67)])
    write_wav(tmp_path / "s.wav", x, SR)
    assert main(["f0", str(tmp_path / "s.wav"), "--out", str(tmp_path / "s_f0.csv")]) == 0
    assert main(["notes", str(tmp_path / "s_f0.csv"), "--out", str(tmp_path / "n.json"), "--tempo", "100"]) == 0
    doc = json.load(open(tmp_path / "n.json"))
    assert [round(n["pitch_midi"]) for n in doc["stir_notes"]] == [60, 62, 64, 65, 67]
    assert len(doc["manifest_items"]) == 1 and len(doc["provenance"][0]["input_hashes"][0]) == 64
    items = doc["manifest_items"]; items[0]["candidates"] = ["Te quiero mucho"]
    (tmp_path / "m.json").write_text(json.dumps(items))
    import csi.cli.run_manifest as rm
    assert rm.main([str(tmp_path / "m.json"), "--out", str(tmp_path / "r.json")]) == 0


def test_g3_zero_bad_boundaries_passes(tmp_path):
    rows = [["s", i * 0.5, i * 0.5 + 0.01, 0.95] for i in range(20)]
    write_csv(tmp_path / "good.csv", ["song_id", "ref_onset", "est_onset", "confidence"], rows)
    rep = gate_g3(tmp_path / "good.csv", THRESHOLDS["g3"])
    assert rep["n_bad_boundaries"] == 0
    assert rep["criteria"]["bad_boundaries_flagged"]["status"] == "pass"
    assert rep["overall"] == "pass"
