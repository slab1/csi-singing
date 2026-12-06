import sys, json, csv, random
import numpy as np
from csi.cli import make_pairs as mp, import_ratings as ir, run_manifest as rm

DIMS = mp.DIMS
TRUE = np.array([2.0, 1.2, 0.0, 0.6, 0.0])


def synth_results(n_phr=90, n_cand=6, seed=0):
    rng = np.random.default_rng(seed); out = []
    for i in range(n_phr):
        recs = []
        for c in range(n_cand):
            sc = {d: float(rng.random()) for d in DIMS}
            recs.append({"text": f"p{i} cand{c}", "status": "ranked", "reasons": [], "scores": sc})
        recs.append({"text": f"p{i} bad", "status": "rejected_hard", "reasons": ["x"], "scores": {}})
        out.append({"id": f"p{i}", "records": recs})
    return out


def fill(sheet_in, key, sheet_out, rng, noise=0.0):
    rows = list(csv.DictReader(open(sheet_in)))
    for r in rows:
        k = key[r["pair_id"]]
        d = np.array([k["scores_A"][x] - k["scores_B"][x] for x in DIMS]) @ TRUE
        p = 1 / (1 + np.exp(-(3 * d + rng.normal(0, noise))))
        r["preference"] = "A" if rng.random() < p else "B"
    with open(sheet_out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


def test_pairs_blinded_and_exclude_rejected(tmp_path):
    rp = tmp_path / "r.json"; rp.write_text(json.dumps(synth_results(10)))
    assert mp.main([str(rp), "--outdir", str(tmp_path / "p"), "--raters", "2"]) == 0
    sheet = (tmp_path / "p" / "rater_1.csv").read_text()
    assert "bad" not in sheet and "score" not in sheet.lower().split("\n")[0]
    key = json.load(open(tmp_path / "p" / "pairs_key.json"))
    assert all(len({v["A"], v["B"]}) == 2 for v in key.values())
    a = [r["pair_id"] for r in csv.DictReader(open(tmp_path / "p" / "rater_1.csv"))]
    b = [r["pair_id"] for r in csv.DictReader(open(tmp_path / "p" / "rater_2.csv"))]
    assert sorted(a) == sorted(b) and a != b                       # same pairs, different order


def test_full_loop_recovers_weights(tmp_path):
    rp = tmp_path / "r.json"; rp.write_text(json.dumps(synth_results(120)))
    mp.main([str(rp), "--outdir", str(tmp_path / "p"), "--raters", "3", "--max-per-phrase", "8"])
    key = json.load(open(tmp_path / "p" / "pairs_key.json"))
    rng = np.random.default_rng(1)
    sheets = []
    for r in (1, 2, 3):
        out = tmp_path / f"done{r}.csv"; fill(tmp_path / "p" / f"rater_{r}.csv", key, out, rng, noise=0.3); sheets.append(str(out))
    wp = tmp_path / "w.json"
    assert ir.main([str(tmp_path / "p" / "pairs_key.json"), *sheets, "--out", str(wp)]) == 0
    w = json.load(open(wp))
    assert w["use_fitted"] is True and w["pairwise_rater_agreement"] > 0.6
    raw = w["weights_raw"]
    assert raw["semantic"] > raw["singability"] > raw["prosody"]          # true order 2.0 > 1.2 > 0.6
    assert abs(raw["phonetic"]) < raw["prosody"] and abs(raw["naturalness"]) < raw["prosody"]   # true weights 0
    assert w["ci95_low"]["semantic"] > w["ci95_high"]["phonetic"]


def test_random_ratings_fall_back_to_equal_weights(tmp_path):
    rp = tmp_path / "r.json"; rp.write_text(json.dumps(synth_results(60)))
    mp.main([str(rp), "--outdir", str(tmp_path / "p"), "--raters", "2", "--max-per-phrase", "6"])
    rng, sheets = random.Random(0), []
    for r in (1, 2):
        rows = list(csv.DictReader(open(tmp_path / "p" / f"rater_{r}.csv")))
        for row in rows: row["preference"] = rng.choice("AB")
        s = tmp_path / f"s{r}.csv"
        with open(s, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
        sheets.append(str(s))
    wp = tmp_path / "w.json"
    assert ir.main([str(tmp_path / "p" / "pairs_key.json"), *sheets, "--out", str(wp)]) == 0
    w = json.load(open(wp))
    assert any("low rater agreement" in x for x in w["warnings"])        # coin-flip raters are flagged
    if not w["use_fitted"]:
        assert set(w["weights_to_use"].values()) == {1.0}                 # equal weights fallback


def test_bad_sheet_rejected(tmp_path, capsys):
    rp = tmp_path / "r.json"; rp.write_text(json.dumps(synth_results(5)))
    mp.main([str(rp), "--outdir", str(tmp_path / "p"), "--raters", "1"])
    rows = list(csv.DictReader(open(tmp_path / "p" / "rater_1.csv"))); rows[0]["preference"] = "maybe"
    s = tmp_path / "s.csv"
    with open(s, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    assert ir.main([str(tmp_path / "p" / "pairs_key.json"), str(s), "--out", str(tmp_path / "w.json")]) == 1
    assert "must be A, B or tie" in capsys.readouterr().err


def test_runner_accepts_weights_file(tmp_path):
    wj = {"weights_to_use": {"singability": 2.0, "phonetic": 0.0, "prosody": 1.0, "semantic": 0.0, "naturalness": 0.0},
          "standardizer": {"mu": {"singability": 0.9, "prosody": 0.5}, "sd": {"singability": 0.1, "prosody": 0.2}}}
    wp = tmp_path / "w.json"; wp.write_text(json.dumps(wj))
    m = tmp_path / "m.json"
    m.write_text(json.dumps([{"id": "a", "lang": "es", "durs": [0.5] * 5, "candidates": ["Te quiero mucho", "Te quiero más"]}]))
    assert rm.main([str(m), "--out", str(tmp_path / "o.json"), "--weights", str(wp)]) == 0
    assert json.load(open(tmp_path / "o.json"))[0]["unfitted_standardizer"] is False
