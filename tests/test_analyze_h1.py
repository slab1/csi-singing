import sys, json
import numpy as np, pandas as pd
from csi.cli import analyze_h1 as an


def synth(n_songs=45, raters=3, effects=None, seed=0, dims=("singability", "meaning"), drop_song=None):
    effects = effects or {"B0": 0.0, "B1": 0.1, "B2": 0.2, "B3": 0.2}   # latent means
    rng = np.random.default_rng(seed); rows = []
    song_eff = rng.normal(0, 0.5, n_songs); rater_eff = rng.normal(0, 0.2, raters)
    for s in range(n_songs):
        for sy, mu in effects.items():
            if drop_song == s and sy == "B1":
                continue
            for dim in dims:
                for r in range(raters):
                    v = 3 + mu + song_eff[s] + rater_eff[r] + rng.normal(0, 0.4)
                    rows.append((f"s{s}", sy, f"r{r}", dim, float(np.clip(np.round(v), 1, 5))))
    return pd.DataFrame(rows, columns=["song_id", "system", "rater_id", "dimension", "rating"])


def run(df, tmp_path, **kw):
    p = tmp_path / "r.csv"; df.to_csv(p, index=False)
    out = tmp_path / "out"
    assert an.main([str(p), "--out", str(out), *kw.get("extra", [])]) == 0
    return json.load(open(out / "results.json")), (out / "report.md").read_text()


def test_holm():
    assert an.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert an.holm([0.5]) == [0.5]
    adj = an.holm([0.001, 0.2, 0.9]); assert adj[0] == 0.003 and max(adj) <= 1.0


def test_detects_real_effect(tmp_path):
    eff = {"B0": 0.0, "B1": 0.1, "B2": 0.3, "B3": 1.0}
    res, md = run(synth(effects=eff), tmp_path)
    c = res["primary"]["comparisons"]["B2"]
    assert c["mean_diff"] > 0.4 and c["p_holm"] < 0.01 and c["ci95"][0] > 0
    assert "SUPPORTED" in res["verdict"][0] and "NOT SUPPORTED" not in res["verdict"][0]
    assert "config sha256" in md and res["config_sha256"]


def test_null_effect_not_supported_and_b1_note(tmp_path):
    eff = {"B0": 0.0, "B1": 0.5, "B2": 0.2, "B3": 0.2}
    res, _ = run(synth(effects=eff, seed=3), tmp_path)
    assert "NOT SUPPORTED" in res["verdict"][0]
    assert any("does not beat B1" in v for v in res["verdict"])      # B1 stronger than B3 -> claim fails


def test_incomplete_songs_dropped_and_reported(tmp_path):
    res, _ = run(synth(n_songs=20, drop_song=4), tmp_path)
    assert res["primary"]["n_songs_dropped_incomplete"] == 1 and res["primary"]["n_songs_complete"] == 19


def test_secondary_agreement_and_mde(tmp_path):
    res, md = run(synth(), tmp_path)
    assert "meaning" in res["secondary"] and res["primary"]["alpha_krippendorff"] > 0.3
    assert 0.3 < res["primary"]["min_detectable_d_at_n"] < 0.6           # ~0.42 for n=45 at 80% power, alpha .05
    assert "Not done here" in md


def test_slices_flag_underpowered(tmp_path):
    df = synth(n_songs=30)
    songs = pd.DataFrame({"song_id": [f"s{i}" for i in range(30)],
                          "tempo_bin": ["slow"] * 25 + ["mid"] * 5})
    sp = tmp_path / "songs.csv"; songs.to_csv(sp, index=False)
    res, md = run(df, tmp_path, extra=["--songs", str(sp)])
    assert res["slices"]["tempo_bin=mid"]["underpowered"] is True
    assert res["slices"]["tempo_bin=slow"]["underpowered"] is False


def test_validation(tmp_path, capsys):
    df = synth(n_songs=5); df.loc[0, "rating"] = 9
    p = tmp_path / "r.csv"; df.to_csv(p, index=False)
    assert an.main([str(p), "--out", str(tmp_path / "o")]) == 1
    assert "1..5" in capsys.readouterr().err


def test_mixed_flag_without_statsmodels_errors_cleanly(tmp_path, monkeypatch, capsys):
    from csi import mixed
    monkeypatch.setattr(mixed, "available", lambda: False)
    df = synth(n_songs=10, effects={"B0": 0.0, "B1": 0.1, "B2": 0.2, "B3": 0.5})
    p = tmp_path / "r.csv"; df.to_csv(p, index=False)
    assert an.main([str(p), "--out", str(tmp_path / "o"), "--mixed"]) == 1
    assert "statsmodels" in capsys.readouterr().err


def test_mixed_model_agrees_with_paired(tmp_path):
    import pytest
    pytest.importorskip("statsmodels")
    df = synth(n_songs=45, effects={"B0": 0.0, "B1": 0.1, "B2": 0.2, "B3": 0.6})
    p = tmp_path / "r.csv"; df.to_csv(p, index=False)
    assert an.main([str(p), "--out", str(tmp_path / "o"), "--mixed"]) == 0
    rep = json.load(open(tmp_path / "o" / "results.json"))
    m = rep["mixed"]["comparisons"]["B0"]
    t = rep["primary"]["comparisons"]["B0"]
    assert abs(m["mean_diff"] - t["mean_diff"]) < 0.15 and m["p_holm"] < 0.05
    assert "Mixed-effects sensitivity" in (tmp_path / "o" / "report.md").read_text()
