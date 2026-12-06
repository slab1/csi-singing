"""Phase 0 toolbox: audio -> F0 -> notes, and the pass/fail evaluators for gates G1, G2, G3.

    csi-phase0 f0 song.wav --out song_f0.csv
    csi-phase0 notes song_f0.csv --out song_notes.json --tempo 96 --lang es
    csi-phase0 g2 pairs.csv --out g2.json        # pairs.csv: song_id,ref_f0,est_f0[,cause]
    csi-phase0 g3 words.csv --out g3.json        # words.csv: song_id,ref_onset,est_onset[,confidence]
    csi-phase0 g1 clips.csv [--ratings r.csv] --out g1.json
                                                 # clips.csv: arm,clip_id,cer[,intelligibility,f0_cents]

Thresholds default to the proposed values in docs/CSI_Phase0_Protocol.md. They must be frozen in the
pre-registration BEFORE running; pass the frozen file with --thresholds (a JSON that overrides any key)
and keep it with the report. A criterion with no data is reported "missing" and the gate "incomplete",
never "pass".
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from csi.metrics import (f0_metrics, boundary_error_stats, confidence_informativeness, krippendorff_alpha_interval)
from csi.f0 import load_f0, resample_track, save_f0_csv, yin_f0
from csi.audio import load_wav
from csi import notes as notes_mod

THRESHOLDS = {
    "g1": {"max_cer_over_ref": 0.10, "min_intelligibility": 3.5, "max_median_f0_cents": 50.0, "min_alpha": 0.5},
    "g2": {"min_rpa": 0.85, "max_octave_error": 0.05},
    "g3": {"max_median_s": 0.05, "max_p90_s": 0.15, "min_bad_caught": 0.80, "bad_error_s": 0.15, "flag_below": 0.5},
}


def _merge(base, over):
    out = json.loads(json.dumps(base))
    for gate, d in (over or {}).items():
        out.setdefault(gate, {}).update(d)
    return out


def criterion(value, op, threshold):
    """{'value', 'threshold', 'op', 'status'} with status pass / fail / missing."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        status = "missing"
    else:
        status = "pass" if (value >= threshold if op == ">=" else value <= threshold) else "fail"
    return {"value": None if status == "missing" else float(value), "op": op, "threshold": threshold, "status": status}


def overall(criteria):
    st = [c["status"] for c in criteria.values()]
    return "fail" if "fail" in st else ("incomplete" if "missing" in st else "pass")


def _rows(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    if not rows:
        raise ValueError(f"{path}: no data rows")
    return rows


def _need(rows, cols, path):
    missing = [c for c in cols if c not in rows[0]]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- G2
def gate_g2(pairs_csv, th):
    rows = _rows(pairs_csv); _need(rows, ["song_id", "ref_f0", "est_f0"], pairs_csv)
    base = Path(pairs_csv).resolve().parent
    per, fails = [], []
    for r in rows:
        hop = _num(r.get("hop_s"))
        ref, est = load_f0(base / r["ref_f0"], hop), load_f0(base / r["est_f0"], hop)
        m = f0_metrics(ref.f0, resample_track(est, ref.times).f0)
        per.append({"song_id": r["song_id"], **m})
        if m["rpa"] < th["min_rpa"] or m["octave_error_rate"] > th["max_octave_error"]:
            fails.append({"song_id": r["song_id"], "rpa": m["rpa"], "octave_error_rate": m["octave_error_rate"],
                          "cause": r.get("cause") or "unlabelled"})
    mean = lambda k: float(np.mean([p[k] for p in per]))
    crit = {"mean_rpa": criterion(mean("rpa"), ">=", th["min_rpa"]),
            "mean_octave_error_rate": criterion(mean("octave_error_rate"), "<=", th["max_octave_error"])}
    return {"gate": "G2", "n_songs": len(per), "criteria": crit, "overall": overall(crit),
            "per_song": per, "songs_below_threshold": fails}


# ---------------------------------------------------------------- G3
def gate_g3(words_csv, th):
    rows = _rows(words_csv); _need(rows, ["song_id", "ref_onset", "est_onset"], words_csv)
    ref = np.array([float(r["ref_onset"]) for r in rows]); est = np.array([float(r["est_onset"]) for r in rows])
    st = boundary_error_stats(ref, est)
    conf = [_num(r.get("confidence")) for r in rows]
    have_conf = all(c is not None for c in conf)
    if have_conf:
        inf = confidence_informativeness(np.abs(est - ref), conf, th["bad_error_s"], th["flag_below"])
        bad_caught_val = 1.0 if inf["n_bad"] == 0 else inf["bad_caught"]
    else:
        inf = {"bad_caught": None, "n_bad": None}
        bad_caught_val = None
    crit = {"median_error_s": criterion(st["median"], "<=", th["max_median_s"]),
            "p90_error_s": criterion(st["p90"], "<=", th["max_p90_s"]),
            "bad_boundaries_flagged": criterion(bad_caught_val, ">=", th["min_bad_caught"])}
    return {"gate": "G3", "n_words": st["n"], "n_bad_boundaries": inf["n_bad"], "criteria": crit, "overall": overall(crit)}


# ---------------------------------------------------------------- G1
def gate_g1(clips_csv, th, ratings_csv=None):
    rows = _rows(clips_csv); _need(rows, ["arm", "clip_id", "cer"], clips_csv)
    arms = sorted({r["arm"] for r in rows})
    if "REF" not in arms:
        raise ValueError(f"{clips_csv}: needs an arm named REF (real recordings) as the baseline")
    rating = {}
    if ratings_csv:
        rr = _rows(ratings_csv); _need(rr, ["arm", "clip_id", "rater_id", "rating"], ratings_csv)
        for arm in sorted({r["arm"] for r in rr}):
            sub = [r for r in rr if r["arm"] == arm]
            raters, clips = sorted({r["rater_id"] for r in sub}), sorted({r["clip_id"] for r in sub})
            m = np.full((len(raters), len(clips)), np.nan)
            for r in sub:
                m[raters.index(r["rater_id"]), clips.index(r["clip_id"])] = float(r["rating"])
            rating[arm] = {"mean": float(np.nanmean(m)),
                           "alpha": float(krippendorff_alpha_interval(m)) if len(raters) > 1 else None}
    ref_cer = float(np.mean([float(r["cer"]) for r in rows if r["arm"] == "REF" and _num(r["cer"]) is not None]))
    out = {"gate": "G1", "ref_cer": ref_cer, "arms": {}}
    for arm in [a for a in arms if a != "REF"]:
        sub = [r for r in rows if r["arm"] == arm]
        cers = [_num(r["cer"]) for r in sub if _num(r["cer"]) is not None]
        f0s = [_num(r.get("f0_cents")) for r in sub if _num(r.get("f0_cents")) is not None]
        if arm in rating:
            intel, alpha = rating[arm]["mean"], rating[arm]["alpha"]
        else:
            iv = [_num(r.get("intelligibility")) for r in sub if _num(r.get("intelligibility")) is not None]
            intel, alpha = (float(np.mean(iv)) if iv else None), None
        crit = {"cer_over_ref": criterion(float(np.mean(cers)) - ref_cer if cers else None, "<=", th["max_cer_over_ref"]),
                "mean_intelligibility": criterion(intel, ">=", th["min_intelligibility"]),
                "median_f0_error_cents": criterion(float(np.median(f0s)) if f0s else None, "<=", th["max_median_f0_cents"]),
                "rater_alpha": criterion(alpha, ">=", th["min_alpha"])}
        out["arms"][arm] = {"n_clips": len(sub), "criteria": crit, "overall": overall(crit)}
    passing = [a for a, v in out["arms"].items() if v["overall"] == "pass"]
    out["overall"] = "pass" if passing else ("incomplete" if any(v["overall"] == "incomplete" for v in out["arms"].values()) else "fail")
    out["passing_arms"] = passing
    return out


# ---------------------------------------------------------------- reporting + CLI
def render(rep):
    lines = [f"Gate {rep['gate']}: {rep['overall'].upper()}"]

    def block(title, crit):
        lines.append(f"  {title}")
        for k, c in crit.items():
            v = "n/a" if c["value"] is None else f"{c['value']:.4g}"
            lines.append(f"    {k:26s} {v:>9s} {c['op']} {c['threshold']:<7g} {c['status']}")
    if "arms" in rep:
        lines.append(f"  REF CER {rep['ref_cer']:.3f}")
        for a, v in rep["arms"].items():
            block(f"arm {a} ({v['n_clips']} clips): {v['overall']}", v["criteria"])
    else:
        block("criteria", rep["criteria"])
    for s in rep.get("songs_below_threshold", []):
        lines.append(f"  below threshold: {s['song_id']} rpa={s['rpa']:.2f} oct={s['octave_error_rate']:.2f} cause={s['cause']}")
    return "\n".join(lines)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 0 toolbox: F0, notes, and gate evaluators")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("f0", help="wav -> F0 csv (YIN baseline)")
    f.add_argument("wav"); f.add_argument("--out", required=True)
    f.add_argument("--sr", type=int, default=16000); f.add_argument("--hop", type=float, default=0.01)
    f.add_argument("--fmin", type=float, default=65.0); f.add_argument("--fmax", type=float, default=1000.0)
    n = sub.add_parser("notes", help="F0 csv/npy -> STIR notes + run_manifest items")
    n.add_argument("f0"); n.add_argument("--out", required=True); n.add_argument("--hop", type=float)
    n.add_argument("--tempo", type=float); n.add_argument("--downbeat", type=float, default=0.0)
    n.add_argument("--phrase-gap", type=float, default=0.6); n.add_argument("--lang", default="es")
    n.add_argument("--jump-cents", type=float, default=80.0); n.add_argument("--min-note", type=float, default=0.08)
    for g, h in (("g1", "intelligibility gate"), ("g2", "separation + pitch gate"), ("g3", "alignment gate")):
        s = sub.add_parser(g, help=h)
        s.add_argument("table"); s.add_argument("--out"); s.add_argument("--thresholds")
        if g == "g1":
            s.add_argument("--ratings")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "f0":
            x, sr = load_wav(a.wav, a.sr)
            tr = yin_f0(x, sr, a.hop, a.fmin, a.fmax)
            save_f0_csv(tr, a.out)
            print(f"{len(tr.f0)} frames, {tr.voiced.mean():.0%} voiced -> {a.out}")
            return 0
        if a.cmd == "notes":
            tr = load_f0(a.f0, a.hop)
            params = {"jump_cents": a.jump_cents, "min_note_s": a.min_note, "tempo": a.tempo}
            ns = notes_mod.segment_notes(tr, jump_cents=a.jump_cents, min_note_s=a.min_note)
            doc = {"stir_notes": notes_mod.to_stir_notes(ns), "provenance": [notes_mod.provenance(params, _sha(a.f0))],
                   "manifest_items": notes_mod.manifest_items(ns, a.tempo, a.downbeat, phrase_gap_s=a.phrase_gap, lang=a.lang)}
            json.dump(doc, open(a.out, "w"), indent=1)
            print(f"{len(ns)} notes in {len(doc['manifest_items'])} phrases -> {a.out}")
            return 0
        th = _merge(THRESHOLDS, json.load(open(a.thresholds)) if a.thresholds else None)
        if a.cmd == "g2":
            rep = gate_g2(a.table, th["g2"])
        elif a.cmd == "g3":
            rep = gate_g3(a.table, th["g3"])
        else:
            rep = gate_g1(a.table, th["g1"], a.ratings)
        rep["thresholds"] = th[a.cmd]
        print(render(rep))
        if a.out:
            json.dump(rep, open(a.out, "w"), indent=1)
        return 0
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
