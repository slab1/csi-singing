"""CSI Phase 1 evaluation metrics (numpy only; no mir_eval/jiwer needed).

Conventions: F0 in Hz, 0 or NaN = unvoiced. Times in seconds.
"""
from __future__ import annotations
import numpy as np


# ---------- pitch ----------
def _cents(f_est, f_ref):
    return 1200.0 * np.log2(f_est / f_ref)


def f0_metrics(ref_hz, est_hz, tol_cents=50.0):
    """Frame-level F0 metrics. Arrays must share hop/length.

    Returns raw pitch accuracy (RPA), raw chroma accuracy (RCA), octave-error
    rate, voicing recall, voicing false-alarm, median abs cents error.
    """
    ref = np.nan_to_num(np.asarray(ref_hz, float))
    est = np.nan_to_num(np.asarray(est_hz, float))
    if ref.shape != est.shape:
        raise ValueError("ref/est length mismatch")
    rv, ev = ref > 0, est > 0
    both = rv & ev
    out = {
        "voicing_recall": float((rv & ev).sum() / max(rv.sum(), 1)),
        "voicing_false_alarm": float((~rv & ev).sum() / max((~rv).sum(), 1)),
    }
    if both.sum() == 0:
        out.update(rpa=0.0, rca=0.0, octave_error_rate=0.0, median_abs_cents=float("nan"))
        return out
    c = _cents(est[both], ref[both])
    n_ref_voiced = max(rv.sum(), 1)
    out["rpa"] = float((np.abs(c) <= tol_cents).sum() / n_ref_voiced)
    # chroma: fold error into [-600, 600)
    cc = (c + 600.0) % 1200.0 - 600.0
    out["rca"] = float((np.abs(cc) <= tol_cents).sum() / n_ref_voiced)
    # octave error: chroma right, octave wrong
    oct_err = (np.abs(cc) <= tol_cents) & (np.abs(c) > tol_cents)
    out["octave_error_rate"] = float(oct_err.sum() / max(both.sum(), 1))
    out["median_abs_cents"] = float(np.median(np.abs(c)))
    return out


# ---------- note onsets ----------
def onset_f1(ref_onsets, est_onsets, tol=0.05):
    """One-to-one greedy matching within +-tol seconds. Returns P, R, F1."""
    ref = sorted(map(float, ref_onsets))
    est = sorted(map(float, est_onsets))
    used = [False] * len(est)
    tp = 0
    for r in ref:
        best, bj = tol + 1, -1
        for j, e in enumerate(est):
            if used[j]:
                continue
            d = abs(e - r)
            if d <= tol and d < best:
                best, bj = d, j
        if bj >= 0:
            used[bj] = True
            tp += 1
    p = tp / len(est) if est else 0.0
    r_ = tp / len(ref) if ref else 0.0
    f1 = 2 * p * r_ / (p + r_) if (p + r_) else 0.0
    return {"precision": p, "recall": r_, "f1": f1}


# ---------- text error rates ----------
def _edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _norm(s):
    return "".join(ch for ch in s.lower() if ch.isalnum() or ch.isspace()).split()


def wer(ref_text, hyp_text):
    r, h = _norm(ref_text), _norm(hyp_text)
    return _edit_distance(r, h) / max(len(r), 1)


def cer(ref_text, hyp_text):
    r = list("".join(_norm(ref_text)))
    h = list("".join(_norm(hyp_text)))
    return _edit_distance(r, h) / max(len(r), 1)


# ---------- alignment ----------
def boundary_error_stats(ref_t, est_t):
    """Per-word onset errors (seconds), same length/order."""
    e = np.abs(np.asarray(est_t, float) - np.asarray(ref_t, float))
    return {"median": float(np.median(e)), "p90": float(np.percentile(e, 90)), "n": int(e.size)}


def confidence_informativeness(errors, confidences, bad_err=0.15, flag_below=0.5):
    """Fraction of boundaries with error > bad_err that were flagged low-confidence."""
    errors, conf = np.asarray(errors, float), np.asarray(confidences, float)
    bad = errors > bad_err
    if bad.sum() == 0:
        return {"bad_caught": float("nan"), "n_bad": 0}
    return {"bad_caught": float(((conf < flag_below) & bad).sum() / bad.sum()), "n_bad": int(bad.sum())}


# ---------- rater agreement ----------
def krippendorff_alpha_interval(ratings):
    """ratings: 2D array [raters, items], NaN = missing. Interval metric."""
    R = np.asarray(ratings, float)
    vals_per_item = [R[:, i][~np.isnan(R[:, i])] for i in range(R.shape[1])]
    vals_per_item = [v for v in vals_per_item if v.size >= 2]
    n = sum(v.size for v in vals_per_item)
    if n <= 1:
        return float("nan")
    do = sum(((v[:, None] - v[None, :]) ** 2).sum() / (v.size - 1) for v in vals_per_item) / n
    allv = np.concatenate(vals_per_item)
    de = ((allv[:, None] - allv[None, :]) ** 2).sum() / (n * (n - 1))
    return float(1 - do / de) if de > 0 else 1.0
