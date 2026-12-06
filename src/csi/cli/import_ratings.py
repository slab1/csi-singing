#!/usr/bin/env python3
"""Import completed rater sheets, fit MLCE lambda weights, and decide fitted vs equal weights.

Steps: validate sheets -> majority preference per pair (ties dropped) -> z-score each dimension
(parameters saved) -> phrase-grouped 80/20 split -> fit on train (Bradley-Terry-style logistic with
bootstrap CIs) -> compare with equal weights on HELD-OUT pairs -> write weights.json.
Fitted weights are used only if they beat equal weights on held-out accuracy AND log-loss.

Usage:
  csi-ratings pairs/pairs_key.json pairs/rater_1.csv pairs/rater_2.csv pairs/rater_3.csv --out weights.json
"""
import sys, json, csv, argparse, random
import numpy as np
from csi.bradley_terry import fit_lambdas

DIMS = ["semantic", "singability", "phonetic", "prosody", "naturalness"]


def read_sheet(path, key):
    votes, errs = {}, []
    for i, row in enumerate(csv.DictReader(open(path)), 2):
        pid, pref = row["pair_id"].strip(), row["preference"].strip().lower()
        if pid not in key:
            errs.append(f"{path}:{i} unknown pair_id {pid}"); continue
        if pref == "":
            continue                                  # unrated: allowed, counted as missing
        if pref not in ("a", "b", "tie"):
            errs.append(f"{path}:{i} preference must be A, B or tie (got '{row['preference']}')"); continue
        votes[pid] = pref
    return votes, errs


def majority(per_rater):
    out, agree_all, n_multi = {}, 0, 0
    pids = set().union(*[set(v) for v in per_rater])
    for pid in pids:
        vs = [v[pid] for v in per_rater if pid in v and v[pid] != "tie"]
        if not vs:
            continue
        a, b = vs.count("a"), vs.count("b")
        if a == b:
            continue                                  # split decision: drop
        out[pid] = 1.0 if a > b else 0.0
        if len(vs) > 1:
            n_multi += 1; agree_all += (a == 0 or b == 0)
    return out, (agree_all / n_multi if n_multi else float("nan"))


def pairwise_agreement(per_rater):
    tot = agree = 0
    for i in range(len(per_rater)):
        for j in range(i + 1, len(per_rater)):
            for pid in set(per_rater[i]) & set(per_rater[j]):
                tot += 1; agree += per_rater[i][pid] == per_rater[j][pid]
    return agree / tot if tot else float("nan")


def logloss_acc(X, y, w, scale=1.0):
    z = np.clip(scale * (X @ w), -30, 30); p = 1 / (1 + np.exp(-z))
    ll = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
    return float(ll), float(np.mean((p > 0.5) == (y == 1)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("key"); ap.add_argument("sheets", nargs="+")
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-pairs", type=int, default=100)
    a = ap.parse_args(argv)
    key = json.load(open(a.key))
    per, errs = [], []
    for s in a.sheets:
        v, e = read_sheet(s, key); per.append(v); errs += e
    if errs:
        print("\n".join(errs[:20]), file=sys.stderr); return 1

    pref, all_agree = majority(per)
    pw_agree = pairwise_agreement([{k: (1 if x == "a" else 0) for k, x in v.items() if x != "tie"} for v in per])
    pids = [p for p in key if p in pref]
    if len(pids) < 20:
        print(f"only {len(pids)} usable pairs: too few to fit", file=sys.stderr); return 1

    # dimension availability and z-scoring over all candidates seen in the key
    vals = {d: [] for d in DIMS}
    for p in key.values():
        for s in (p["scores_A"], p["scores_B"]):
            for d in DIMS:
                if s.get(d) is not None:
                    vals[d].append(s[d])
    n_cands = 2 * len(key)
    dims = [d for d in DIMS if len(vals[d]) >= 0.8 * n_cands and np.std(vals[d]) > 0]
    dropped = [d for d in DIMS if d not in dims]
    mu = {d: float(np.mean(vals[d])) for d in dims}; sd = {d: float(np.std(vals[d])) for d in dims}
    z = lambda s, d: 0.0 if s.get(d) is None else (s[d] - mu[d]) / sd[d]
    X = np.array([[z(key[p]["scores_A"], d) - z(key[p]["scores_B"], d) for d in dims] for p in pids])
    y = np.array([pref[p] for p in pids])
    groups = [key[p]["phrase_id"] for p in pids]

    ug = sorted(set(groups)); random.Random(a.seed).shuffle(ug)
    held = set(ug[: max(1, len(ug) // 5)])
    te = np.array([g in held for g in groups]); tr = ~te
    fit = fit_lambdas(X[tr], y[tr], seed=a.seed)
    w = fit["weights_raw"]
    eq = np.ones(len(dims))
    s1 = fit_lambdas(X[tr] @ eq[:, None], y[tr], n_boot=2, seed=a.seed)["weights_raw"][0]  # scale for equal weights
    ll_f, acc_f = logloss_acc(X[te], y[te], w)
    ll_e, acc_e = logloss_acc(X[te], y[te], eq, scale=s1)
    use_fitted = bool(ll_f < ll_e and acc_f >= acc_e)
    final = fit_lambdas(X, y, seed=a.seed)           # refit on all pairs for the reported weights

    report = {
        "dims": dims, "dropped_dims": dropped, "n_pairs_used": len(pids), "n_phrases": len(ug),
        "pairwise_rater_agreement": pw_agree, "all_raters_agree_on_pair": all_agree,
        "heldout": {"n_pairs": int(te.sum()), "fitted": {"logloss": ll_f, "acc": acc_f},
                    "equal_weights": {"logloss": ll_e, "acc": acc_e}},
        "use_fitted": use_fitted,
        "weights_raw": dict(zip(dims, map(float, final["weights_raw"]))),
        "weights_l1": dict(zip(dims, map(float, final["weights_l1"]))),
        "ci95_low": dict(zip(dims, map(float, final["ci95_low"]))),
        "ci95_high": dict(zip(dims, map(float, final["ci95_high"]))),
        "weights_to_use": dict(zip(dims, map(float, final["weights_raw"] if use_fitted else eq))),
        "standardizer": {"mu": mu, "sd": sd},
        "warnings": ([f"only {len(pids)} pairs (< {a.min_pairs}): wide CIs expected"] if len(pids) < a.min_pairs else [])
                    + ([f"low rater agreement ({pw_agree:.2f}): collect more ratings before trusting weights"]
                       if pw_agree == pw_agree and pw_agree < 0.7 else []),
    }
    json.dump(report, open(a.out, "w"), indent=2)
    print(f"{len(pids)} pairs, held-out acc fitted {acc_f:.2f} vs equal {acc_e:.2f}, logloss {ll_f:.3f} vs {ll_e:.3f} "
          f"-> {'FITTED' if use_fitted else 'EQUAL'} weights; rater agreement {pw_agree:.2f}")
    for w_ in report["warnings"]:
        print("warning:", w_)
    return 0


if __name__ == "__main__":
    sys.exit(main())
