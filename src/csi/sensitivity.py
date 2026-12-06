"""Lambda-sensitivity of MLCE selection, computed offline from a `csi-run` results file.

For each weighting scheme (the base weights, equal weights, and every dimension scaled by 0.5 and
1.5) the top candidate per phrase is recomputed from the STORED scores, and compared with the base
selection. No regeneration or API calls are needed. Phrases with fewer than two hard-filter survivors
are trivially stable and excluded from the denominators.

    csi-sensitivity results.json --weights weights.json --out sensitivity.json

Selection stability says how much the pipeline's output depends on the weights; it does not say
which weights are better. That is what the pairwise human preferences (csi-ratings) are for.
"""
from __future__ import annotations
import argparse, json, sys
import numpy as np

DIMS = ["semantic", "singability", "phonetic", "prosody", "naturalness"]
LIVE = ("ranked", "selected", "escalated")


def _live(phrase):
    return [r for r in phrase["records"] if r["status"] in LIVE and r.get("scores")]


def pooled_standardizer(results):
    mu, sd = {}, {}
    for d in DIMS:
        v = [r["scores"][d] for p in results for r in _live(p) if r["scores"].get(d) is not None]
        if len(v) >= 2 and np.std(v) > 0:
            mu[d], sd[d] = float(np.mean(v)), float(np.std(v))
    return mu, sd


def select(phrase, weights, mu, sd):
    """Index (into the phrase's live candidates) of the top candidate, ties broken by input order."""
    live = _live(phrase)
    tot = []
    for r in live:
        t = 0.0
        for d in DIMS:
            s = r["scores"].get(d)
            if s is not None and d in sd:
                t += weights.get(d, 0.0) * (s - mu[d]) / sd[d]
        tot.append(t)
    return int(np.argmax(tot)), live


def schemes(base, dims):
    out = {"base": dict(base)}
    if any(abs(base.get(d, 0) - 1.0) > 1e-9 for d in dims):
        out["equal"] = {d: 1.0 for d in DIMS}
    for d in dims:
        for f in (0.5, 1.5):
            w = dict(base); w[d] = base.get(d, 0.0) * f
            out[f"{d} x{f}"] = w
    return out


def analyse(results, weights=None, standardizer=None, fragile_frac=0.25):
    mu, sd = (standardizer["mu"], standardizer["sd"]) if standardizer else pooled_standardizer(results)
    dims = [d for d in DIMS if d in sd]
    base = {d: 1.0 for d in DIMS} if weights is None else {d: float(weights.get(d, 0.0)) for d in DIMS}
    contested = [p for p in results if len(_live(p)) >= 2]
    sch = schemes(base, dims)
    ref = {p["id"]: (lambda i, l: l[i]["text"])(*select(p, base, mu, sd)) for p in contested}
    report = {"n_phrases": len(results), "n_contested": len(contested), "dimensions_used": dims,
              "standardizer": "provided" if standardizer else "pooled over all surviving candidates",
              "base_weights": base, "schemes": {}, "fragile_phrases": []}
    changed_by = {p["id"]: [] for p in contested}
    for name, w in sch.items():
        if name == "base":
            continue
        changed = []
        for p in contested:
            i, live = select(p, w, mu, sd)
            if live[i]["text"] != ref[p["id"]]:
                changed.append(p["id"]); changed_by[p["id"]].append(name)
        report["schemes"][name] = {"changed": len(changed),
                                   "stable_fraction": 1.0 - len(changed) / len(contested) if contested else None,
                                   "changed_phrases": changed}
    fr = [s["stable_fraction"] for s in report["schemes"].values() if s["stable_fraction"] is not None]
    report["min_stable_fraction"] = min(fr) if fr else None
    n_s = len(report["schemes"])
    report["fragile_phrases"] = [{"id": k, "changes_under": v} for k, v in changed_by.items()
                                 if n_s and len(v) / n_s >= fragile_frac]
    return report


def render(rep):
    lines = [f"{rep['n_contested']} of {rep['n_phrases']} phrases have 2+ surviving candidates "
             f"(standardizer: {rep['standardizer']}); dimensions: {', '.join(rep['dimensions_used']) or 'none'}"]
    for name, s in rep["schemes"].items():
        sf = "n/a" if s["stable_fraction"] is None else f"{s['stable_fraction']:.0%}"
        lines.append(f"  {name:20s} stable {sf:>5s}  ({s['changed']} changed)")
    if rep["min_stable_fraction"] is not None:
        lines.append(f"worst-case stability: {rep['min_stable_fraction']:.0%}")
    if rep["fragile_phrases"]:
        lines.append("fragile phrases (selection flips under >= 25% of schemes): " +
                     ", ".join(p["id"] for p in rep["fragile_phrases"]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Selection stability of MLCE under weight changes")
    ap.add_argument("results"); ap.add_argument("--weights"); ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        results = json.load(open(a.results))
        wj = json.load(open(a.weights)) if a.weights else None
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr); return 1
    if not results:
        print("error: results file is empty", file=sys.stderr); return 1
    rep = analyse(results, wj["weights_to_use"] if wj else None, wj.get("standardizer") if wj else None)
    print(render(rep))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
