#!/usr/bin/env python3
"""Sample informative candidate pairs from run_manifest.py output and export blinded rater sheets.

Pairs are drawn within a phrase among candidates that passed the hard filters, stratified by
score distance (small / medium / large gap) so the sheet contains both close calls and clear
cases. A/B order is randomized. Raters never see scores or systems.

Outputs:
  <outdir>/rater_<k>.csv   blinded sheet (fill the 'preference' column with A, B or tie)
  <outdir>/pairs_key.json  private key: pair_id -> phrase, texts, score vectors (do NOT give to raters)

Usage:
  csi-pairs results.json --manifest manifest.json --outdir pairs --raters 3 \
      --max-per-phrase 6 --seed 0
"""
import sys, json, csv, random, argparse, itertools
from pathlib import Path
import numpy as np

DIMS = ["semantic", "singability", "phonetic", "prosody", "naturalness"]
LIVE = ("ranked", "selected", "escalated")


def vec(scores):
    return np.array([np.nan if scores.get(d) is None else scores[d] for d in DIMS], float)


def gap(a, b):
    d = vec(a) - vec(b)
    d = d[~np.isnan(d)]
    return float(np.linalg.norm(d)) if d.size else 0.0


def sample_pairs(results, max_per_phrase, rng):
    allp = []
    for r in results:
        live = [rec for rec in r["records"] if rec["status"] in LIVE]
        cand = [(a, b, gap(a["scores"], b["scores"])) for a, b in itertools.combinations(live, 2)
                if a["text"] != b["text"]]
        if not cand:
            continue
        cand.sort(key=lambda x: x[2])
        n = len(cand)
        strata = [cand[: n // 3 or 1], cand[n // 3: 2 * n // 3] or cand, cand[2 * n // 3:] or cand]
        picked, seen = [], set()
        i = 0
        while len(picked) < min(max_per_phrase, n) and i < 3 * max_per_phrase:
            pool = strata[i % 3]
            x = rng.choice(pool)
            key = (x[0]["text"], x[1]["text"])
            if key not in seen:
                seen.add(key); picked.append(x)
            i += 1
        allp.extend((r["id"], a, b, g) for a, b, g in picked)
    return allp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results"); ap.add_argument("--manifest"); ap.add_argument("--outdir", default="pairs")
    ap.add_argument("--raters", type=int, default=3); ap.add_argument("--max-per-phrase", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    results = json.load(open(a.results))
    src = {}
    if a.manifest:
        src = {it["id"]: it.get("src", "") for it in json.load(open(a.manifest))}
    pairs = sample_pairs(results, a.max_per_phrase, rng)
    if not pairs:
        print("no pairs: need >= 2 distinct hard-filter survivors in some phrase", file=sys.stderr); return 1
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    key, rows = {}, []
    for k, (pid, x, y, g) in enumerate(pairs, 1):
        if rng.random() < 0.5:
            x, y = y, x
        pair_id = f"pair{k:04d}"
        rows.append({"pair_id": pair_id, "source": src.get(pid, ""), "option_A": x["text"], "option_B": y["text"]})
        key[pair_id] = {"phrase_id": pid, "A": x["text"], "B": y["text"], "scores_A": x["scores"],
                        "scores_B": y["scores"], "gap": g}
    json.dump(key, open(out / "pairs_key.json", "w"), ensure_ascii=False, indent=1)
    for r in range(1, a.raters + 1):
        order = rows[:]; random.Random(a.seed + r).shuffle(order)
        with open(out / f"rater_{r}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["pair_id", "source", "option_A", "option_B", "preference", "notes"])
            w.writeheader()
            for row in order:
                w.writerow({**row, "preference": "", "notes": ""})
    print(f"{len(pairs)} pairs over {len({p[0] for p in pairs})} phrases -> {out}/ ({a.raters} rater sheets)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
