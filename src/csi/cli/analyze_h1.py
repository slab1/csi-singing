#!/usr/bin/env python3
"""Phase 2 final analysis for H1 (pre-registered plan): B3 (MLCE) vs B0/B1/B2.

Input ratings CSV (long format, one row per rating):
  song_id, system (B0..B3), rater_id, dimension, rating            [+ optional clip_id]
Optional songs CSV for slices: song_id, tempo_bin, density_bin, melisma_heavy

Primary endpoint: per-song mean 'singability' (mean over clips and raters), paired B3 vs each baseline,
paired t-test, Holm-corrected across the 3 comparisons. Songs lacking any of the 4 systems are dropped
(count reported). Secondary endpoints and slices are exploratory: Holm applies within an endpoint only.
Sensitivity: Wilcoxon, and a two-way (song x rater) cluster bootstrap CI. A crossed song+rater mixed model runs
only with --mixed (optional statsmodels; see csi.mixed).

Usage:
  csi-analyze ratings.csv --out report_dir [--songs songs.csv] [--config prereg_config.json]
The effective config is hashed (sha256) into the report; commit the config before unblinding.
"""
import sys, json, hashlib, argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from csi.metrics import krippendorff_alpha_interval

DEFAULT_CONFIG = {
    "primary_dimension": "singability", "secondary_dimensions": ["meaning", "intelligibility", "musicality"],
    "target": "B3", "baselines": ["B0", "B1", "B2"], "alpha": 0.05, "bootstrap_iters": 4000, "seed": 0,
    "power": 0.8, "min_slice_n": 10, "headline_baseline": "B2",
}


def holm(pvals):
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i])); adj[i] = run
    return adj.tolist()


def mde_d(n, alpha, power):
    """Smallest standardized paired effect detectable with n pairs (two-sided t-test)."""
    for d in np.arange(0.05, 3.0, 0.01):
        df = n - 1; tc = stats.t.ppf(1 - alpha / 2, df); nc = d * np.sqrt(n)
        if 1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc) >= power:
            return float(round(d, 2))
    return float("nan")


def song_means(df, dim, systems):
    d = df[(df.dimension == dim) & (df.system.isin(systems))]
    return d.groupby(["song_id", "system"]).rating.mean().unstack("system")


def paired(a, b, alpha):
    """a, b: per-song means (aligned). Returns stats for a - b."""
    diff = (a - b).to_numpy(); n = len(diff)
    sd = diff.std(ddof=1) if n > 1 else float("nan")
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    t = stats.ttest_1samp(diff, 0.0) if n > 1 else None
    tcrit = stats.t.ppf(1 - alpha / 2, n - 1) if n > 1 else float("nan")
    try:
        wp = float(stats.wilcoxon(diff).pvalue) if n > 5 and np.any(diff != 0) else float("nan")
    except ValueError:
        wp = float("nan")
    return {"n": n, "mean_diff": float(diff.mean()) if n else float("nan"),
            "ci95": [float(diff.mean() - tcrit * se), float(diff.mean() + tcrit * se)] if n > 1 else [float("nan")] * 2,
            "d_z": float(diff.mean() / sd) if n > 1 and sd > 0 else float("nan"),
            "p_t": float(t.pvalue) if t is not None else float("nan"), "p_wilcoxon": wp}


def two_way_bootstrap(df, dim, a_sys, b_sys, iters, seed, alpha):
    """CI for mean(a-b) resampling songs AND raters (ratings from resampled raters only)."""
    d = df[(df.dimension == dim) & (df.system.isin([a_sys, b_sys]))]
    songs, raters = sorted(d.song_id.unique()), sorted(d.rater_id.unique())
    si = {s: i for i, s in enumerate(songs)}; ri = {r: i for i, r in enumerate(raters)}
    A = np.full((len(songs), len(raters)), np.nan); B = A.copy()
    for (s, sy, r), v in d.groupby(["song_id", "system", "rater_id"]).rating.mean().items():
        (A if sy == a_sys else B)[si[s], ri[r]] = v
    rng = np.random.default_rng(seed); out = []
    for _ in range(iters):
        rs = rng.integers(0, len(raters), len(raters)); ss = rng.integers(0, len(songs), len(songs))
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # songs with no ratings from the resampled raters -> NaN, dropped below
            diff = np.nanmean(A[:, rs], axis=1) - np.nanmean(B[:, rs], axis=1)
        diff = diff[ss]; diff = diff[~np.isnan(diff)]
        if diff.size:
            out.append(diff.mean())
    return [float(np.percentile(out, 100 * alpha / 2)), float(np.percentile(out, 100 * (1 - alpha / 2)))]


def rater_alpha(df, dim):
    d = df[df.dimension == dim].copy(); d["item"] = d.song_id.astype(str) + "|" + d.system
    m = d.groupby(["rater_id", "item"]).rating.mean().unstack("item")
    return float(krippendorff_alpha_interval(m.to_numpy())) if m.shape[0] > 1 else float("nan")


def analyse_dim(df, dim, cfg, boot=True):
    systems = [cfg["target"]] + cfg["baselines"]
    sm = song_means(df, dim, systems)
    missing_cols = [s for s in systems if s not in sm.columns]
    if missing_cols:
        return {"error": f"no ratings for systems {missing_cols}"}
    complete = sm.dropna(); dropped = len(sm) - len(complete)
    res = {"n_songs_complete": len(complete), "n_songs_dropped_incomplete": dropped,
           "system_means": {s: float(complete[s].mean()) for s in systems},
           "alpha_krippendorff": rater_alpha(df, dim), "comparisons": {}}
    names = cfg["baselines"]
    cmp = {b: paired(complete[cfg["target"]], complete[b], cfg["alpha"]) for b in names}
    adj = holm([cmp[b]["p_t"] for b in names])
    for b, p in zip(names, adj):
        cmp[b]["p_holm"] = p
        if boot:
            cmp[b]["ci95_two_way_bootstrap"] = two_way_bootstrap(df, dim, cfg["target"], b, cfg["bootstrap_iters"],
                                                                 cfg["seed"], cfg["alpha"])
    res["comparisons"] = cmp
    res["min_detectable_d_at_n"] = mde_d(len(complete), cfg["alpha"], cfg["power"]) if len(complete) > 2 else None
    return res


def slices(df, songs, cfg):
    dim, hb = cfg["primary_dimension"], cfg["headline_baseline"]
    sm = song_means(df, dim, [cfg["target"], hb]).dropna()
    out = {}
    for col in [c for c in songs.columns if c != "song_id"]:
        for val, g in songs.set_index("song_id").join(sm, how="inner").groupby(col):
            n = len(g)
            r = paired(g[cfg["target"]], g[hb], cfg["alpha"]) if n > 1 else {"n": n}
            r["underpowered"] = n < cfg["min_slice_n"]
            out[f"{col}={val}"] = r
    return out


def verdict(primary, cfg):
    hb = primary["comparisons"][cfg["headline_baseline"]]
    b1 = primary["comparisons"].get("B1")
    sup = hb["p_holm"] < cfg["alpha"] and hb["ci95"][0] > 0
    lines = [f"H1 vs {cfg['headline_baseline']}: {'SUPPORTED' if sup else 'NOT SUPPORTED'} "
             f"(mean diff {hb['mean_diff']:+.2f}, 95% CI [{hb['ci95'][0]:+.2f}, {hb['ci95'][1]:+.2f}], "
             f"Holm p={hb['p_holm']:.3g}, d_z={hb['d_z']:.2f})"]
    if b1 is not None and not (b1["p_holm"] < cfg["alpha"] and b1["ci95"][0] > 0):
        lines.append("B3 does not beat B1 (budget-aware prompting): the joint-optimization claim fails per plan; "
                     "report as an analysis of what prompting already achieves.")
    return lines


def render_md(report):
    cfg, P = report["config"], report["primary"]
    L = [f"# H1 analysis report", "", f"config sha256: `{report['config_sha256']}`", ""]
    L += ["## Verdict", *[f"- {x}" for x in report["verdict"]], ""]
    L += [f"## Primary endpoint: {cfg['primary_dimension']} (n = {P['n_songs_complete']} songs, "
          f"{P['n_songs_dropped_incomplete']} dropped for missing systems)", "",
          "| comparison | mean diff | 95% CI (t) | 95% CI (2-way boot) | d_z | p (t) | p (Holm) | p (Wilcoxon) |", "|---|---|---|---|---|---|---|---|"]
    for b, c in P["comparisons"].items():
        bc = c.get("ci95_two_way_bootstrap", [float("nan")] * 2)
        L.append(f"| {cfg['target']} - {b} | {c['mean_diff']:+.3f} | [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] | "
                 f"[{bc[0]:+.2f}, {bc[1]:+.2f}] | {c['d_z']:.2f} | {c['p_t']:.3g} | {c['p_holm']:.3g} | {c['p_wilcoxon']:.3g} |")
    L += ["", f"System means: " + ", ".join(f"{k} {v:.2f}" for k, v in P["system_means"].items()),
          f"Rater agreement (Krippendorff alpha, interval): {P['alpha_krippendorff']:.2f}"
          + ("  **<0.5: add raters before interpreting**" if P["alpha_krippendorff"] < 0.5 else ""),
          f"Smallest detectable paired effect at this n (80% power): d_z = {P['min_detectable_d_at_n']}", ""]
    L += ["## Secondary endpoints (exploratory; Holm within endpoint only)", ""]
    for dim, r in report["secondary"].items():
        if "error" in r:
            L.append(f"- {dim}: {r['error']}"); continue
        L.append(f"- **{dim}** (n={r['n_songs_complete']}, alpha={r['alpha_krippendorff']:.2f}): " + "; ".join(
            f"{cfg['target']}-{b} {c['mean_diff']:+.2f} (Holm p={c['p_holm']:.3g})" for b, c in r["comparisons"].items()))
    if report.get("slices"):
        L += ["", f"## Slices: {cfg['target']} - {cfg['headline_baseline']} on {cfg['primary_dimension']} (descriptive, no correction)", "",
              "| slice | n | mean diff | 95% CI | note |", "|---|---|---|---|---|"]
        for k, s in report["slices"].items():
            ci = s.get("ci95", [float("nan")] * 2)
            L.append(f"| {k} | {s['n']} | {s.get('mean_diff', float('nan')):+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | "
                     f"{'underpowered' if s['underpowered'] else ''} |")
    if report.get("mixed"):
        M = report["mixed"]
        L += ["", f"## Mixed-effects sensitivity ({M['dimension']}; crossed song and rater intercepts)", "",
              "| comparison | mean diff | 95% CI (Wald) | p | p (Holm) |", "|---|---|---|---|---|"]
        for b, c in M["comparisons"].items():
            L.append(f"| {cfg['target']} - {b} | {c['mean_diff']:+.3f} | [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] | {c['p']:.3g} | {c['p_holm']:.3g} |")
        L.append("Variance components: " + ", ".join(f"{k} {v:.3f}" for k, v in M["variance_components"].items())
                 + ("  **singular fit: treat CIs with caution**" if M["singular"] else "") + ("" if M["converged"] else "  **did not converge**"))
    L += ["", "## Not done here", *([] if report.get("mixed") else ["- Mixed-effects model: rerun with --mixed (needs statsmodels)."]),
          "- Lambda-sensitivity (re-ranking with equal / +-50% weights): needs re-generation, see plan section 3."]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ratings"); ap.add_argument("--out", required=True)
    ap.add_argument("--songs"); ap.add_argument("--config")
    ap.add_argument("--mixed", action="store_true", help="also fit a crossed song+rater mixed model (needs statsmodels)")
    a = ap.parse_args(argv)
    cfg = {**DEFAULT_CONFIG, **(json.load(open(a.config)) if a.config else {})}
    df = pd.read_csv(a.ratings)
    need = {"song_id", "system", "rater_id", "dimension", "rating"}
    if need - set(df.columns):
        print(f"ratings CSV missing columns: {sorted(need - set(df.columns))}", file=sys.stderr); return 1
    if not df.rating.between(1, 5).all():
        print("ratings must be in 1..5", file=sys.stderr); return 1
    primary = analyse_dim(df, cfg["primary_dimension"], cfg)
    if "error" in primary:
        print(primary["error"], file=sys.stderr); return 1
    secondary = {d: analyse_dim(df, d, cfg, boot=False) for d in cfg["secondary_dimensions"] if (df.dimension == d).any()}
    rep = {"config": cfg, "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
           "primary": primary, "secondary": secondary, "verdict": verdict(primary, cfg)}
    if a.mixed:
        from csi import mixed
        try:
            rep["mixed"] = mixed.fit_mixed(df, cfg["primary_dimension"], cfg["target"], cfg["baselines"], cfg["alpha"])
        except ImportError as e:
            print(f"error: {e}", file=sys.stderr); return 1
    if a.songs:
        rep["slices"] = slices(df, pd.read_csv(a.songs), cfg)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(out / "results.json", "w"), indent=2)
    (out / "report.md").write_text(render_md(rep))
    print("\n".join(rep["verdict"])); print(f"-> {out}/report.md, results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
