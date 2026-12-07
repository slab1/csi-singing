"""Mixed-effects sensitivity analysis for H1 (optional: needs `pip install csi-singing[stats]`).

Model per dimension: rating ~ system + (1|song) + (1|rater), crossed random intercepts (statsmodels
MixedLM variance components). Reports target - baseline fixed-effect differences with Wald 95% CIs;
p-values are Holm-corrected across baselines. Treat as a sensitivity check beside the paired t-tests:
with few raters the rater variance is poorly estimated, and a singular fit is reported, not hidden."""
from __future__ import annotations
import numpy as np


def available():
    try:
        import statsmodels  # noqa: F401
        return True
    except ImportError:
        return False


def fit_mixed(df, dim, target, baselines, alpha=0.05):
    if not available():
        raise ImportError("statsmodels is not installed; run: pip install 'csi-singing[stats]'")
    import warnings
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy import stats
    d = df[(df.dimension == dim) & (df.system.isin([target] + list(baselines)))].copy()
    d["one"] = 1
    d["system"] = pd.Categorical(d["system"], categories=[target] + list(baselines))
    vc = {"song": "0 + C(song_id)", "rater": "0 + C(rater_id)"}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = smf.mixedlm("rating ~ C(system)", d, groups="one", vc_formula=vc, re_formula="0").fit(reml=True)
    z = stats.norm.ppf(1 - alpha / 2)
    comps, ps = {}, []
    for b in baselines:
        k = f"C(system)[T.{b}]"
        beta, se = float(res.params[k]), float(res.bse[k])
        comps[b] = {"mean_diff": -beta, "ci95": [-beta - z * se, -beta + z * se], "se": se,
                    "p": float(2 * stats.norm.sf(abs(beta / se))) if se > 0 else float("nan")}
        ps.append(comps[b]["p"])
    order = np.argsort(ps); m = len(ps); run = 0.0; adj = [0.0] * m
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i])); adj[i] = run
    for b, p in zip(baselines, adj):
        comps[b]["p_holm"] = p
    vcs = dict(zip(res.model.exog_vc.names, [float(v) for v in res.vcomp]))
    return {"dimension": dim, "n_ratings": int(len(d)), "converged": bool(res.converged),
            "variance_components": vcs, "singular": any(v < 1e-8 for v in vcs.values()),
            "warnings": sorted({str(x.message)[:120] for x in w}), "comparisons": comps}
