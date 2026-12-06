"""Bradley-Terry fit from pairwise human preferences (for MLCE lambda weights
and for ranking systems B0..B3).

Two uses:
1. rank_systems(): strengths of systems from pairwise wins.
2. fit_lambdas(): logistic (BT-style) regression of preference on per-candidate
   score differences -> lambda_1..lambda_5, with bootstrap CIs.
"""
from __future__ import annotations
import numpy as np


def rank_systems(wins, n_iter=500, tol=1e-9):
    """wins[i][j] = times i was preferred over j. MM algorithm (Hunter 2004).
    Returns normalized strengths (sum to 1). Needs a connected comparison graph."""
    W = np.asarray(wins, float)
    n = W.shape[0]
    p = np.ones(n) / n
    N = W + W.T
    for _ in range(n_iter):
        new = np.empty(n)
        for i in range(n):
            denom = sum(N[i, j] / (p[i] + p[j]) for j in range(n) if j != i and N[i, j] > 0)
            new[i] = W[i].sum() / denom if denom > 0 else p[i]
        new /= new.sum()
        if np.abs(new - p).max() < tol:
            p = new
            break
        p = new
    return p


def fit_lambdas(score_diffs, prefer_first, l2=1e-2, n_boot=200, seed=0):
    """score_diffs: [n_pairs, k] = scores(A) - scores(B) per dimension
    (semantic, singability, phonetic, prosody, naturalness).
    prefer_first: [n_pairs] 1 if human preferred A else 0.
    Returns normalized weights (L1) plus bootstrap 95% CI. Weights are
    comparable only if score dimensions are standardized first."""
    X = np.asarray(score_diffs, float)
    y = np.asarray(prefer_first, float)

    def _fit(X, y):
        w = np.zeros(X.shape[1])
        for _ in range(100):  # Newton-Raphson, ridge-regularized
            z = np.clip(X @ w, -30, 30)
            p = 1 / (1 + np.exp(-z))
            g = X.T @ (p - y) + l2 * w
            H = (X.T * (p * (1 - p))) @ X + l2 * np.eye(X.shape[1])
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        return w

    w = _fit(X, y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        boots.append(_fit(X[idx], y[idx]))
    boots = np.array(boots)
    return {
        "weights_raw": w,
        "ci95_low": np.percentile(boots, 2.5, axis=0),
        "ci95_high": np.percentile(boots, 97.5, axis=0),
        "weights_l1": w / max(np.abs(w).sum(), 1e-12),
    }
