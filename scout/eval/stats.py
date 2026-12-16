import numpy as np
import pandas as pd
from scipy import stats as st


def per_case(df, metric="dice"):
    return df.groupby("case")[metric].apply(lambda v: np.nanmean(v.values) if np.isfinite(v.values).any() else np.nan)


def bootstrap_ci(x, n=10000, seed=0, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n, x.size))
    means = x[idx].mean(1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def summary(x, n=10000, seed=0):
    x = np.asarray(x, dtype=float)
    f = x[np.isfinite(x)]
    lo, hi = bootstrap_ci(f, n, seed)
    return {"mean": float(f.mean()) if f.size else np.nan, "std": float(f.std(ddof=1)) if f.size > 1 else np.nan, "ci_lo": lo, "ci_hi": hi, "n": int(f.size), "nan": int(x.size - f.size)}


def wilcoxon(a, b):
    a = pd.Series(a)
    b = pd.Series(b)
    j = a.index.intersection(b.index)
    x, y = a.loc[j].values.astype(float), b.loc[j].values.astype(float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 2 or np.allclose(x, y):
        return {"stat": np.nan, "p": 1.0, "n": int(x.size), "diff": float(np.mean(x - y)) if x.size else np.nan}
    r = st.wilcoxon(x, y)
    return {"stat": float(r.statistic), "p": float(r.pvalue), "n": int(x.size), "diff": float(np.mean(x - y))}


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        v = min(1.0, (m - rank) * p[i])
        run = max(run, v)
        adj[i] = run
    return adj.tolist()


def spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return {"rho": np.nan, "p": np.nan, "n": int(m.sum())}
    r = st.spearmanr(x[m], y[m])
    return {"rho": float(r.correlation), "p": float(r.pvalue), "n": int(m.sum())}
