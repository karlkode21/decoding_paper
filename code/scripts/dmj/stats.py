"""Statistics used by the analysis: the pilot tests plus the journal additions."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def welch(a, b) -> dict:
    """pilot primary test: Welch two-tailed t over per-seed values."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2 or (np.var(a) == 0 and np.var(b) == 0):
        return {"t": 0.0, "p": 1.0}
    r = stats.ttest_ind(a, b, equal_var=False)
    return {"t": float(r.statistic), "p": float(r.pvalue)}


def paired(a, b) -> dict:
    """Secondary: paired t over matched seeds (same adapter decoded both ways)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) < 2 or np.std(d) == 0:
        return {"t": 0.0, "p": 1.0 if np.all(d == 0) else 0.0, "mean_diff": float(d.mean()) if len(d) else 0.0}
    r = stats.ttest_rel(a, b)
    return {"t": float(r.statistic), "p": float(r.pvalue), "mean_diff": float(d.mean())}


def bonferroni(p: float, k: int) -> float:
    return min(1.0, p * k)


def bca_ci(x, n_resamples: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Per-seed BCa bootstrap of a per-example mean (pilot protocol)."""
    x = np.asarray(x, float)
    if len(x) < 3 or np.all(x == x[0]):
        return float(x.mean()), float(x.mean())
    r = stats.bootstrap((x,), np.mean, n_resamples=n_resamples, method="BCa",
                        confidence_level=level, random_state=seed)
    return float(r.confidence_interval.low), float(r.confidence_interval.high)


def t_ci(values, level: float = 0.95) -> tuple[float, float]:
    v = np.asarray(values, float)
    if len(v) < 2:
        return float(v.mean()), float(v.mean())
    h = stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return float(v.mean() - h), float(v.mean() + h)


def mde(sigma: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable difference for a two-sample t test with n seeds per arm."""
    if n < 2 or sigma <= 0:
        return float("nan")
    df = 2 * n - 2
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    lo, hi = 0.0, 50.0
    for _ in range(100):
        d = (lo + hi) / 2
        nc = d * math.sqrt(n / 2)
        pw = 1 - stats.nct.cdf(tcrit, df, nc) + stats.nct.cdf(-tcrit, df, nc)
        lo, hi = (d, hi) if pw < power else (lo, d)
    return float(hi * sigma)


def seeds_needed(effect: float, sigma: float, alpha: float = 0.05, power: float = 0.8, n_max: int = 200) -> int | None:
    for n in range(2, n_max + 1):
        if mde(sigma, n, alpha, power) <= abs(effect):
            return n
    return None


def random_effects(effects, ses) -> dict:
    """DerSimonian-Laird random-effects pooling across conditions."""
    y, s = np.asarray(effects, float), np.asarray(ses, float)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    y, s = y[ok], s[ok]
    k = len(y)
    if k == 0:
        return {"k": 0}
    if k == 1:
        return {"k": 1, "pooled": float(y[0]), "se": float(s[0]),
                "ci": [float(y[0] - 1.96 * s[0]), float(y[0] + 1.96 * s[0])], "tau2": 0.0, "I2": 0.0}
    w = 1 / s**2
    fe = np.sum(w * y) / np.sum(w)
    Q = float(np.sum(w * (y - fe) ** 2))
    c = np.sum(w) - np.sum(w**2) / np.sum(w)
    tau2 = max(0.0, (Q - (k - 1)) / c) if c > 0 else 0.0
    wr = 1 / (s**2 + tau2)
    mu = float(np.sum(wr * y) / np.sum(wr))
    se = float(math.sqrt(1 / np.sum(wr)))
    z = mu / se if se > 0 else 0.0
    return {"k": k, "pooled": mu, "se": se, "ci": [mu - 1.96 * se, mu + 1.96 * se],
            "z": z, "p": float(2 * (1 - stats.norm.cdf(abs(z)))), "Q": Q, "tau2": float(tau2),
            "I2": float(max(0.0, (Q - (k - 1)) / Q)) if Q > 0 else 0.0}


def random_effects_reml_hk(effects, ses) -> dict:
    """Exploratory (not pre-registered): REML tau^2 with Hartung-Knapp-Sidik-Jonkman CI.

    REML maximises the restricted likelihood directly, so tau^2 is not driven to ~0 by a few
    near-zero within-condition variances the way the DL moment estimator is. The HK interval uses
    t_{k-1} and the weighted residual scale q; `ci_hk_adhoc` truncates q at 1 so the interval is
    never narrower than the usual REML/Wald one (Jackson et al., 2017).
    """
    from scipy import optimize

    y, s = np.asarray(effects, float), np.asarray(ses, float)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    y, s = y[ok], s[ok]
    k = len(y)
    if k < 2:
        return {"k": k}

    def mu_w(tau2):
        w = 1 / (s**2 + tau2)
        return float(np.sum(w * y) / np.sum(w)), w

    def neg_rll(tau2):
        mu, w = mu_w(tau2)
        return 0.5 * (np.sum(np.log(s**2 + tau2)) + math.log(np.sum(w)) + np.sum(w * (y - mu) ** 2))

    hi = max(10 * float(np.var(y, ddof=1)), 10 * float(np.max(s**2)), 1e-12)
    opt = optimize.minimize_scalar(neg_rll, bounds=(0.0, hi), method="bounded", options={"xatol": hi * 1e-10})
    tau2 = float(opt.x) if neg_rll(opt.x) < neg_rll(0.0) else 0.0
    mu, w = mu_w(tau2)
    se_wald = float(math.sqrt(1 / np.sum(w)))
    q = float(np.sum(w * (y - mu) ** 2) / (k - 1))
    tcrit = float(stats.t.ppf(0.975, k - 1))
    se_hk = float(math.sqrt(q / np.sum(w)))
    se_adhoc = float(math.sqrt(max(q, 1.0) / np.sum(w)))
    t = mu / se_hk if se_hk > 0 else 0.0
    return {"k": k, "pooled": mu, "tau2": tau2, "tau": math.sqrt(tau2), "q_hk": q,
            "se_wald": se_wald, "ci_wald": [mu - 1.96 * se_wald, mu + 1.96 * se_wald],
            "se_hk": se_hk, "ci_hk": [mu - tcrit * se_hk, mu + tcrit * se_hk],
            "t": t, "df": k - 1, "p_hk": float(2 * (1 - stats.t.cdf(abs(t), k - 1))),
            "ci_hk_adhoc": [mu - tcrit * se_adhoc, mu + tcrit * se_adhoc],
            "weights_pct": [float(100 * x / np.sum(w)) for x in w]}


def pareto_front(points: dict[str, tuple[float, float]]) -> list[str]:
    """Names not Pareto-dominated in (x, y), both maximised (paper Definition 3)."""
    front = []
    for n, (a, f) in points.items():
        dominated = any(a2 >= a and f2 >= f and (a2 > a or f2 > f)
                        for m, (a2, f2) in points.items() if m != n)
        if not dominated:
            front.append(n)
    return front


def spearman(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return {"rho": float("nan"), "p": float("nan"), "n": int(len(x))}
    r = stats.spearmanr(x, y)
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(len(x))}
