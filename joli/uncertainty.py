"""
Uncertainty of JointEM abundance estimates by a Bayesian bootstrap over reads.

Each replicate reweights every library's equivalence-class counts n_e by independent Gamma(n_e / w, scale w) draws
(mean n_e, variance w n_e; w = 1 for read counts is the Bayesian bootstrap over reads, and w is the library's count
weight when its counts were scaled, e.g. short reads tempered by an SR weight) and refits from the point estimate
with the bias models held at their fitted values (compatibility weights c and rates b), so the spread reflects read
sampling and assignment ambiguity given the bias models, not uncertainty in the bias models themselves. Works for
any JointEM model (several libraries sharing units, mixtures, pooling priors), since only counts change.
"""

import numpy as np


def bootstrap(em, theta_hat, n_boot=50, seed=0, weights=None, run_kw=None, keep=None):
    """
    Bayesian-bootstrap replicates of a fitted JointEM.

    Args:
        em        : JointEM whose bias weights (set_bias / fit_bias) are at their fitted values.
        theta_hat : (K, T) point estimate (full length), the warm start of every replicate.
        n_boot    : int -- replicates.
        weights   : (L,) count weight per library (default 1: counts are read counts).
        run_kw    : dict -- arguments of em.run (e.g. prior, rel_tol).
        keep      : (T_keep,) int | None -- transcript indices to store (default all).
    Returns:
        (n_boot, K, T_keep) array of abundance replicates (molar fractions per unit).
    """
    rng = np.random.default_rng(seed)
    run_kw = dict(run_kw or {})
    w = np.ones(len(em.libs)) if weights is None else np.asarray(weights, dtype=np.float64)
    orig = [(fl.counts.copy(), fl.N) for fl in em.libs]
    idx = slice(None) if keep is None else np.asarray(keep)
    out = None
    try:
        for b in range(n_boot):
            for fl, (c, _), wl in zip(em.libs, orig, w):
                pos = c > 0
                draw = np.zeros_like(c)
                draw[pos] = rng.gamma(c[pos] / wl, wl)
                fl.counts = draw
                fl.N = float(draw.sum())
            res = em.run(init_theta=theta_hat, **run_kw)
            th = res.theta[:, idx]
            if out is None:
                out = np.empty((n_boot,) + th.shape)
            out[b] = th
    finally:
        for fl, (c, N) in zip(em.libs, orig):
            fl.counts, fl.N = c, N
    return out


def within_group_fractions(samples, groups):
    """(B, K, T) abundances -> (B, K, T) fractions within each transcript's group (gene); NaN where a group is 0."""
    s = np.asarray(samples, dtype=np.float64)
    g = np.asarray(groups)
    _, inv = np.unique(g, return_inverse=True)
    tot = np.zeros(s.shape[:-1] + (inv.max() + 1,))
    np.add.at(tot, (..., inv), s)
    den = tot[..., inv]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, s / den, np.nan)
