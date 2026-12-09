"""
Per-gene posterior approximations for JOLI abundance estimates, to compare posterior families and priors.

A gene problem holds, for each library l, the counts n_e of the equivalence classes whose targets are all isoforms of
one gene (ECs reaching several genes are left out), their compatibility weights C_et (bias weights at the fitted bias
models) and the library's rates b_t. Within-gene molar fractions theta (simplex over the gene's T isoforms) have
log-likelihood
    ll(theta) = sum_l [ sum_e n_le log(C_le . theta) - N_l log(b_l . theta) ],
gene totals being a separate parameter per library that factors out. theta = softmax(eta), eta in R^T, with a
N(0, 1) penalty on mean(eta) that fixes the softmax gauge without changing theta.

Conditional problems (gene_problems with the fit's theta): with several libraries sharing a profile, the joint
model shares gene totals across libraries too, which carries short-read information into within-gene fractions; the
factorised problem above drops it (it is the model with library-specific gene totals). Conditioning on the fitted
abundances of all other transcripts keeps it: theta = exp(eta) are the gene's absolute molar abundances and
    ll(theta) = sum_l [ sum_e n_le log(C_le . theta) - N_l log(b_l . theta + R_l) ],
R_l = sum over other transcripts of theta_hat_t b_lt and N_l the library's total count (all genes). The prior applies
to the within-gene fractions softmax(eta); the gene total has a flat prior (no gauge). Libraries are then
(n, C, b, R, theta_hat_g, N) tuples.

Priors on theta:
    dirichlet(alpha)      log p = sum_t alpha_t log theta_t     (alpha = 1: uniform on the simplex)
    logistic_normal(s)    eta_t ~ N(0, s^2) independently (eta centred), a log-normal prior as in JOLI's design prior
Approximations of the posterior:
    mcmc       random-walk Metropolis on eta, proposal from the Laplace covariance (reference)
    laplace    logistic-normal: N(eta_hat, H^-1) at the posterior mode
    advi       logistic-normal: full-rank Gaussian q(eta) maximising the ELBO (reparameterisation gradients, Adam)
    vb_dir     mean-field Dirichlet q(phi) q(z) on read shares phi (single library: phi_t ∝ theta_t b_t, so the
               likelihood is prod_e (sum_t phi_t C_et / b_t)^n_e; the Dirichlet prior is on phi), as salmon's VB
    bootstrap  Bayesian bootstrap over reads (Gamma(n_e, 1) weights) refitted to the posterior mode
Every method returns draws of theta, (S, T).
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln, logsumexp, softmax


# ------------------------------------------------------------------ problems

def gene_problems(em, gene_of, genes, theta=None):
    """
    {gene: {"tx": (T_g,), "libs": [(counts (E,), C (E, T_g), b (T_g,)) per library], "lib": [library index]}} for
    the given genes of a fitted JointEM (bias weights at their fitted values). gene_of: (T_full,) gene label per
    transcript; libraries with no reads in a gene are left out of that gene's problem ("lib" names those kept).
    With theta (T_full,), the fitted abundances of a one-unit fit, the problems are conditional (module doc): each
    library tuple also carries R_l and the gene's fitted abundances.
    """
    gene_of = np.asarray(gene_of)
    tx_of = {g: np.flatnonzero(gene_of == g) for g in genes}
    out = {g: {"tx": tx_of[g], "libs": [], "lib": []} for g in genes}
    for li, fl in enumerate(em.libs):
        gl = gene_of[fl.tx]
        start = fl.ec_ptr[:-1]
        size = np.diff(fl.ec_ptr)
        g0 = gl[start]
        same = np.ones(len(start), dtype=bool)
        # an EC is one-gene if every entry has the gene of its first entry
        bad = np.flatnonzero(gl != np.repeat(g0, size))
        same[np.unique(fl.ec[bad])] = False
        for g in genes:
            ecs = np.flatnonzero(same & (g0 == g) & (fl.counts > 0))
            if len(ecs) == 0:
                continue
            pos = {t: i for i, t in enumerate(tx_of[g])}
            C = np.zeros((len(ecs), len(tx_of[g])))
            for r, e in enumerate(ecs):
                for j in range(fl.ec_ptr[e], fl.ec_ptr[e + 1]):
                    C[r, pos[fl.tx[j]]] += fl.c[j]
            bg = fl.b[tx_of[g]].astype(np.float64)
            item = (fl.counts[ecs].astype(np.float64), C, bg)
            if theta is not None:
                th = np.asarray(theta, dtype=np.float64)
                R = float(th @ fl.b) - float(th[tx_of[g]] @ bg)
                item = item + (R, th[tx_of[g]].copy(), float(fl.counts.sum()))
            out[g]["libs"].append(item)
            out[g]["lib"].append(li)
    return {g: p for g, p in out.items() if p["libs"]}


# ------------------------------------------------------------------ densities

def _cond(libs):
    return len(libs) > 0 and len(libs[0]) == 6


def _ll_grad_theta(theta, libs, weights=None):
    ll, g = 0.0, np.zeros_like(theta)
    for i, lib in enumerate(libs):
        n, C, b = lib[:3]
        w = n if weights is None else n * weights[i]
        if len(lib) == 6:          # conditional: the library's whole count (other genes' reads reweighted alike
            R = lib[3]             # only by a scalar weight) times the normaliser
            Nl = lib[5] + w.sum() - n.sum() if weights is None or np.ndim(weights[i]) else lib[5] * weights[i]
        else:
            R, Nl = 0.0, w.sum()
        d = C @ theta
        ok = d > 0
        z = b @ theta + R
        ll += w[ok] @ np.log(d[ok]) - Nl * np.log(z)
        g += C[ok].T @ (w[ok] / d[ok]) - Nl * b / z
    return ll, g


def _prior_psi(eta, prior):
    """Prior on the within-gene fractions softmax(eta), and its gradient in eta (no gauge term)."""
    psi = softmax(eta)
    kind, par = prior
    T = len(eta)
    if kind == "dirichlet":
        a = np.broadcast_to(par, (T,))
        return a @ np.log(np.maximum(psi, 1e-300)), a - psi * a.sum()
    ec = eta - eta.mean()
    return -0.5 * ec @ ec / par ** 2, -ec / par ** 2


def log_post(eta, libs, prior, weights=None):
    """Log posterior (up to a constant) and gradient in eta."""
    if _cond(libs):
        theta = np.exp(eta)
        ll, g_theta = _ll_grad_theta(theta, libs, weights)
        lp, g = _prior_psi(eta, prior)
        return ll + lp, theta * g_theta + g
    theta = softmax(eta)
    ll, g_theta = _ll_grad_theta(theta, libs, weights)
    lp, g_eta = ll, theta * (g_theta - g_theta @ theta)          # chain rule through softmax
    kind, par = prior
    T = len(eta)
    if kind == "dirichlet":
        a = np.broadcast_to(par, (T,))
        lp += a @ np.log(np.maximum(theta, 1e-300))
        g_eta += a - theta * a.sum()
    else:                                                       # logistic normal, centred eta ~ N(0, s^2)
        ec = eta - eta.mean()
        lp += -0.5 * ec @ ec / par ** 2
        g_eta += -ec / par ** 2
    m = eta.mean()                                              # gauge
    lp += -0.5 * m * m
    g_eta += -m / T
    return lp, g_eta


def _mode(libs, prior, eta0=None, weights=None):
    T = libs[0][1].shape[1]
    if eta0 is None:
        eta0 = np.log(np.maximum(libs[0][4], 1e-12 * libs[0][4].max() + 1e-300)) if _cond(libs) else np.zeros(T)
    f = lambda e: tuple(-x for x in log_post(e, libs, prior, weights))
    r = minimize(f, eta0, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "gtol": 1e-8})
    return r.x


def _hessian(eta, libs, prior, h=1e-5, weights=None):
    T = len(eta)
    H = np.zeros((T, T))
    for j in range(T):
        e1, e2 = eta.copy(), eta.copy()
        e1[j] += h
        e2[j] -= h
        H[:, j] = (log_post(e1, libs, prior, weights)[1] - log_post(e2, libs, prior, weights)[1]) / (2 * h)
    return -(H + H.T) / 2


# ------------------------------------------------------------------ approximations

def laplace(libs, prior, n=2000, seed=0, weights=None):
    """Logistic-normal N(eta_hat, H^-1); weights (per library, scalars or per-EC arrays) temper each library's
    likelihood (a power posterior: counts multiplied by the weight)."""
    eta = _mode(libs, prior, weights=weights)
    H = _hessian(eta, libs, prior, weights=weights)
    w, V = np.linalg.eigh(H)
    cov = (V / np.maximum(w, 1e-8)) @ V.T
    rng = np.random.default_rng(seed)
    return softmax(rng.multivariate_normal(eta, cov, size=n), axis=1)


def mcmc(libs, prior, n=4000, burn=2000, thin=5, seed=0):
    """Random-walk Metropolis on eta; proposal N(0, 2.38^2 / T * Laplace covariance), rescaled in burn-in."""
    rng = np.random.default_rng(seed)
    eta = _mode(libs, prior)
    H = _hessian(eta, libs, prior)
    w, V = np.linalg.eigh(H)
    L = V * np.sqrt(1.0 / np.maximum(w, 1e-8))
    T = len(eta)
    scale = 2.38 / np.sqrt(T)
    lp = log_post(eta, libs, prior)[0]
    draws, acc = [], 0
    for i in range(burn + n * thin):
        prop = eta + scale * (L @ rng.standard_normal(T))
        lq = log_post(prop, libs, prior)[0]
        if np.log(rng.random()) < lq - lp:
            eta, lp = prop, lq
            acc += 1
        if i < burn and (i + 1) % 200 == 0:              # adapt towards ~25% acceptance
            rate = acc / 200
            scale *= np.exp(rate - 0.25)
            acc = 0
        if i >= burn and (i - burn) % thin == 0:
            draws.append(softmax(eta))
    return np.array(draws)


def advi(libs, prior, n=2000, iters=3000, mc=8, lr=0.02, seed=0):
    """Full-rank Gaussian q(eta) = N(m, L L^T) maximising the ELBO; Adam on (m, L) from the Laplace fit."""
    rng = np.random.default_rng(seed)
    m = _mode(libs, prior)
    H = _hessian(m, libs, prior)
    w, V = np.linalg.eigh(H)
    L = np.linalg.cholesky((V / np.maximum(w, 1e-8)) @ V.T + 1e-10 * np.eye(len(m)))
    T = len(m)
    params = [m, L]
    mom = [np.zeros_like(p) for p in params]
    vel = [np.zeros_like(p) for p in params]
    tril = np.tril(np.ones((T, T)))
    for it in range(1, iters + 1):
        gm, gL = np.zeros(T), np.zeros((T, T))
        for _ in range(mc):
            z = rng.standard_normal(T)
            e = params[0] + params[1] @ z
            g = log_post(e, libs, prior)[1]
            gm += g
            gL += np.outer(g, z)
        gm /= mc
        gL = gL / mc * tril + np.diag(1.0 / np.diag(params[1]))   # entropy term
        for k, g in enumerate((gm, gL)):
            mom[k] = 0.9 * mom[k] + 0.1 * g
            vel[k] = 0.999 * vel[k] + 0.001 * g * g
            step = lr * (mom[k] / (1 - 0.9 ** it)) / (np.sqrt(vel[k] / (1 - 0.999 ** it)) + 1e-8)
            params[k] = params[k] + step
        params[1] = np.tril(params[1])
        d = np.diag(params[1])
        params[1][np.diag_indices(T)] = np.maximum(d, 1e-6)
    m, L = params
    return softmax(m + rng.standard_normal((n, T)) @ L.T, axis=1)


def vb_dir(libs, alpha=1.0, n=2000, iters=2000, tol=1e-8, seed=0):
    """Mean-field Dirichlet VB on read shares (single library); draws converted to molar fractions theta ∝ phi / b."""
    if len(libs) != 1:
        raise ValueError("vb_dir is for single-library problems")
    cnt, C, b = libs[0][:3]   # one library: the factorised problem is exact
    K = C / b                                                   # likelihood in read shares
    T = C.shape[1]
    a = np.full(T, float(alpha)) + cnt.sum() / T
    for _ in range(iters):
        elog = digamma(a) - digamma(a.sum())
        r = K * np.exp(elog - elog.max())
        r /= np.maximum(r.sum(axis=1, keepdims=True), 1e-300)
        new = alpha + cnt @ r
        if np.abs(new - a).max() < tol * a.max():
            a = new
            break
        a = new
    rng = np.random.default_rng(seed)
    phi = rng.dirichlet(a, size=n)
    th = phi / b
    return th / th.sum(axis=1, keepdims=True)


def bootstrap(libs, prior, n=200, seed=0):
    """Bayesian bootstrap over reads (Gamma(n_e, 1) per EC), each refitted to the posterior mode under the prior."""
    rng = np.random.default_rng(seed)
    eta0 = _mode(libs, prior)
    out = []
    for _ in range(n):
        wts = [rng.gamma(lib[0], 1.0) / np.maximum(lib[0], 1e-300) for lib in libs]
        out.append(softmax(_mode(libs, prior, eta0=eta0, weights=wts)))
    return np.array(out)


# ------------------------------------------------------------------ hierarchical logistic normal

def log_post_hier(x, libs, prior, tau, weights=None, nu=None, lam=None):
    """
    lam: (L, T) per-component precision weights of Gaussian deviations, delta_li ~ N(0, tau^2 / lam_li) (the
    conditional Gaussian of the t scale mixture; default 1).
    nu: None for Gaussian deviations; a number for the Student-t density with nu degrees of freedom and scale tau on
    every component of delta_l (heavy tails absorb the few transcripts on which libraries disagree by many log units,
    e.g. near-zero isoforms), normalised per component so the evidence can compare tau.
    Libraries with their own within-gene profiles around a shared one: theta_l = softmax(eta + delta_l), centred
    delta_l ~ N(0, tau^2 I), prior on softmax(eta) as in log_post. x = (eta, delta_1, ..., delta_L), length T (L + 1).
    Returns the log joint density (normalised in delta, so comparable across tau) and its gradient.
    """
    L = len(libs)
    T = libs[0][1].shape[1]
    eta = x[:T]
    D = x[T:].reshape(L, T)
    g = np.zeros_like(x)
    lp = 0.0
    cond = _cond(libs)
    for l, lib in enumerate(libs):
        z = eta + D[l]
        th = np.exp(z) if cond else softmax(z)
        ll, gt = _ll_grad_theta(th, [lib], None if weights is None else [weights[l]])
        gz = th * gt if cond else th * (gt - gt @ th)
        lp += ll
        g[:T] += gz
        g[T + l * T:T + (l + 1) * T] += gz
        dc = D[l] - D[l].mean()
        if nu is None:
            lw = np.ones(T) if lam is None else lam[l]
            lp += -0.5 * (lw * dc) @ dc / tau ** 2 - 0.5 * (T - 1) * np.log(2 * np.pi * tau ** 2)
            gd = -lw * dc / tau ** 2
            g[T + l * T:T + (l + 1) * T] += gd - gd.mean()
        else:
            q = 1.0 + dc * dc / (nu * tau ** 2)
            lp += (-(nu + 1) / 2 * np.log(q)).sum() + (T - 1) * (gammaln((nu + 1) / 2) - gammaln(nu / 2)
                                                                 - 0.5 * np.log(nu * np.pi * tau ** 2))
            gd = -(nu + 1) * dc / (nu * tau ** 2 * q)
            g[T + l * T:T + (l + 1) * T] += gd - gd.mean()
        m = D[l].mean()                                   # delta_l centred: library profiles share gene totals
        lp += -0.5 * m * m / 0.01 ** 2
        g[T + l * T:T + (l + 1) * T] += -m / T / 0.01 ** 2
    lpe, ge = _prior_psi(eta, prior) if cond else _prior_eta(eta, prior)
    return lp + lpe, g + np.r_[ge, np.zeros(L * T)]


def _prior_eta(eta, prior):
    """Prior on softmax(eta) plus the softmax gauge (as in log_post, without likelihood)."""
    theta = softmax(eta)
    kind, par = prior
    T = len(eta)
    if kind == "dirichlet":
        a = np.broadcast_to(par, (T,))
        lp, g = a @ np.log(np.maximum(theta, 1e-300)), a - theta * a.sum()
    else:
        ec = eta - eta.mean()
        lp, g = -0.5 * ec @ ec / par ** 2, -ec / par ** 2
    m = eta.mean()
    return lp - 0.5 * m * m, g - m / T


def hier_laplace(libs, prior, tau, n=2000, seed=0, weights=None, return_evidence=False, nu=None,
                 em_iter=100, em_tol=1e-4):
    """
    Laplace approximation of the hierarchical model: draws of the shared profile softmax(eta) from the eta block of
    N(x_hat, H^-1), and optionally the Laplace log marginal likelihood (evidence) for choosing tau.

    With nu, deviations are Student-t as a scale mixture of normals, delta_li | lam_li ~ N(0, tau^2 / lam_li),
    lam_li ~ Gamma(nu / 2, rate nu / 2): EM alternates E[lam_li | delta] = (nu + 1) / (nu + delta_li^2 / tau^2) with
    the Gaussian mode given lam, converging to the t posterior mode; the Laplace covariance is that of the Gaussian
    conditional on lam (positive definite, unlike the t Hessian beyond |delta| = sqrt(nu) tau), and the evidence uses
    the t density at the mode with that curvature. Transcripts on which libraries disagree by many log units get
    small lam instead of inflating tau for all.
    """
    L = len(libs)
    T = libs[0][1].shape[1]
    lam = None
    obj = lambda lw: (lambda x: tuple(-v for v in log_post_hier(x, libs, prior, tau, weights, None, lw)))
    x = np.r_[_mode(libs, prior, weights=weights), np.zeros(L * T)]
    r = minimize(obj(None), x, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-8})
    x = r.x
    if nu is not None:
        for _ in range(em_iter):
            D = x[T:].reshape(L, T)
            dc = D - D.mean(axis=1, keepdims=True)
            new = (nu + 1) / (nu + dc * dc / tau ** 2)
            done = lam is not None and np.abs(new - lam).max() < em_tol
            lam = new
            r = minimize(obj(lam), x, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-8})
            x = r.x
            if done:
                break
    d = len(x)
    H = np.zeros((d, d))
    h = 1e-5
    for j in range(d):
        e1, e2 = x.copy(), x.copy()
        e1[j] += h
        e2[j] -= h
        H[:, j] = (log_post_hier(e1, libs, prior, tau, weights, None, lam)[1]
                   - log_post_hier(e2, libs, prior, tau, weights, None, lam)[1]) / (2 * h)
    H = -(H + H.T) / 2
    w, V = np.linalg.eigh(H)
    w = np.maximum(w, 1e-8)
    cov = (V / w) @ V.T
    rng = np.random.default_rng(seed)
    draws = softmax(rng.multivariate_normal(x[:T], cov[:T, :T], size=n), axis=1)
    if not return_evidence:
        return draws
    lp = log_post_hier(x, libs, prior, tau, weights, nu)[0]      # Gaussian or t density at the mode
    evidence = lp + 0.5 * d * np.log(2 * np.pi) - 0.5 * np.log(w).sum()
    return draws, evidence
