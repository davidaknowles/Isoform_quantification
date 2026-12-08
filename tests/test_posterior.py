"""Per-gene posterior approximations (joli.posterior) on a synthetic gene with shared ECs."""

import numpy as np

from joli import posterior as P


def _gene(N=300, seed=1):
    rng = np.random.default_rng(seed)
    theta = np.array([0.5, 0.3, 0.15, 0.05])
    C = np.vstack([np.eye(4), [1, 1, 0, 0], [0, 1, 1, 0], [1, 1, 1, 1]]) * rng.uniform(0.5, 1.5, (7, 4))
    C[C < 1e-9] = 0
    b = C.sum(axis=0)
    p = C @ theta
    n = rng.multinomial(N, p / p.sum()).astype(float)
    return [(n, C, b)], theta


def test_gradient():
    libs, _ = _gene()
    eta = np.random.default_rng(0).normal(size=4)
    for prior in [("dirichlet", 1.0), ("lognormal", 3.0)]:
        _, g = P.log_post(eta, libs, prior)
        h = 1e-6
        num = [(P.log_post(eta + h * e, libs, prior)[0] - P.log_post(eta - h * e, libs, prior)[0]) / (2 * h)
               for e in np.eye(4)]
        assert np.abs(np.array(num) - g).max() < 1e-5


def test_laplace_matches_mcmc_and_vb_dir_underestimates():
    libs, theta = _gene(N=3000)
    prior = ("dirichlet", 1.0)
    m, lap = P.mcmc(libs, prior), P.laplace(libs, prior)
    assert np.abs(m.mean(0) - theta).max() < 0.05
    assert np.abs(lap.std(0) / m.std(0) - 1).max() < 0.25
    n, C, b = libs[0]
    ref = P.mcmc([(n, C / b, np.ones(4))], prior) / b
    ref /= ref.sum(axis=1, keepdims=True)
    assert (P.vb_dir(libs, 1.0).std(0) < 0.85 * ref.std(0)).all()


def test_conditional_problem_matches_joint_fit():
    """The mode of a conditional gene problem reproduces the joint fit's within-gene fractions (shared gene
    totals carry short-read information); the factorised problem (library-specific gene totals) does not."""
    from joli.joint import JointEM, Library
    from test_joint import SHARED, simulate_tcc
    rng = np.random.default_rng(3)
    genes = np.repeat(np.arange(40), 4)
    T = len(genes)
    theta = rng.dirichlet(np.full(T, 0.5))
    eff_len = rng.uniform(300, 4000, size=T)
    sr = Library("sr", simulate_tcc(theta, eff_len, genes, rng, 20000, 1 - SHARED / eff_len), b=eff_len, platform="short")
    lr = Library("lr", simulate_tcc(theta, np.ones(T), genes, rng, 1500, 0.5), b=np.ones(T), platform="long")
    em = JointEM([sr, lr], units=[0, 0])
    th = em.run(max_iter=20000, rel_tol=1e-6, zero_below=None).theta[0]
    prior = ("dirichlet", 1e-6)
    gs = list(range(10))
    cond = P.gene_problems(em, genes, gs, theta=th)
    fact = P.gene_problems(em, genes, gs)
    d_cond, d_fact = [], []
    for g in gs:
        tx = np.flatnonzero(genes == g)
        psi = th[tx] / th[tx].sum()
        if len(cond[g]["libs"]) < 2:
            continue
        d_cond.append(np.abs(P.softmax(P._mode(cond[g]["libs"], prior)) - psi).max())
        d_fact.append(np.abs(P.softmax(P._mode(fact[g]["libs"], prior)) - psi).max())
    assert max(d_cond) < 0.01
    assert max(d_fact) > 3 * max(d_cond)
