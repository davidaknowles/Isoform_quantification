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
