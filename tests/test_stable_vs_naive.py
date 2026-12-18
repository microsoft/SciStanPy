# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Numerically stable implementations agree with their naive counterparts.

Each stable density, CDF-like function, sampler, or operation is compared with
the direct formula on inputs where the direct formula is accurate. Behavior
outside that range is tested with the individual distributions and operations.
The Stan implementations are compared in ``test_stan_numeric.py``.
"""

# pylint: disable=missing-function-docstring

import numpy as np
import pytest
import torch
import torch.distributions as dist
from scipy import stats

from scistanpy.model.components.constants import Constant
from scistanpy.model.components.custom_distributions import (
    custom_scipy_dists,
    custom_torch_dists,
)
from scistanpy.model.components.transformations import transformed_parameters as tp

F64 = torch.float64
N_DRAWS = 20000
KS_PVALUE = 1e-4

# Standardized values where the naive CDF and 1 - CDF keep full precision
Z = np.linspace(-5.0, 5.0, 41)
# Log-scale values where exp(y) neither underflows nor overflows
Y = np.linspace(-6.0, 3.0, 37)


def _t(x):
    return torch.as_tensor(x, dtype=F64)


def _log_simplex(shape, seed=0):
    x = np.random.default_rng(seed).gamma(2.0, size=shape)
    return np.log(x / x.sum(-1, keepdims=True))


# ---------------------------------------------------------------------------
# Densities and CDF-like functions
# ---------------------------------------------------------------------------
def test_torch_normal_log_cdf_and_log_sf():
    mu, sigma = 0.3, 1.7
    x = _t(mu + sigma * Z)
    stable = custom_torch_dists.Normal(_t(mu), _t(sigma))
    naive_cdf = dist.Normal(_t(mu), _t(sigma)).cdf(x)
    np.testing.assert_allclose(stable.log_cdf(x), torch.log(naive_cdf), rtol=1e-8)
    np.testing.assert_allclose(stable.log_sf(x), torch.log1p(-naive_cdf), rtol=1e-8)


def test_torch_lognormal_log_cdf_and_log_sf():
    mu, sigma = 0.3, 0.7
    x = _t(np.exp(mu + sigma * Z))
    stable = custom_torch_dists.LogNormal(_t(mu), _t(sigma))
    naive_cdf = dist.LogNormal(_t(mu), _t(sigma)).cdf(x)
    np.testing.assert_allclose(stable.log_cdf(x), torch.log(naive_cdf), rtol=1e-8)
    np.testing.assert_allclose(stable.log_sf(x), torch.log1p(-naive_cdf), rtol=1e-8)


@pytest.mark.parametrize("alpha, beta", [(0.3, 2.0), (2.5, 0.5)])
def test_expgamma_density_and_cdf(alpha, beta):
    y = _t(Y)
    stable = custom_torch_dists.ExpGamma(_t(alpha), _t(beta))
    naive = dist.Gamma(_t(alpha), _t(beta))
    np.testing.assert_allclose(
        stable.log_prob(y), naive.log_prob(torch.exp(y)) + y, rtol=1e-10
    )
    np.testing.assert_allclose(stable.cdf(y), naive.cdf(torch.exp(y)), rtol=1e-10)

    naive_scipy = custom_scipy_dists.LogUnivariateScipyTransform(stats.gamma)
    for method in ("logpdf", "pdf"):
        np.testing.assert_allclose(
            getattr(custom_scipy_dists.expgamma, method)(Y, alpha, scale=1 / beta),
            getattr(naive_scipy, method)(Y, alpha, scale=1 / beta),
            rtol=1e-10,
        )


@pytest.mark.parametrize("lambda_, alpha", [(1.5, 0.5), (0.4, 3.0)])
def test_explomax_density_and_cdf(lambda_, alpha):
    y = _t(Y)
    stable = custom_torch_dists.ExpLomax(_t(lambda_), _t(alpha))
    naive = dist.TransformedDistribution(
        custom_torch_dists.Lomax(_t(lambda_), _t(alpha)),
        [dist.transforms.ExpTransform().inv],
    )
    np.testing.assert_allclose(stable.log_prob(y), naive.log_prob(y), rtol=1e-10)
    np.testing.assert_allclose(stable.cdf(y), naive.cdf(y), rtol=1e-10)

    naive_scipy = custom_scipy_dists.LogUnivariateScipyTransform(stats.lomax)
    for method in ("logpdf", "pdf"):
        np.testing.assert_allclose(
            getattr(custom_scipy_dists.explomax, method)(Y, alpha, scale=lambda_),
            getattr(naive_scipy, method)(Y, alpha, scale=lambda_),
            rtol=1e-10,
        )


def test_expdirichlet_density():
    # The naive density treats all K components as free, so it includes the
    # Jacobian term of the dependent (last) component, which is removed here
    alpha = np.array([0.5, 1.0, 2.0, 3.0])
    y = _log_simplex((6, 4))
    stable = custom_torch_dists.ExpDirichlet(_t(alpha))
    naive = dist.TransformedDistribution(
        dist.Dirichlet(_t(alpha)), [dist.transforms.ExpTransform().inv]
    )
    np.testing.assert_allclose(
        stable.log_prob(_t(y)),
        naive.log_prob(_t(y)) - _t(y[:, -1]),
        rtol=1e-10,
    )


def test_scipy_expdirichlet_density():
    alpha = np.array([0.5, 1.0, 2.0, 3.0])
    y = _log_simplex((6, 4))
    naive = np.array([stats.dirichlet.logpdf(np.exp(row), alpha) for row in y])
    np.testing.assert_allclose(
        custom_scipy_dists.expdirichlet.logpdf(y, alpha),
        naive + y[:, :-1].sum(-1),
        rtol=1e-10,
    )


# ---------------------------------------------------------------------------
# Samplers (two-sample Kolmogorov-Smirnov tests where naive draws do not
# underflow)
# ---------------------------------------------------------------------------
def _assert_same_distribution(stable, naive):
    stable, naive = np.asarray(stable), np.asarray(naive)
    assert np.isfinite(naive).all()
    assert stats.ks_2samp(stable, naive).pvalue > KS_PVALUE


@pytest.mark.parametrize("alpha", [0.5, 3.0])
def test_expgamma_draws(alpha):
    beta = 2.0
    torch.manual_seed(0)
    _assert_same_distribution(
        custom_torch_dists.ExpGamma(_t(alpha), _t(beta)).sample((N_DRAWS,)),
        torch.log(dist.Gamma(_t(alpha), _t(beta)).sample((N_DRAWS,))),
    )
    _assert_same_distribution(
        custom_scipy_dists.expgamma.rvs(
            alpha, scale=1 / beta, size=N_DRAWS, random_state=0
        ),
        np.log(stats.gamma.rvs(alpha, scale=1 / beta, size=N_DRAWS, random_state=1)),
    )


@pytest.mark.parametrize("alpha", [0.5, 3.0])
def test_explomax_draws(alpha):
    lambda_ = 1.5
    torch.manual_seed(0)
    _assert_same_distribution(
        custom_torch_dists.ExpLomax(_t(lambda_), _t(alpha)).sample((N_DRAWS,)),
        torch.log(custom_torch_dists.Lomax(_t(lambda_), _t(alpha)).sample((N_DRAWS,))),
    )


def test_expdirichlet_draws():
    alpha = np.array([0.5, 1.0, 2.0, 3.0])
    torch.manual_seed(0)
    torch_stable = custom_torch_dists.ExpDirichlet(_t(alpha)).sample((N_DRAWS,))
    torch_naive = torch.log(dist.Dirichlet(_t(alpha)).sample((N_DRAWS,)))
    scipy_stable = custom_scipy_dists.expdirichlet.rvs(
        alpha, size=N_DRAWS, random_state=0
    )
    scipy_naive = np.log(stats.dirichlet.rvs(alpha, size=N_DRAWS, random_state=1))
    for k in range(len(alpha)):
        _assert_same_distribution(torch_stable[:, k], torch_naive[:, k])
        _assert_same_distribution(scipy_stable[:, k], scipy_naive[:, k])


# ---------------------------------------------------------------------------
# Operations (NumPy and PyTorch backends)
# ---------------------------------------------------------------------------
X = np.linspace(-20.0, 20.0, 41)
T_GROWTH = np.linspace(0.0, 10.0, 6)
R, C, X0 = 0.7, 3.0, 2.0


def _naive_sigmoid(x):
    return 1 / (1 + np.exp(-x))


UNARY_OPS = {
    "log1p_exp": (tp.Log1pExpParameter, lambda x: np.log1p(np.exp(x))),
    "sigmoid": (tp.SigmoidParameter, _naive_sigmoid),
    "log_sigmoid": (tp.LogSigmoidParameter, lambda x: np.log(_naive_sigmoid(x))),
}

# name: (operation, inputs, naive result)
GROWTH_OPS = {
    "sigmoid_growth": (
        tp.SigmoidGrowth,
        dict(t=T_GROWTH, A=X0, r=R, c=C),
        X0 * _naive_sigmoid(R * (T_GROWTH - C)),
    ),
    "log_sigmoid_growth": (
        tp.LogSigmoidGrowth,
        dict(t=T_GROWTH, log_A=np.log(X0), r=R, c=C),
        np.log(X0 * _naive_sigmoid(R * (T_GROWTH - C))),
    ),
    "sigmoid_growth_init_param": (
        tp.SigmoidGrowthInitParametrization,
        dict(t=T_GROWTH, x0=X0, r=R, c=C),
        X0 * (1 + np.exp(R * C)) / (1 + np.exp(R * (C - T_GROWTH))),
    ),
    "log_sigmoid_growth_init_param": (
        tp.LogSigmoidGrowthInitParametrization,
        dict(t=T_GROWTH, log_x0=np.log(X0), r=R, c=C),
        np.log(X0 * (1 + np.exp(R * C)) / (1 + np.exp(R * (C - T_GROWTH)))),
    ),
}


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("name", list(UNARY_OPS))
def test_unary_operations(name, backend):
    cls, naive = UNARY_OPS[name]
    x = X if backend == "numpy" else _t(X)
    got = cls(Constant(np.zeros_like(X))).run_np_torch_op(dist1=x)
    # The naive log-sigmoid loses relative precision near zero (large x)
    np.testing.assert_allclose(np.asarray(got), naive(X), rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_normalize_log(backend):
    x = np.random.default_rng(0).normal(scale=5.0, size=(3, 4))
    naive = np.log(np.exp(x) / np.exp(x).sum(-1, keepdims=True))
    got = tp.NormalizeLogParameter(Constant(np.zeros_like(x))).run_np_torch_op(
        dist1=x if backend == "numpy" else _t(x)
    )
    np.testing.assert_allclose(np.asarray(got), naive, rtol=1e-10)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("name", list(GROWTH_OPS))
def test_growth_operations(name, backend):
    cls, inputs, naive = GROWTH_OPS[name]
    values = {
        k: np.asarray(v, dtype=float) if backend == "numpy" else _t(v)
        for k, v in inputs.items()
    }
    got = cls(
        **{k: Constant(np.asarray(v)) for k, v in inputs.items()}
    ).run_np_torch_op(**values)
    np.testing.assert_allclose(np.asarray(got), naive, rtol=1e-10)
