# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Cross-backend consistency tests.

Every distribution is checked against an independent reference (SciPy with
explicitly written parameterizations, or a closed form) through both the SciPy
mapping used for sampling and the PyTorch mapping used for MAP estimation.
"""

# pylint: disable=missing-function-docstring, protected-access

import numpy as np
import pytest
import torch
from scipy import special, stats

from scistanpy import operations as ops
from scistanpy.model.components import parameters as P
from scistanpy.model.components.constants import Constant
from scistanpy.model.components.transformations import transformed_parameters as tp

RNG = np.random.default_rng(1234)
SHAPE = (2, 3)


def _scipy_logdensity(cls, value, **params):
    """Evaluate the class's SciPy distribution with the class's name mapping."""
    kwargs = {
        cls.STAN_TO_SCIPY_NAMES[name]: cls.STAN_TO_SCIPY_TRANSFORMS.get(
            name, lambda x: x
        )(val)
        for name, val in params.items()
    }
    func = getattr(cls.SCIPY_DIST, "logpmf", None)
    if func is None or cls.BASE_STAN_DTYPE != "int":
        func = cls.SCIPY_DIST.logpdf
    return func(value, **kwargs)


def _torch_logdensity(cls, value, **params):
    """Evaluate the class's PyTorch distribution through a SciStanPy instance."""
    param = cls(**params, shape=np.shape(value)).as_observable()
    return param.torch_dist_instance.log_prob(torch.as_tensor(value)).numpy()


# Each entry: class, parameters, value sampler, reference log density
UNIVARIATE = {
    "normal": (
        P.Normal,
        dict(mu=RNG.normal(size=SHAPE), sigma=RNG.uniform(0.5, 2, SHAPE)),
        lambda: RNG.normal(size=SHAPE),
        lambda x, mu, sigma: stats.norm(loc=mu, scale=sigma).logpdf(x),
    ),
    "halfnormal": (
        P.HalfNormal,
        dict(sigma=RNG.uniform(0.5, 2, SHAPE)),
        lambda: RNG.uniform(0.01, 3, SHAPE),
        lambda x, sigma: np.log(2) + stats.norm(scale=sigma).logpdf(x),
    ),
    "lognormal": (
        P.LogNormal,
        dict(mu=RNG.normal(size=SHAPE), sigma=RNG.uniform(0.5, 2, SHAPE)),
        lambda: RNG.uniform(0.01, 5, SHAPE),
        lambda x, mu, sigma: stats.norm(loc=mu, scale=sigma).logpdf(np.log(x))
        - np.log(x),
    ),
    "beta": (
        P.Beta,
        dict(alpha=RNG.uniform(0.5, 3, SHAPE), beta=RNG.uniform(0.5, 3, SHAPE)),
        lambda: RNG.uniform(0.01, 0.99, SHAPE),
        lambda x, alpha, beta: (alpha - 1) * np.log(x)
        + (beta - 1) * np.log1p(-x)
        - special.betaln(alpha, beta),
    ),
    "gamma": (
        P.Gamma,
        dict(alpha=RNG.uniform(0.5, 3, SHAPE), beta=RNG.uniform(0.5, 3, SHAPE)),
        lambda: RNG.uniform(0.01, 5, SHAPE),
        lambda x, alpha, beta: alpha * np.log(beta)
        + (alpha - 1) * np.log(x)
        - beta * x
        - special.gammaln(alpha),
    ),
    "expgamma": (
        P.ExpGamma,
        dict(alpha=RNG.uniform(0.5, 3, SHAPE), beta=RNG.uniform(0.5, 3, SHAPE)),
        lambda: RNG.normal(size=SHAPE),
        lambda y, alpha, beta: alpha * np.log(beta)
        + alpha * y
        - beta * np.exp(y)
        - special.gammaln(alpha),
    ),
    "inversegamma": (
        P.InverseGamma,
        dict(alpha=RNG.uniform(0.5, 3, SHAPE), beta=RNG.uniform(0.5, 3, SHAPE)),
        lambda: RNG.uniform(0.05, 5, SHAPE),
        lambda x, alpha, beta: alpha * np.log(beta)
        - (alpha + 1) * np.log(x)
        - beta / x
        - special.gammaln(alpha),
    ),
    "exponential": (
        P.Exponential,
        dict(beta=RNG.uniform(0.5, 3, SHAPE)),
        lambda: RNG.uniform(0.01, 5, SHAPE),
        lambda x, beta: np.log(beta) - beta * x,
    ),
    "expexponential": (
        P.ExpExponential,
        dict(beta=RNG.uniform(0.5, 3, SHAPE)),
        lambda: RNG.normal(size=SHAPE),
        lambda y, beta: np.log(beta) + y - beta * np.exp(y),
    ),
    "lomax": (
        P.Lomax,
        dict(lambda_=RNG.uniform(0.5, 3, SHAPE), alpha=RNG.uniform(0.5, 3, SHAPE)),
        lambda: RNG.uniform(0.01, 5, SHAPE),
        lambda x, lambda_, alpha: np.log(alpha)
        - np.log(lambda_)
        - (alpha + 1) * np.log1p(x / lambda_),
    ),
    "explomax": (
        P.ExpLomax,
        dict(lambda_=RNG.uniform(0.5, 3, SHAPE), alpha=RNG.uniform(0.5, 3, SHAPE)),
        lambda: RNG.normal(size=SHAPE),
        lambda y, lambda_, alpha: np.log(alpha)
        - np.log(lambda_)
        - (alpha + 1) * np.log1p(np.exp(y) / lambda_)
        + y,
    ),
    "binomial": (
        P.Binomial,
        dict(N=RNG.integers(1, 20, SHAPE), theta=RNG.uniform(0.05, 0.95, SHAPE)),
        None,
        lambda k, N, theta: stats.binom(n=N, p=theta).logpmf(k),
    ),
    "poisson": (
        P.Poisson,
        dict(lambda_=RNG.uniform(0.5, 10, SHAPE)),
        lambda: RNG.integers(0, 15, SHAPE),
        lambda k, lambda_: k * np.log(lambda_) - lambda_ - special.gammaln(k + 1),
    ),
}


def _univariate_value(name):
    cls, params, sampler, _ = UNIVARIATE[name]
    if sampler is None:  # Binomial needs values bounded by N
        return RNG.integers(0, params["N"] + 1)
    return sampler()


@pytest.mark.parametrize("name", list(UNIVARIATE))
def test_univariate_log_density_backends(name):
    """SciPy and PyTorch log densities match an independent reference."""
    cls, params, _, reference = UNIVARIATE[name]
    value = _univariate_value(name)
    expected = reference(value, **params)
    np.testing.assert_allclose(
        _scipy_logdensity(cls, value, **params), expected, rtol=1e-8, atol=1e-10
    )
    np.testing.assert_allclose(
        _torch_logdensity(cls, value, **params), expected, rtol=1e-6, atol=1e-8
    )


@pytest.mark.parametrize("name", list(UNIVARIATE))
def test_univariate_draw_mapping(name):
    """Prior draws follow the documented parameterization (two-sample KS test)."""
    cls, params, _, reference = UNIVARIATE[name]
    scalar_params = {k: np.asarray(v).flat[0] for k, v in params.items()}
    draws, _ = cls(**scalar_params).draw(4000, seed=0)
    grid = np.unique(draws)
    if cls.BASE_STAN_DTYPE == "int":
        # Compare the empirical pmf with the reference pmf
        support = np.arange(draws.max() + 1)
        empirical = np.bincount(draws.astype(int), minlength=len(support)) / len(draws)
        expected = np.exp(reference(support, **scalar_params))
        assert np.abs(empirical - expected).max() < 0.03
    else:
        # Compare the empirical CDF with the reference CDF by numerical integration
        # of the reference density on a fine grid
        lo, hi = np.quantile(draws, [0.001, 0.999])
        fine = np.linspace(lo, hi, 20001)
        dens = np.exp(reference(fine, **scalar_params))
        ref_cdf = np.concatenate(
            [[0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(fine))]
        )
        ref_cdf = ref_cdf / ref_cdf[-1]
        grid = np.linspace(lo, hi, 50)
        emp = np.searchsorted(np.sort(draws), grid) / len(draws)
        emp = (emp - emp[0]) / (emp[-1] - emp[0])
        assert np.abs(np.interp(grid, fine, ref_cdf) - emp).max() < 0.04


def _random_simplex(shape):
    x = RNG.gamma(2.0, size=shape)
    return x / x.sum(-1, keepdims=True)


MULTIVARIATE_SHAPE = (2, 3, 4)


def test_dirichlet_backends():
    alpha = RNG.uniform(0.5, 3, MULTIVARIATE_SHAPE)
    value = _random_simplex(MULTIVARIATE_SHAPE)
    expected = (
        ((alpha - 1) * np.log(value)).sum(-1)
        + special.gammaln(alpha.sum(-1))
        - special.gammaln(alpha).sum(-1)
    )
    np.testing.assert_allclose(
        _scipy_logdensity(P.Dirichlet, value, alpha=alpha), expected, rtol=1e-8
    )
    np.testing.assert_allclose(
        _torch_logdensity(P.Dirichlet, value, alpha=alpha), expected, rtol=1e-6
    )


def test_expdirichlet_backends():
    alpha = RNG.uniform(0.5, 3, MULTIVARIATE_SHAPE)
    value = np.log(_random_simplex(MULTIVARIATE_SHAPE))
    expected = (
        (alpha * value).sum(-1)
        - value[..., -1]
        + special.gammaln(alpha.sum(-1))
        - special.gammaln(alpha).sum(-1)
    )
    np.testing.assert_allclose(
        _scipy_logdensity(P.ExpDirichlet, value, alpha=alpha), expected, rtol=1e-8
    )
    np.testing.assert_allclose(
        _torch_logdensity(P.ExpDirichlet, value, alpha=alpha), expected, rtol=1e-6
    )


@pytest.mark.parametrize("backend", ["scipy", "torch"])
def test_expdirichlet_draws(backend):
    def draw(alpha, n, seed):
        if backend == "scipy":
            return P.ExpDirichlet.SCIPY_DIST.rvs(alpha, size=n, random_state=seed)
        torch.manual_seed(seed)
        return P.ExpDirichlet.TORCH_DIST(torch.as_tensor(alpha)).sample((n,)).numpy()

    # Marginals of exp(y) are Beta(alpha_k, sum(alpha) - alpha_k)
    alpha = np.array([0.5, 1.0, 2.0, 3.0])
    draws = draw(alpha, 4000, 0)
    np.testing.assert_allclose(special.logsumexp(draws, axis=-1), 0.0, atol=1e-10)
    for k, a in enumerate(alpha):
        beta = stats.beta(a, alpha.sum() - a)
        assert stats.kstest(np.exp(draws[:, k]), beta.cdf).pvalue > 1e-3

    # Small concentrations put almost all mass on one category; log(Dirichlet
    # draws) would give -inf there
    alpha = np.full((2, 4), 1e-3)
    draws = draw(alpha, 4000, 1)
    assert draws.shape == (4000, 2, 4)
    assert np.isfinite(draws).all()
    np.testing.assert_allclose(special.logsumexp(draws, axis=-1), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.exp(draws).mean(0), 0.25, atol=0.03)


def _multinomial_reference(counts, probs):
    return (
        special.gammaln(counts.sum(-1) + 1)
        - special.gammaln(counts + 1).sum(-1)
        + (counts * np.log(probs)).sum(-1)
    )


@pytest.mark.parametrize(
    "cls, argname, transform",
    [
        (P.Multinomial, "theta", lambda p: p),
        (P.MultinomialLogit, "gamma", lambda p: np.log(p) + 3.0),  # unnormalized
        (P.MultinomialLogTheta, "log_theta", np.log),
    ],
)
def test_multinomial_torch_backend(cls, argname, transform):
    probs = _random_simplex(MULTIVARIATE_SHAPE)
    totals = RNG.integers(5, 30, MULTIVARIATE_SHAPE[:-1] + (1,))
    counts = np.stack(
        [RNG.multinomial(n, p) for n, p in zip(totals.ravel(), probs.reshape(-1, 4))]
    ).reshape(MULTIVARIATE_SHAPE)
    param = cls(**{argname: transform(probs)}, N=totals).as_observable()
    got = param.torch_dist_instance.log_prob(torch.as_tensor(counts)).numpy()
    np.testing.assert_allclose(got, _multinomial_reference(counts, probs), rtol=1e-6)


@pytest.mark.parametrize(
    "cls, argname, transform",
    [
        (P.Multinomial, "theta", lambda p: p),
        (P.MultinomialLogit, "gamma", lambda p: np.log(p) + 3.0),
        (P.MultinomialLogTheta, "log_theta", np.log),
    ],
)
def test_multinomial_draws_respect_rows(cls, argname, transform):
    """Batched draws use each row's own probabilities and totals."""
    probs = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.7]])
    totals = np.array([[1000], [2000]])
    draws, _ = cls(**{argname: transform(probs)}, N=totals).draw(50, seed=3)
    assert draws.shape == (50, 2, 4)
    np.testing.assert_array_equal(draws.sum(-1), np.broadcast_to(totals[:, 0], (50, 2)))
    np.testing.assert_allclose(draws.mean(0) / totals, probs, atol=0.02)


CDF_CASES = {
    "normal": (
        P.Normal,
        dict(mu=0.3, sigma=1.7),
        np.array([-40.0, -3.0, 0.1, 2.0, 40.0]),
    ),
    "lognormal": (
        P.LogNormal,
        dict(mu=0.3, sigma=0.7),
        np.array([1e-8, 0.5, 1.0, 3.0, 1e8]),
    ),
    "exponential": (P.Exponential, dict(beta=1.5), np.array([0.01, 0.5, 1.0, 3.0])),
    "gamma": (P.Gamma, dict(alpha=2.5, beta=1.5), np.array([0.01, 0.5, 1.0, 3.0])),
    "lomax": (P.Lomax, dict(lambda_=2.0, alpha=3.0), np.array([0.01, 0.5, 1.0, 3.0])),
    "halfnormal": (P.HalfNormal, dict(sigma=1.5), np.array([0.01, 0.5, 1.0, 3.0])),
    "beta": (P.Beta, dict(alpha=2.5, beta=1.5), np.array([0.01, 0.3, 0.6, 0.95])),
    "inversegamma": (
        P.InverseGamma,
        dict(alpha=2.5, beta=1.5),
        np.array([0.1, 0.5, 1.0, 3.0]),
    ),
    "expexponential": (
        P.ExpExponential,
        dict(beta=1.5),
        np.array([-3.0, -0.5, 0.0, 1.0]),
    ),
    "expgamma": (
        P.ExpGamma,
        dict(alpha=2.5, beta=1.5),
        np.array([-3.0, -0.5, 0.0, 1.0]),
    ),
    "explomax": (
        P.ExpLomax,
        dict(lambda_=2.0, alpha=3.0),
        np.array([-3.0, -0.5, 0.0, 1.0]),
    ),
}


class _LogOf:
    """CDF-like functions of log(X) for a frozen SciPy distribution of X"""

    def __init__(self, base):
        self.base = base

    def __getattr__(self, name):
        return lambda y: getattr(self.base, name)(np.exp(y))


def _reference_cdf(
    name, x, **p
):  # pylint: disable=unused-argument, too-many-return-statements
    if name == "normal":
        return stats.norm(p["mu"], p["sigma"])
    if name == "lognormal":
        return stats.lognorm(s=p["sigma"], scale=np.exp(p["mu"]))
    if name == "exponential":
        return stats.expon(scale=1 / p["beta"])
    if name == "gamma":
        return stats.gamma(a=p["alpha"], scale=1 / p["beta"])
    if name == "halfnormal":
        return stats.halfnorm(scale=p["sigma"])
    if name == "beta":
        return stats.beta(p["alpha"], p["beta"])
    if name == "inversegamma":
        return stats.invgamma(p["alpha"], scale=p["beta"])
    if name == "expexponential":
        return _LogOf(stats.expon(scale=1 / p["beta"]))
    if name == "expgamma":
        return _LogOf(stats.gamma(a=p["alpha"], scale=1 / p["beta"]))
    if name == "explomax":
        return _LogOf(stats.lomax(c=p["alpha"], scale=p["lambda_"]))
    return stats.lomax(c=p["alpha"], scale=p["lambda_"])


@pytest.mark.parametrize("name", list(CDF_CASES))
@pytest.mark.parametrize(
    "method, ref_method",
    [("cdf", "cdf"), ("ccdf", "sf"), ("log_cdf", "logcdf"), ("log_ccdf", "logsf")],
)
def test_cdf_like_backends(name, method, ref_method):
    cls, params, x = CDF_CASES[name]
    expected = getattr(_reference_cdf(name, x, **params), ref_method)(x)
    transform = getattr(cls, method)(x=x, **params)
    draws = {"x": x, **{k: np.asarray(v) for k, v in params.items()}}
    np.testing.assert_allclose(transform.run_np_torch_op(**draws), expected, rtol=1e-6)

    # PyTorch is only checked where its result is representable in float64
    torch_draws = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in draws.items()}
    try:
        got = transform.run_np_torch_op(**torch_draws).numpy()
    except NotImplementedError:
        pytest.skip(f"PyTorch does not implement {method} for {name}")
    finite = np.isfinite(expected) & (np.abs(expected) < 1e300)
    np.testing.assert_allclose(got[finite], expected[finite], rtol=1e-5, atol=1e-12)


def _const(value):
    return Constant(np.asarray(value))


def _unit(*shape):
    return RNG.uniform(0.1, 0.9, shape)


EXTREMES = np.array([-800.0, -30.0, -1.0, 0.0, 1.0, 30.0, 800.0])
TIMES = np.linspace(0, 10, 4)

# Each entry builds a transformation of constants
TRANSFORM_CASES = {
    "abs": lambda: ops.abs_(_const(_unit(3, 4) - 0.5)),
    "exp": lambda: ops.exp(_const(_unit(3, 4))),
    "log": lambda: ops.log(_const(_unit(3, 4))),
    "log1p_exp": lambda: ops.log1p_exp(_const(EXTREMES)),
    "sigmoid": lambda: ops.sigmoid(_const(EXTREMES)),
    "log_sigmoid": lambda: ops.log_sigmoid(_const(EXTREMES)),
    "normalize": lambda: ops.normalize(_const(_unit(3, 4))),
    "normalize_log": lambda: ops.normalize_log(_const(np.log(_unit(3, 4)))),
    "sum": lambda: ops.sum_(_const(_unit(3, 4))),
    "sum_keepdims": lambda: ops.sum_(_const(_unit(3, 4)), keepdims=True),
    "logsumexp": lambda: ops.logsumexp(_const(_unit(3, 4) * 50)),
    "logsumexp_keepdims": lambda: ops.logsumexp(
        _const(_unit(3, 4) * 50), keepdims=True
    ),
    "add": lambda: tp.AddParameter(_const(_unit(3, 1)), _const(_unit(1, 4))),
    "subtract": lambda: tp.SubtractParameter(_const(_unit(3, 1)), _const(_unit(1, 4))),
    "multiply": lambda: tp.MultiplyParameter(_const(_unit(3, 1)), _const(_unit(1, 4))),
    "divide": lambda: tp.DivideParameter(_const(_unit(3, 1)), _const(_unit(1, 4))),
    "power": lambda: tp.PowerParameter(_const(_unit(3, 1)), _const(_unit(1, 4))),
    "negate": lambda: tp.NegateParameter(_const(_unit(3, 4))),
    "exponential_growth": lambda: ops.exponential_growth(
        t=_const(TIMES), A=_const(_unit(3, 1)), r=_const(_unit(3, 1))
    ),
    "log_exponential_growth": lambda: ops.log_exponential_growth(
        t=_const(TIMES), log_A=_const(np.log(_unit(3, 1))), r=_const(_unit(3, 1))
    ),
    "binary_exponential_growth": lambda: ops.binary_exponential_growth(
        A=_const(_unit(3, 4)), r=_const(_unit(3, 4))
    ),
    "binary_log_exponential_growth": lambda: ops.binary_log_exponential_growth(
        log_A=_const(np.log(_unit(3, 4))), r=_const(_unit(3, 4))
    ),
    "sigmoid_growth": lambda: ops.sigmoid_growth(
        t=_const(TIMES),
        A=_const(_unit(3, 1)),
        r=_const(_unit(3, 1)),
        c=_const(_unit(3, 1) * 5),
    ),
    "log_sigmoid_growth": lambda: ops.log_sigmoid_growth(
        t=_const(TIMES),
        log_A=_const(np.log(_unit(3, 1))),
        r=_const(_unit(3, 1)),
        c=_const(_unit(3, 1) * 5),
    ),
    "sigmoid_growth_init_param": lambda: ops.sigmoid_growth_init_param(
        t=_const(TIMES),
        x0=_const(_unit(3, 1)),
        r=_const(_unit(3, 1)),
        c=_const(_unit(3, 1) + 1),
    ),
    "log_sigmoid_growth_init_param": lambda: ops.log_sigmoid_growth_init_param(
        t=_const(TIMES),
        log_x0=_const(np.log(_unit(3, 1))),
        r=_const(_unit(3, 1)),
        c=_const(np.log(_unit(3, 1) + 1)),
    ),
    "convolve_sequence": lambda: ops.convolve_sequence(
        weights=_const(RNG.normal(size=(2, 3, 4))),
        ordinals=_const(RNG.integers(0, 4, size=(2, 6))),
    ),
}


@pytest.mark.parametrize("name", list(TRANSFORM_CASES))
def test_transform_backends(name):
    transform = TRANSFORM_CASES[name]()
    np_result = np.asarray(
        transform.run_np_torch_op(
            **{k: np.asarray(p.value) for k, p in transform._parents.items()}
        )
    )
    torch_result = transform.torch_parametrization.detach().cpu().numpy()
    assert np_result.shape == torch_result.shape == transform.shape
    assert np.isfinite(torch_result).all()
    np.testing.assert_allclose(torch_result, np_result, rtol=1e-6, atol=1e-10)


def _reference_convolution(weights, ordinals):
    """Convolution with broadcasting over the batch dimensions"""
    k = weights.shape[-2]
    batch = np.broadcast_shapes(weights.shape[:-2], ordinals.shape[:-1])
    weights = np.broadcast_to(weights, batch + weights.shape[-2:])
    ordinals = np.broadcast_to(ordinals, batch + ordinals.shape[-1:])
    out = np.empty(batch + (ordinals.shape[-1] - k + 1,))
    for idx in np.ndindex(batch):
        for i in range(out.shape[-1]):
            out[idx + (i,)] = weights[idx][np.arange(k), ordinals[idx][i : i + k]].sum()
    return out


@pytest.mark.parametrize(
    "weights_shape, ordinals_shape",
    [
        ((3, 4), (7,)),
        ((3, 4), (2, 7)),
        ((3, 4), (2, 5, 7)),
        ((2, 3, 4), (7,)),
        ((2, 3, 4), (2, 7)),
        ((2, 3, 4), (1, 7)),
        ((1, 3, 4), (5, 7)),
        ((2, 1, 3, 4), (5, 7)),
        ((2, 1, 3, 4), (1, 5, 7)),
        ((5, 1, 3, 4), (2, 7)),
        ((2, 5, 3, 4), (5, 7)),
    ],
)
def test_convolution_batch_broadcasting(weights_shape, ordinals_shape):
    weights = RNG.normal(size=weights_shape)
    ordinals = RNG.integers(0, 4, size=ordinals_shape)
    expected = _reference_convolution(weights, ordinals)
    transform = ops.convolve_sequence(
        weights=Constant(weights), ordinals=Constant(ordinals)
    )
    assert transform.shape == expected.shape
    np.testing.assert_allclose(
        transform.run_np_torch_op(weights=weights, ordinals=ordinals), expected
    )
    np.testing.assert_allclose(
        transform.run_np_torch_op(
            weights=torch.as_tensor(weights), ordinals=torch.as_tensor(ordinals)
        ).numpy(),
        expected,
    )
