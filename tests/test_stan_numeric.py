# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Numerical tests of generated Stan programs.

These tests compile small SciStanPy models with CmdStan and compare Stan's
log densities, random number generators, and transformed parameters with
independent references. Compiled executables are cached in the directory given
by the ``SCISTANPY_TEST_STAN_CACHE`` environment variable (default: a folder in
the system temporary directory). Deselect with ``-m "not stan"``.
"""

# pylint: disable=missing-function-docstring, redefined-outer-name

import os
import tempfile
import warnings

import numpy as np
import pytest
from indexing_cases import SHAPES as INDEX_SHAPES
from indexing_cases import describe, numpy_result, sample_patterns, unsupported_reason
from scipy import special, stats

import scistanpy as ssp
from scistanpy.model import stan
from scistanpy.model.components import parameters as P

cmdstanpy = pytest.importorskip("cmdstanpy")
try:
    cmdstanpy.cmdstan_path()
except ValueError:  # pragma: no cover
    pytest.skip("CmdStan is not installed", allow_module_level=True)

pytestmark = pytest.mark.stan
ops = ssp.operations

CACHE_DIR = os.environ.get(
    "SCISTANPY_TEST_STAN_CACHE",
    os.path.join(tempfile.gettempdir(), "scistanpy_test_stan_cache"),
)


def build_model(builder):
    class TestModel(ssp.Model):
        def __init__(self):
            super().__init__()
            builder(self)

    return TestModel()


def compile_model(model, name):
    output_dir = os.path.join(CACHE_DIR, name)
    os.makedirs(output_dir, exist_ok=True)
    return model.to_stan(output_dir=output_dir)


def fixed_param_sample(stan_model, data, inits=None, iter_sampling=1, seed=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return stan_model.sample(
            data=data,
            inits=inits,
            chains=1,
            iter_warmup=0,
            adapt_engaged=False,
            iter_sampling=iter_sampling,
            fixed_param=True,
            show_progress=False,
            seed=seed,
            sig_figs=18,
            precision="double",
        ).inference_obj


def stan_lp(stan_model, params, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return stan_model.log_prob(
            params=params, data=data, jacobian=False, sig_figs=18
        )["lp__"].item()


# ---------------------------------------------------------------------------
# Log densities of latent variables
# ---------------------------------------------------------------------------
V3 = np.array([0.4, 1.3, 2.2])  # positive values in (0, 1) and above
U3 = np.array([0.2, 0.5, 0.9])  # values in (0, 1)
R3 = np.array([-0.7, 0.3, 1.1])  # real values

# name: class, parameters, two values, reference log density
LATENT = {
    "normal": (
        P.Normal,
        dict(mu=np.array([0.1, -0.3, 0.5]), sigma=np.array([0.5, 1.0, 2.0])),
        (R3, R3[::-1]),
        lambda x, mu, sigma: stats.norm(mu, sigma).logpdf(x),
    ),
    "halfnormal": (
        P.HalfNormal,
        dict(sigma=np.array([0.5, 1.0, 2.0])),
        (V3, V3[::-1]),
        lambda x, sigma: stats.halfnorm(scale=sigma).logpdf(x),
    ),
    "lognormal": (
        P.LogNormal,
        dict(mu=np.array([0.1, -0.3, 0.5]), sigma=np.array([0.5, 1.0, 2.0])),
        (V3, V3[::-1]),
        lambda x, mu, sigma: stats.lognorm(s=sigma, scale=np.exp(mu)).logpdf(x),
    ),
    "beta": (
        P.Beta,
        dict(alpha=np.array([0.7, 2.0, 3.0]), beta=np.array([1.5, 2.5, 0.8])),
        (U3, U3[::-1]),
        lambda x, alpha, beta: stats.beta(alpha, beta).logpdf(x),
    ),
    "gamma": (
        P.Gamma,
        dict(alpha=np.array([0.7, 2.0, 3.0]), beta=np.array([1.5, 2.5, 0.8])),
        (V3, V3[::-1]),
        lambda x, alpha, beta: stats.gamma(alpha, scale=1 / beta).logpdf(x),
    ),
    "expgamma": (
        P.ExpGamma,
        dict(alpha=np.array([0.7, 2.0, 3.0]), beta=np.array([1.5, 2.5, 0.8])),
        (R3, R3[::-1]),
        lambda y, alpha, beta: stats.gamma(alpha, scale=1 / beta).logpdf(np.exp(y)) + y,
    ),
    "inversegamma": (
        P.InverseGamma,
        dict(alpha=np.array([0.7, 2.0, 3.0]), beta=np.array([1.5, 2.5, 0.8])),
        (V3, V3[::-1]),
        lambda x, alpha, beta: stats.invgamma(alpha, scale=beta).logpdf(x),
    ),
    "exponential": (
        P.Exponential,
        dict(beta=np.array([1.5, 2.5, 0.8])),
        (V3, V3[::-1]),
        lambda x, beta: stats.expon(scale=1 / beta).logpdf(x),
    ),
    "expexponential": (
        P.ExpExponential,
        dict(beta=np.array([1.5, 2.5, 0.8])),
        (R3, R3[::-1]),
        lambda y, beta: stats.expon(scale=1 / beta).logpdf(np.exp(y)) + y,
    ),
    "lomax": (
        P.Lomax,
        dict(lambda_=np.array([1.5, 2.5, 0.8]), alpha=np.array([0.7, 2.0, 3.0])),
        (V3, V3[::-1]),
        lambda x, lambda_, alpha: stats.lomax(alpha, scale=lambda_).logpdf(x),
    ),
    "explomax": (
        P.ExpLomax,
        dict(lambda_=np.array([1.5, 2.5, 0.8]), alpha=np.array([0.7, 2.0, 3.0])),
        (R3, R3[::-1]),
        lambda y, lambda_, alpha: stats.lomax(alpha, scale=lambda_).logpdf(np.exp(y))
        + y,
    ),
    "explomax_scalar_alpha": (
        P.ExpLomax,
        dict(lambda_=np.array([1.5, 2.5, 0.8]), alpha=2.0),
        (R3, R3[::-1]),
        lambda y, lambda_, alpha: stats.lomax(alpha, scale=lambda_).logpdf(np.exp(y))
        + y,
    ),
}
Y_OBS = np.array([0.3, -0.2, 0.8])  # data for the Normal children of the latents

# Simplex-valued latents and discrete observables
ALPHA = np.array([[0.8, 1.5, 2.0, 3.0], [2.0, 0.6, 1.0, 4.0]])
COUNTS = np.array([[3, 5, 0, 9], [1, 0, 4, 2]])
THETA = (
    np.array([[0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]]),
    np.array([[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4]]),
)
LOGITS = (np.array([[0.5, -1.0, 0.2, 0.0], [1.0, 0.3, -0.3, 2.0]]), np.zeros((2, 4)))
RATES = (np.array([0.5, 2.0, 4.0]), np.array([1.0, 3.0, 1.5]))
PROBS = (np.array([0.2, 0.5, 0.7]), np.array([0.6, 0.1, 0.4]))
POIS = np.array([0, 3, 6])
BINOM_N, BINOM_K = np.array([5, 10, 20]), np.array([1, 4, 15])


def _latent_builder(m):
    for name, (cls, params, _, _) in LATENT.items():
        x = cls(**params, shape=(3,))
        setattr(m, f"x_{name}", x)
        setattr(m, f"y_{name}", P.Normal(mu=x, sigma=1.0))
    m.theta = P.Dirichlet(alpha=ALPHA, shape=(2, 4))
    m.counts_dir = P.Multinomial(theta=m.theta, N=COUNTS.sum(-1, keepdims=True))
    m.lt = P.ExpDirichlet(alpha=ALPHA, shape=(2, 4))
    m.counts_lt = P.MultinomialLogTheta(log_theta=m.lt, N=COUNTS.sum(-1, keepdims=True))
    m.logits = P.Normal(mu=0.0, sigma=1.0, shape=(2, 4))
    m.counts_logit = P.MultinomialLogit(gamma=m.logits, N=COUNTS.sum(-1, keepdims=True))
    m.rate = P.Exponential(beta=0.5, shape=(3,))
    m.counts_pois = P.Poisson(lambda_=m.rate)
    m.prob = P.Beta(alpha=2.0, beta=3.0, shape=(3,))
    m.counts_binom = P.Binomial(N=BINOM_N, theta=m.prob)


@pytest.fixture(scope="module")
def latent_model():
    model = build_model(_latent_builder)
    data = {f"y_{name}": Y_OBS for name in LATENT} | {
        "counts_dir": COUNTS,
        "counts_lt": COUNTS,
        "counts_logit": COUNTS,
        "counts_pois": POIS,
        "counts_binom": BINOM_K,
    }
    base = {f"x_{name}": values[0] for name, (_, _, values, _) in LATENT.items()} | {
        "theta": THETA[0],
        "logits": LOGITS[0],
        "rate": RATES[0],
        "prob": PROBS[0],
    }
    base |= model.lt.get_stan_inits(np.log(THETA[0]), {})
    return model, compile_model(model, "latent_densities"), data, base


def _delta(stan_model, data, base, update):
    return stan_lp(stan_model, base | update, data) - stan_lp(stan_model, base, data)


@pytest.mark.parametrize("name", list(LATENT))
def test_latent_log_density(latent_model, name):
    _, stan_model, data, base = latent_model
    _, params, (v0, v1), reference = LATENT[name]
    expected = (
        reference(v1, **params).sum()
        - reference(v0, **params).sum()
        + stats.norm(v1, 1).logpdf(Y_OBS).sum()
        - stats.norm(v0, 1).logpdf(Y_OBS).sum()
    )
    got = _delta(stan_model, data, base, {f"x_{name}": v1})
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)


def _multinomial_kernel(counts, log_p):
    return (counts * log_p).sum()


def test_dirichlet_multinomial_log_density(latent_model):
    _, stan_model, data, base = latent_model
    expected = sum(
        (stats.dirichlet(a).logpdf(t1) - stats.dirichlet(a).logpdf(t0))
        for a, t0, t1 in zip(ALPHA, *THETA)
    ) + _multinomial_kernel(COUNTS, np.log(THETA[1]) - np.log(THETA[0]))
    got = _delta(stan_model, data, base, {"theta": THETA[1]})
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_expdirichlet_multinomial_log_theta_log_density(latent_model):
    """Without the Jacobian, Stan's Exp-Dirichlet term is alpha . y (the ILR Jacobian
    cancels the -y_K term of the coordinate density)."""
    model, stan_model, data, base = latent_model
    y0, y1 = np.log(THETA[0]), np.log(THETA[1])
    expected = (ALPHA * (y1 - y0)).sum() + _multinomial_kernel(COUNTS, y1 - y0)
    got = _delta(stan_model, data, base, model.lt.get_stan_inits(y1, {}))
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_multinomial_logit_log_density(latent_model):
    _, stan_model, data, base = latent_model
    expected = (
        stats.norm.logpdf(LOGITS[1]).sum()
        - stats.norm.logpdf(LOGITS[0]).sum()
        + _multinomial_kernel(
            COUNTS,
            special.log_softmax(LOGITS[1], -1) - special.log_softmax(LOGITS[0], -1),
        )
    )
    got = _delta(stan_model, data, base, {"logits": LOGITS[1]})
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_poisson_binomial_log_density(latent_model):
    _, stan_model, data, base = latent_model
    expected = (
        stats.expon(scale=2).logpdf(RATES[1]).sum()
        - stats.expon(scale=2).logpdf(RATES[0]).sum()
        + stats.poisson(RATES[1]).logpmf(POIS).sum()
        - stats.poisson(RATES[0]).logpmf(POIS).sum()
    )
    np.testing.assert_allclose(
        _delta(stan_model, data, base, {"rate": RATES[1]}), expected, rtol=1e-6
    )
    expected = (
        stats.beta(2, 3).logpdf(PROBS[1]).sum()
        - stats.beta(2, 3).logpdf(PROBS[0]).sum()
        + stats.binom(BINOM_N, PROBS[1]).logpmf(BINOM_K).sum()
        - stats.binom(BINOM_N, PROBS[0]).logpmf(BINOM_K).sum()
    )
    np.testing.assert_allclose(
        _delta(stan_model, data, base, {"prob": PROBS[1]}), expected, rtol=1e-6
    )


def test_prior_inits_are_accepted(latent_model):
    """Prior draws are valid initial values for every Stan parameter."""
    _, stan_model, data, base = latent_model
    inits = stan_model._get_sample_init(chains=2, seed=0)  # pylint: disable=W0212
    assert set(inits[0]) == set(base)
    for chain_inits in inits:
        assert np.isfinite(stan_lp(stan_model, chain_inits, data))


def test_expdirichlet_raw_inits_round_trip(latent_model):
    """The raw initial values reproduce the requested log-simplex in Stan."""
    _, stan_model, data, base = latent_model
    obj = fixed_param_sample(stan_model, data, inits=base)
    np.testing.assert_allclose(
        obj.posterior["lt"].values[0, 0], np.log(THETA[0]), rtol=1e-6
    )


def test_results_record_sampled_data(latent_model):
    """Results store the data used for sampling, not the model's default data."""
    model, stan_model, data, base = latent_model
    model.default_data = {name: np.asarray(value) + 1 for name, value in data.items()}
    try:
        obj = fixed_param_sample(stan_model, data, inits=base)
    finally:
        model.default_data = None
    for name, value in data.items():
        np.testing.assert_array_equal(
            obj.observed_data[name].values.reshape(np.shape(value)), value
        )


# ---------------------------------------------------------------------------
# Random number generators (posterior predictive draws)
# ---------------------------------------------------------------------------
N_PPC = 4000

# name: class, parameters, shape, reference SciPy frozen distribution
PPC = {
    "normal": (P.Normal, dict(mu=0.5, sigma=2.0), (3,), stats.norm(0.5, 2.0)),
    "halfnormal": (P.HalfNormal, dict(sigma=2.0), (3,), stats.halfnorm(scale=2.0)),
    "lognormal": (
        P.LogNormal,
        dict(mu=0.5, sigma=0.4),
        (3,),
        stats.lognorm(0.4, scale=np.exp(0.5)),
    ),
    "beta": (P.Beta, dict(alpha=2.0, beta=3.0), (3,), stats.beta(2.0, 3.0)),
    "gamma": (P.Gamma, dict(alpha=2.0, beta=3.0), (3,), stats.gamma(2.0, scale=1 / 3)),
    "expgamma": (
        P.ExpGamma,
        dict(alpha=0.5, beta=3.0),
        (3,),
        stats.loggamma(0.5, loc=-np.log(3)),
    ),
    "inversegamma": (
        P.InverseGamma,
        dict(alpha=3.0, beta=2.0),
        (3,),
        stats.invgamma(3.0, scale=2.0),
    ),
    "exponential": (P.Exponential, dict(beta=2.0), (3,), stats.expon(scale=0.5)),
    "expexponential": (
        P.ExpExponential,
        dict(beta=2.0),
        (3,),
        stats.gumbel_l(loc=-np.log(2.0)),
    ),
    "lomax": (P.Lomax, dict(lambda_=2.0, alpha=3.0), (3,), stats.lomax(3.0, scale=2.0)),
    "normal_vector": (
        P.Normal,
        dict(mu=np.array([0.0, 5.0, -5.0]), sigma=1.0),
        (3,),
        [stats.norm(0.0, 1.0), stats.norm(5.0, 1.0), stats.norm(-5.0, 1.0)],
    ),
    "normal_2d": (P.Normal, dict(mu=1.0, sigma=0.5), (2, 3), stats.norm(1.0, 0.5)),
    "poisson": (P.Poisson, dict(lambda_=3.0), (3,), stats.poisson(3.0)),
    "binomial": (P.Binomial, dict(N=10, theta=0.3), (3,), stats.binom(10, 0.3)),
}
PPC_ALPHA = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
PPC_N = np.array([[100], [200]])


def _ppc_builder(m):
    for name, (cls, params, shape, _) in PPC.items():
        setattr(m, name, cls(**params, shape=shape))
    m.dirichlet = P.Dirichlet(alpha=PPC_ALPHA, shape=(2, 4))
    m.expdirichlet = P.ExpDirichlet(alpha=PPC_ALPHA, shape=(2, 4))
    m.expdirichlet_small = P.ExpDirichlet(alpha=np.full((2, 4), 1e-3), shape=(2, 4))
    m.multinomial = P.Multinomial(theta=PPC_ALPHA / 10, N=PPC_N)
    m.multinomial_logit = P.MultinomialLogit(gamma=np.log(PPC_ALPHA) + 1.0, N=PPC_N)
    m.multinomial_log_theta = P.MultinomialLogTheta(
        log_theta=np.log(PPC_ALPHA / 10), N=PPC_N
    )


@pytest.fixture(scope="module")
def ppc_draws():
    model = build_model(_ppc_builder)
    data = model.draw(1, seed=0)
    data = {name: data[name][0] for name in model.observable_dict}
    stan_model = compile_model(model, "ppc")
    return fixed_param_sample(
        stan_model, data, iter_sampling=N_PPC
    ).posterior_predictive


@pytest.mark.parametrize("name", list(PPC))
def test_ppc_distribution(ppc_draws, name):
    _, _, shape, reference = PPC[name]
    draws = ppc_draws[name].values.reshape(N_PPC, *shape)
    references = reference if isinstance(reference, list) else [reference] * shape[-1]
    for index in np.ndindex(shape):
        sample = draws[(slice(None), *index)]
        ref = references[index[-1]]
        if isinstance(ref.dist, stats.rv_discrete):
            assert abs(sample.mean() - ref.mean()) < 5 * ref.std() / np.sqrt(N_PPC)
            assert abs(sample.var() / ref.var() - 1) < 0.15
        else:
            assert stats.kstest(sample, ref.cdf).pvalue > 1e-4, index


def test_ppc_multivariate(ppc_draws):
    expected = PPC_ALPHA / PPC_ALPHA.sum(-1, keepdims=True)
    dirichlet = ppc_draws["dirichlet"].values[0]
    np.testing.assert_allclose(dirichlet.sum(-1), 1.0, rtol=1e-6)
    np.testing.assert_allclose(dirichlet.mean(0), expected, atol=0.01)
    expdirichlet = np.exp(ppc_draws["expdirichlet"].values[0])
    np.testing.assert_allclose(expdirichlet.sum(-1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(expdirichlet.mean(0), expected, atol=0.01)

    # log(dirichlet_rng) would give -inf for small concentrations
    small = ppc_draws["expdirichlet_small"].values[0]
    assert np.isfinite(small).all()
    np.testing.assert_allclose(special.logsumexp(small, axis=-1), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.exp(small).mean(0), 0.25, atol=0.05)
    for name in ("multinomial", "multinomial_logit", "multinomial_log_theta"):
        counts = ppc_draws[name].values[0]
        np.testing.assert_array_equal(
            counts.sum(-1), np.broadcast_to(PPC_N[:, 0], (N_PPC, 2))
        )
        np.testing.assert_allclose(counts.mean(0) / PPC_N, expected, atol=0.01)


EXPGAMMA_RNG_PROGRAM = """
functions {
#include expgamma.stanfunctions
}
data {
  int<lower=1> K;
  vector<lower=0>[K] alpha;
  vector<lower=0>[K] beta;
}
generated quantities {
  array[K] real boosted = expgamma_rng(alpha, beta);
  array[K] real naive;
  for (k in 1:K) {
    naive[k] = log(gamma_rng(alpha[k], beta[k]));
  }
}
"""


def compile_program(name, program):
    """Compile a standalone Stan program that can include SciStanPy functions."""
    output_dir = os.path.join(CACHE_DIR, name)
    os.makedirs(output_dir, exist_ok=True)
    stan_file = os.path.join(output_dir, f"{name}.stan")

    # Rewriting an unchanged file would force recompilation
    existing = None
    if os.path.exists(stan_file):
        with open(stan_file, encoding="utf-8") as f:
            existing = f.read()
    if existing != program:
        with open(stan_file, "w", encoding="utf-8") as f:
            f.write(program)

    return cmdstanpy.CmdStanModel(
        stan_file=stan_file,
        stanc_options={"include-paths": list(stan.STAN_INCLUDE_PATHS)},
    )


def generated_quantities(stan_model, data, iter_sampling=1, seed=2):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return stan_model.sample(
            data=data,
            chains=1,
            iter_sampling=iter_sampling,
            fixed_param=True,
            show_progress=False,
            seed=seed,
            sig_figs=18,
        )


def test_expgamma_rng_matches_log_gamma_rng():
    """expgamma_rng has the same distribution as log(gamma_rng) where the latter
    does not underflow."""
    alpha = np.array([0.05, 0.5, 2.0, 10.0])
    beta = np.array([3.0, 0.5, 1.0, 2.0])
    fit = generated_quantities(
        compile_program("expgamma_rng", EXPGAMMA_RNG_PROGRAM),
        {"K": len(alpha), "alpha": alpha, "beta": beta},
        iter_sampling=N_PPC,
    )
    boosted, naive = fit.stan_variable("boosted"), fit.stan_variable("naive")
    assert np.isfinite(naive).all()
    for k in range(len(alpha)):
        assert stats.ks_2samp(boosted[:, k], naive[:, k]).pvalue > 1e-4, alpha[k]


STABLE_FUNCTIONS_PROGRAM = """
functions {
#include stable_normal_cdflike.stanfunctions
#include expdirichlet.stanfunctions
}
data {
  int<lower=1> N;
  vector[N] z;
  int<lower=2> K;
  vector<lower=0>[K] alpha;
}
generated quantities {
  vector[N] lcdf_stable = normal_lcdf_custom(z, 0.3, 1.7);
  vector[N] lccdf_stable = normal_lccdf_custom(z, 0.3, 1.7);
  vector[N] ln_lcdf_stable = lognormal_lcdf_custom(exp(z), 0.3, 1.7);
  vector[N] ln_lccdf_stable = lognormal_lccdf_custom(exp(z), 0.3, 1.7);
  vector[N] lcdf_naive;
  vector[N] lccdf_naive;
  vector[N] ln_lcdf_naive;
  vector[N] ln_lccdf_naive;
  for (n in 1:N) {
    lcdf_naive[n] = normal_lcdf(z[n] | 0.3, 1.7);
    lccdf_naive[n] = normal_lccdf(z[n] | 0.3, 1.7);
    ln_lcdf_naive[n] = lognormal_lcdf(exp(z[n]) | 0.3, 1.7);
    ln_lccdf_naive[n] = lognormal_lccdf(exp(z[n]) | 0.3, 1.7);
  }
  vector[K] dirichlet_stable = expdirichlet_rng(alpha);
  vector[K] dirichlet_naive = log(dirichlet_rng(alpha));
}
"""


def test_stable_stan_functions_match_builtins():
    """The custom normal and log-normal log-CDF/log-CCDF match Stan's built-in
    functions where those are accurate, and expdirichlet_rng has the same
    distribution as log(dirichlet_rng) where the latter does not underflow."""
    # Values (on the log scale for the log-normal) within 5 standard deviations,
    # where the built-in functions are accurate
    z = 0.3 + 1.7 * np.linspace(-5.0, 5.0, 41)
    alpha = np.array([0.5, 1.0, 2.0, 3.0])
    fit = generated_quantities(
        compile_program("stable_functions", STABLE_FUNCTIONS_PROGRAM),
        {"N": len(z), "z": z, "K": len(alpha), "alpha": alpha},
        iter_sampling=N_PPC,
    )
    for name in ("lcdf", "lccdf", "ln_lcdf", "ln_lccdf"):
        np.testing.assert_allclose(
            fit.stan_variable(f"{name}_stable")[0],
            fit.stan_variable(f"{name}_naive")[0],
            rtol=1e-6,
            err_msg=name,
        )

    stable = fit.stan_variable("dirichlet_stable")
    naive = fit.stan_variable("dirichlet_naive")
    assert np.isfinite(naive).all()
    for k in range(len(alpha)):
        assert stats.ks_2samp(stable[:, k], naive[:, k]).pvalue > 1e-4, alpha[k]


# ---------------------------------------------------------------------------
# Transformed parameters, indexing, and CDF-like functions
# ---------------------------------------------------------------------------
INPUTS = {
    "a": np.array(
        [[0.5, -1.0, 2.0, 0.1], [1.5, 0.3, -0.7, 0.0], [-2.0, 0.8, 1.1, -0.4]]
    ),
    "b": np.array([0.2, -0.5, 1.0, 0.7]),
    "c": np.array(1.7),
    "d": np.array([[0.5, 1.0, 2.0, 0.1], [1.5, 0.3, 0.7, 0.2], [2.0, 0.8, 1.1, 0.4]]),
    "e": np.arange(24.0).reshape(2, 3, 4) / 10 - 1,
    "s": np.array([[0.5], [1.5], [2.5]]),
    "w": np.arange(12.0).reshape(3, 4) / 4 - 1,
    "wb": np.arange(24.0).reshape(2, 3, 4) / 8 - 1,
    "wf": np.arange(24.0).reshape(2, 1, 3, 4) / 6 - 2,
    "pos": np.array([0.3, 0.9, 1.4, 2.2]),
    "mu_h": np.array(0.3),
    "sig_h": np.array(1.7),
}
SEQ = np.array([0, 1, 2, 3, 1, 2, 0])
SEQ2 = np.array([[0, 1, 2, 3, 1, 2, 0], [3, 3, 0, 1, 2, 0, 1]])
SEQ5 = np.random.default_rng(5).integers(0, 4, size=(5, 7))
TIME = np.arange(3.0)[:, None]
XPOS = np.array([0.2, 0.7, 1.5, 3.0])
X01 = np.array([0.1, 0.4, 0.6, 0.9])


def _sigmoid(x):
    return special.expit(x)


def _conv(w, seq):
    """Convolution with broadcasting over the batch dimensions"""
    k = w.shape[-2]
    batch = np.broadcast_shapes(w.shape[:-2], seq.shape[:-1])
    w = np.broadcast_to(w, batch + w.shape[-2:])
    seq = np.broadcast_to(seq, batch + seq.shape[-1:])
    out = np.empty(batch + (seq.shape[-1] - k + 1,))
    for idx in np.ndindex(batch):
        for i in range(out.shape[-1]):
            out[idx + (i,)] = w[idx][np.arange(k), seq[idx][i : i + k]].sum()
    return out


def _transform_cases():
    """name -> (builder taking the model, expected value)"""
    a, b, c, d, e, s, w, pos = (INPUTS[k] for k in "a b c d e s w pos".split())
    wb, wf = INPUTS["wb"], INPUTS["wf"]
    cases = {
        "t_add": (lambda m: m.a + m.b, a + b),
        "t_sub": (lambda m: m.a - m.b, a - b),
        "t_mul": (lambda m: m.a * m.b, a * b),
        "t_div": (lambda m: m.a / m.d, a / d),
        "t_pow": (lambda m: m.d**2.0, d**2),
        "t_neg": (lambda m: -m.a, -a),
        "t_square": (lambda m: m.a * m.a, a * a),
        "t_outer": (lambda m: m.s * m.b, s * b),
        "t_scalar": (lambda m: m.c * m.a, c * a),
        "t_exp": (lambda m: ops.exp(m.a), np.exp(a)),
        "t_log": (lambda m: ops.log(m.d), np.log(d)),
        "t_abs": (lambda m: ops.abs_(m.a), np.abs(a)),
        "t_sigmoid": (lambda m: ops.sigmoid(m.a), _sigmoid(a)),
        "t_log_sigmoid": (lambda m: ops.log_sigmoid(m.a), np.log(_sigmoid(a))),
        "t_log1p_exp": (lambda m: ops.log1p_exp(m.a), np.logaddexp(0, a)),
        "t_normalize": (lambda m: ops.normalize(m.d), d / d.sum(-1, keepdims=True)),
        "t_normalize_log": (
            lambda m: ops.normalize_log(m.a),
            a - special.logsumexp(a, -1, keepdims=True),
        ),
        "t_sum": (lambda m: ops.sum_(m.a), a.sum(-1)),
        "t_sum_keep": (
            lambda m: ops.sum_(m.a, keepdims=True),
            a.sum(-1, keepdims=True),
        ),
        "t_logsumexp": (lambda m: ops.logsumexp(m.a), special.logsumexp(a, -1)),
        "t_sum_3d": (lambda m: ops.sum_(m.e), e.sum(-1)),
        "t_sum_1d": (lambda m: ops.sum_(m.b), b.sum()),
        "t_sum_unnamed": (lambda m: ops.sum_(m.a) * 2.0, a.sum(-1) * 2),
        "g_exp": (
            lambda m: ops.exponential_growth(t=TIME, A=m.pos, r=m.b),
            pos * np.exp(b * TIME),
        ),
        "g_log_exp": (
            lambda m: ops.log_exponential_growth(t=TIME, log_A=m.b, r=m.b),
            b + b * TIME,
        ),
        "g_sigmoid": (
            lambda m: ops.sigmoid_growth(t=TIME, A=m.pos, r=m.b, c=m.c),
            pos * _sigmoid(b * (TIME - c)),
        ),
        "g_log_sigmoid": (
            lambda m: ops.log_sigmoid_growth(t=TIME, log_A=m.b, r=m.b, c=m.c),
            b + np.log(_sigmoid(b * (TIME - c))),
        ),
        "g_sigmoid_init": (
            lambda m: ops.sigmoid_growth_init_param(t=TIME, x0=m.pos, r=m.b, c=m.c),
            pos * np.exp(np.logaddexp(0, b * c) - np.logaddexp(0, b * (c - TIME))),
        ),
        "g_log_sigmoid_init": (
            lambda m: ops.log_sigmoid_growth_init_param(
                t=TIME, log_x0=m.b, r=m.b, c=m.c
            ),
            b + np.logaddexp(0, b * c) - np.logaddexp(0, b * (c - TIME)),
        ),
        "g_binary_exp": (
            lambda m: ops.binary_exponential_growth(A=m.pos, r=m.b),
            pos * np.exp(b),
        ),
        "g_binary_log_exp": (
            lambda m: ops.binary_log_exponential_growth(log_A=m.b, r=m.b),
            2 * b,
        ),
        "conv": (
            lambda m: ops.convolve_sequence(weights=m.w, ordinals=SEQ),
            _conv(w, SEQ),
        ),
        "conv_shared_weights": (
            lambda m: ops.convolve_sequence(weights=m.w, ordinals=SEQ2),
            _conv(w, SEQ2),
        ),
        "conv_shared_sequence": (
            lambda m: ops.convolve_sequence(weights=m.wb, ordinals=SEQ),
            _conv(wb, SEQ),
        ),
        "conv_paired": (
            lambda m: ops.convolve_sequence(weights=m.wb, ordinals=SEQ2),
            _conv(wb, SEQ2),
        ),
        "conv_outer": (
            lambda m: ops.convolve_sequence(weights=m.wf, ordinals=SEQ5),
            _conv(wf, SEQ5),
        ),
        "i_row": (lambda m: m.a[1], a[1]),
        "i_col": (lambda m: m.a[:, 2], a[:, 2]),
        "i_ellipsis": (lambda m: m.e[..., 0], e[..., 0]),
        "i_rows": (lambda m: m.a[np.array([2, 0])], a[np.array([2, 0])]),
        "i_cols": (lambda m: m.a[:, np.array([3, 1])], a[:, np.array([3, 1])]),
        "i_block": (lambda m: m.a[1:3, 1:3], a[1:3, 1:3]),
        "i_stop": (lambda m: m.b[1:4], b[1:4]),
        "i_unnamed": (lambda m: (m.a * 2.0)[1], (a * 2.0)[1]),
        "i_scalar": (lambda m: m.a[np.int64(2), 1], a[2, 1]),
        "i_newaxis": (lambda m: m.b[None, :] + m.a, b[None, :] + a),
        "i_singleton": (lambda m: m.s[:, 0], s[:, 0]),
        "i_negative": (lambda m: m.a[-1, -2:], a[-1, -2:]),
    }

    # CDF-like functions
    def add_cdfs(name, cls, x, params, reference):
        for method, ref_method in (
            ("cdf", "cdf"),
            ("ccdf", "sf"),
            ("log_cdf", "logcdf"),
            ("log_ccdf", "logsf"),
        ):
            cases[f"{name}_{method}"] = (
                lambda m, method=method: getattr(cls, method)(
                    x=x(m) if callable(x) else x,
                    **{k: v(m) if callable(v) else v for k, v in params.items()},
                ),
                getattr(reference, ref_method)(x(INPUTS) if callable(x) else x),
            )

    add_cdfs(
        "normal",
        P.Normal,
        XPOS,
        dict(mu=lambda m: m["b"], sigma=1.5),
        stats.norm(INPUTS["b"], 1.5),
    )
    add_cdfs(
        "unitnormal",
        P.UnitNormal,
        lambda m: m["b"],
        dict(mu=0.0, sigma=1.0),
        stats.norm(0, 1),
    )
    add_cdfs(
        "lognormal",
        P.LogNormal,
        XPOS,
        dict(mu=lambda m: m["b"], sigma=0.7),
        stats.lognorm(0.7, scale=np.exp(INPUTS["b"])),
    )
    add_cdfs(
        "halfnormal",
        P.HalfNormal,
        XPOS,
        dict(sigma=lambda m: m["pos"]),
        stats.halfnorm(scale=INPUTS["pos"]),
    )
    add_cdfs(
        "exponential",
        P.Exponential,
        XPOS,
        dict(beta=lambda m: m["pos"]),
        stats.expon(scale=1 / INPUTS["pos"]),
    )
    add_cdfs(
        "exponential_scalar",
        P.Exponential,
        lambda m: m["pos"],
        dict(beta=lambda m: m["c"]),
        stats.expon(scale=1 / INPUTS["c"]),
    )
    add_cdfs(
        "gamma",
        P.Gamma,
        XPOS,
        dict(alpha=lambda m: m["pos"], beta=2.0),
        stats.gamma(INPUTS["pos"], scale=0.5),
    )
    add_cdfs(
        "inversegamma",
        P.InverseGamma,
        XPOS,
        dict(alpha=lambda m: m["pos"], beta=2.0),
        stats.invgamma(INPUTS["pos"], scale=2.0),
    )
    add_cdfs(
        "beta",
        P.Beta,
        X01,
        dict(alpha=lambda m: m["pos"], beta=2.0),
        stats.beta(INPUTS["pos"], 2.0),
    )
    add_cdfs(
        "lomax",
        P.Lomax,
        XPOS,
        dict(lambda_=lambda m: m["pos"], alpha=3.0),
        stats.lomax(3.0, scale=INPUTS["pos"]),
    )
    add_cdfs(
        "expexponential",
        P.ExpExponential,
        lambda m: m["b"],
        dict(beta=lambda m: m["pos"]),
        _LogTransformed(stats.expon(scale=1 / INPUTS["pos"])),
    )
    add_cdfs(
        "expgamma",
        P.ExpGamma,
        lambda m: m["b"],
        dict(alpha=lambda m: m["pos"], beta=2.0),
        _LogTransformed(stats.gamma(INPUTS["pos"], scale=0.5)),
    )
    add_cdfs(
        "explomax",
        P.ExpLomax,
        lambda m: m["b"],
        dict(lambda_=lambda m: m["pos"], alpha=3.0),
        _LogTransformed(stats.lomax(3.0, scale=INPUTS["pos"])),
    )
    return cases


class _LogTransformed:
    """CDF-like functions of log(X) for a SciPy distribution of X"""

    def __init__(self, base):
        self.base = base

    def __getattr__(self, name):
        return lambda y: getattr(self.base, name)(np.exp(y))


TRANSFORMS = _transform_cases()


def _transform_builder(m):
    # Latent inputs (hyperparameters, so they are not non-centered)
    m.a = P.Normal(mu=0.0, sigma=1.0, shape=(3, 4))
    m.b = P.Normal(mu=0.0, sigma=1.0, shape=(4,))
    m.c = P.Exponential(beta=1.0)
    m.d = P.Exponential(beta=1.0, shape=(3, 4))
    m.e = P.Normal(mu=0.0, sigma=1.0, shape=(2, 3, 4))
    m.s = P.Exponential(beta=1.0, shape=(3, 1))
    m.w = P.Normal(mu=0.0, sigma=1.0, shape=(3, 4))
    m.wb = P.Normal(mu=0.0, sigma=1.0, shape=(2, 3, 4))
    m.wf = P.Normal(mu=0.0, sigma=1.0, shape=(2, 1, 3, 4))
    m.pos = P.Exponential(beta=1.0, shape=(4,))

    # A non-centered hierarchical normal
    m.mu_h = P.Normal(mu=0.0, sigma=1.0)
    m.sig_h = P.HalfNormal(sigma=1.0)
    m.z = P.Normal(mu=m.mu_h, sigma=m.sig_h, shape=(3,))
    m.obs_z = P.Normal(mu=m.z, sigma=1.0)

    # Every transformation is named and has an observed child
    lookup = {name: getattr(m, name) for name in INPUTS if hasattr(m, name)}
    for name, (builder, _) in TRANSFORMS.items():
        transform = builder(_Lookup(lookup))
        setattr(m, name, transform)
        setattr(m, f"obs_{name}", P.Normal(mu=transform, sigma=1.0))


class _Lookup(dict):
    """Allows `m.a` and `m["a"]` access to the inputs in the builders"""

    def __getattr__(self, name):
        return self[name]


@pytest.fixture(scope="module")
def transform_draws():
    model = build_model(_transform_builder)
    data = {
        name: np.zeros(comp.shape, dtype=float)
        for name, comp in model.observable_dict.items()
    }
    inits = {k: v for k, v in INPUTS.items() if k not in {"mu_h", "sig_h"}}
    inits |= {
        "mu_h": INPUTS["mu_h"],
        "sig_h": INPUTS["sig_h"],
        "z_raw": np.array([-1.0, 0.5, 2.0]),
    }
    inits = {k: np.squeeze(v) for k, v in inits.items()}
    stan_model = compile_model(model, "transforms")
    return fixed_param_sample(stan_model, data, inits=inits).posterior


@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_transformed_parameter(transform_draws, name):
    got = transform_draws[name].values[0, 0]
    expected = np.asarray(TRANSFORMS[name][1], dtype=float)
    np.testing.assert_allclose(got, np.squeeze(expected), rtol=1e-6, atol=1e-10)


def test_noncentered_normal(transform_draws):
    expected = INPUTS["mu_h"] + INPUTS["sig_h"] * np.array([-1.0, 0.5, 2.0])
    np.testing.assert_allclose(transform_draws["z"].values[0, 0], expected, rtol=1e-6)


def test_loop_with_interior_singleton_counts_prior_once():
    """A parameter with a singleton interior dimension must not be placed in a loop
    over that dimension (its prior would be counted repeatedly)."""

    def builder(m):
        m.big = P.Normal(mu=0.0, sigma=1.0, shape=(2, 3, 4, 2))
        m.small = P.Normal(mu=0.0, sigma=1.0, shape=(2, 1, 4, 2))
        m.y = P.Normal(mu=m.big + m.small, sigma=1.0)

    model = build_model(builder)
    stan_model = compile_model(model, "interior_singleton")
    data = {"y": np.zeros((2, 3, 4, 2))}
    base = {"big": np.zeros((2, 3, 4, 2)), "small": np.zeros((2, 4, 2))}
    small = np.full((2, 4, 2), 0.5)
    expected = (
        stats.norm.logpdf(small).sum()
        - stats.norm.logpdf(0).sum() * small.size
        + stats.norm.logpdf(
            np.zeros((2, 3, 4, 2)), np.broadcast_to(small[:, None], (2, 3, 4, 2))
        ).sum()
        - stats.norm.logpdf(np.zeros((2, 3, 4, 2))).sum()
    )
    got = stan_lp(stan_model, base | {"small": small}, data) - stan_lp(
        stan_model, base, data
    )
    np.testing.assert_allclose(got, expected, rtol=1e-8)


Z_TAIL = np.array(
    [
        -60.0,
        -45.0,
        -37.0,
        -25.0,
        -20.0001,
        -19.9999,
        -10.0,
        0.0,
        10.0,
        19.9999,
        20.0001,
        37.0,
        60.0,
    ]
)


def test_stable_normal_cdf_tails():
    """The custom normal log-CDF and log-CCDF stay accurate where Phi underflows
    and are continuous at the switch to the asymptotic expansion."""

    def builder(m):
        # The latent location is initialized to zero, so z = Z_TAIL
        m.loc = P.Normal(mu=0.0, sigma=1.0)
        transforms = {
            "n_lcdf": P.Normal.log_cdf(x=Z_TAIL, mu=m.loc, sigma=1.0),
            "n_lccdf": P.Normal.log_ccdf(x=Z_TAIL, mu=m.loc, sigma=1.0),
            "ln_lcdf": P.LogNormal.log_cdf(x=np.exp(Z_TAIL / 10), mu=m.loc, sigma=0.1),
            "ln_lccdf": P.LogNormal.log_ccdf(
                x=np.exp(Z_TAIL / 10), mu=m.loc, sigma=0.1
            ),
        }
        for name, transform in transforms.items():
            setattr(m, name, transform)
            setattr(m, f"obs_{name}", P.Normal(mu=transform, sigma=1.0))

    model = build_model(builder)
    stan_model = compile_model(model, "normal_cdf_tails")
    data = {name: np.zeros(Z_TAIL.shape) for name in model.observable_dict}
    draws = fixed_param_sample(stan_model, data, inits={"loc": 0.0}).posterior
    expected = {
        "n_lcdf": special.log_ndtr(Z_TAIL),
        "n_lccdf": special.log_ndtr(-Z_TAIL),
        "ln_lcdf": special.log_ndtr(Z_TAIL),
        "ln_lccdf": special.log_ndtr(-Z_TAIL),
    }
    # Values within 1e-12 of zero (e.g., log Phi(10)) round to zero in float64
    for name, values in expected.items():
        np.testing.assert_allclose(
            draws[name].values[0, 0], values, rtol=1e-9, atol=1e-12, err_msg=name
        )


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------
def _real_value(shape):
    return (np.arange(np.prod(shape)).reshape(shape) - 10.0) / 4


def _simplex_value(shape):
    value = np.arange(1.0, np.prod(shape) + 1).reshape(shape)
    return value / value.sum(-1, keepdims=True)


# kind: (shapes, parent factory, parent value)
INDEX_PARENTS = {
    "real": (
        INDEX_SHAPES,
        lambda shape: P.Normal(mu=0.0, sigma=1.0, shape=shape),
        _real_value,
    ),
    "simplex": (
        [shape for shape in INDEX_SHAPES if shape[-1] > 1],
        lambda shape: P.Dirichlet(alpha=1.0, shape=shape),
        _simplex_value,
    ),
    "int": (
        [(5,), (3, 4), (4, 1), (2, 1, 3, 1)],
        lambda shape: ssp.Constant(np.arange(np.prod(shape)).reshape(shape)),
        lambda shape: np.arange(np.prod(shape)).reshape(shape),
    ),
}


def _stan_signature(indexed):
    """The Stan code generated for an index depends only on how each dimension
    of the parent is indexed and on the number of non-singleton output dimensions
    (singleton dimensions are not declared in Stan)."""
    kinds = []
    for item in indexed._stan_items:  # pylint: disable=protected-access
        if item is None:
            kinds.append("singleton")
        elif isinstance(item, ssp.Constant):
            kinds.append("array")
        elif item == ":":
            kinds.append("full")
        elif ":" in item:
            # Ranges starting after the first element are offset in loops
            kinds.append("range" if item.startswith("1:") else "offset range")
        else:
            kinds.append("int")
    return tuple(kinds), sum(size > 1 for size in indexed.shape)


def _index_cases():
    """name -> (kind, shape, index, expected) with one supported pattern for every
    combination of parent kind, parent shape, and Stan code path."""
    cases = {}
    for kind, (shapes, factory, make_value) in INDEX_PARENTS.items():
        for shape_ind, shape in enumerate(shapes):
            value, parent, seen = make_value(shape), factory(shape), set()
            for index in sample_patterns(shape, max_patterns=20000):
                expected = numpy_result(value, index)
                if expected is None or unsupported_reason(index, shape, expected):
                    continue
                signature = _stan_signature(parent[index])
                if signature not in seen:
                    seen.add(signature)
                    cases[f"ix_{kind}{shape_ind}_{len(seen)}"] = (
                        kind,
                        shape,
                        index,
                        expected,
                    )
    return cases


INDEX_CASES = _index_cases()


@pytest.fixture(scope="module")
def index_draws():
    def builder(m):
        for kind, (shapes, factory, _) in INDEX_PARENTS.items():
            for shape_ind, shape in enumerate(shapes):
                setattr(m, f"{kind}{shape_ind}", factory(shape))
        for name, (kind, shape, index, _) in INDEX_CASES.items():
            parent = getattr(m, f"{kind}{INDEX_PARENTS[kind][0].index(shape)}")
            setattr(m, name, parent[index])
            setattr(m, f"obs_{name}", P.Normal(mu=getattr(m, name), sigma=1.0))

    model = build_model(builder)
    data = {name: np.zeros(comp.shape) for name, comp in model.observable_dict.items()}
    inits = {
        f"{kind}{shape_ind}": np.squeeze(make_value(shape))
        for kind, (shapes, _, make_value) in INDEX_PARENTS.items()
        if kind != "int"
        for shape_ind, shape in enumerate(shapes)
    }
    stan_model = compile_model(model, "indexing")
    return fixed_param_sample(stan_model, data, inits=inits).posterior


@pytest.mark.parametrize("name", list(INDEX_CASES))
def test_indexing(index_draws, name):
    _, _, index, expected = INDEX_CASES[name]
    np.testing.assert_allclose(
        index_draws[name].values[0, 0],
        np.squeeze(expected),
        rtol=1e-12,
        err_msg=describe(index),
    )
