# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for scistanpy custom torch/scipy distributions."""

# pylint: disable=missing-function-docstring

import math
import warnings

import numpy as np
import pytest
import torch
from scipy import special, stats

from scistanpy.model.components.constants import Constant
from scistanpy.model.components.custom_distributions import (
    custom_scipy_dists,
    custom_torch_dists,
)
from scistanpy.model.components.parameters import (
    ExpDirichlet,
    ExpExponential,
    ExpGamma,
    ExpLomax,
    Lomax,
    MultinomialLogit,
    MultinomialLogTheta,
    Normal,
)


# ---------------------------------------------------------------------------
# ExpDirichlet
# ---------------------------------------------------------------------------
class TestExpDirichletDistribution:
    """Test ExpDirichlet parameter distribution."""

    def test_draw_returns_values(self):
        p = ExpDirichlet(alpha=np.ones(5), shape=(5,))
        p.model_varname = "x"
        draws, _ = p.draw(3)
        assert draws.shape == (3, 5)

    def test_draws_are_log_simplex(self):
        """Exponentiated draws should sum to ~1 (log-simplex constraint)."""
        p = ExpDirichlet(alpha=np.ones(4), shape=(4,))
        p.model_varname = "x"
        draws, _ = p.draw(10)
        np.testing.assert_allclose(np.exp(draws).sum(axis=-1), 1.0, atol=1e-6)

    def test_upper_bound_zero(self):
        p = ExpDirichlet(alpha=np.ones(3), shape=(3,))
        assert p.UPPER_BOUND == 0.0

    def test_no_lower_bound(self):
        p = ExpDirichlet(alpha=np.ones(3), shape=(3,))
        assert p.LOWER_BOUND is None

    def test_stan_dist(self):
        p = ExpDirichlet(alpha=np.ones(3), shape=(3,))
        assert p.STAN_DIST == "expdirichlet"

    def test_is_log_simplex(self):
        p = ExpDirichlet(alpha=np.ones(3), shape=(3,))
        assert p.IS_LOG_SIMPLEX is True
        assert p.IS_SIMPLEX is False

    def test_has_raw_varname(self):
        p = ExpDirichlet(alpha=np.ones(3), shape=(3,))
        assert p.has_raw_varname is False  # Observable (no children)
        MultinomialLogTheta(log_theta=p, N=10)
        assert p.has_raw_varname is True  # Latent

    def test_log_density_matches_closed_form(self):
        """Torch and SciPy densities match the density of the first K-1
        components, including for batched inputs."""
        alpha = np.array([[0.5, 2.0, 3.0, 7.0], [1.0, 1.5, 0.3, 4.0]])
        rng = np.random.default_rng(0)
        y = np.log(np.stack([rng.dirichlet(a, size=6) for a in alpha], axis=1))
        assert y.shape == (6, 2, 4)
        expected = (
            (alpha * y).sum(-1)
            - y[..., -1]
            + special.gammaln(alpha.sum(-1))
            - special.gammaln(alpha).sum(-1)
        )
        torch_lp = custom_torch_dists.ExpDirichlet(
            torch.tensor(alpha, dtype=torch.float64)
        ).log_prob(torch.tensor(y, dtype=torch.float64))
        assert torch_lp.shape == (6, 2)
        np.testing.assert_allclose(torch_lp.numpy(), expected, rtol=1e-10)
        np.testing.assert_allclose(
            custom_scipy_dists.expdirichlet.logpdf(y, alpha), expected, rtol=1e-10
        )


# ---------------------------------------------------------------------------
# ExpGamma
# ---------------------------------------------------------------------------
class TestExpGammaDistribution:
    """Test ExpGamma parameter distribution."""

    def test_draw_returns_values(self):
        p = ExpGamma(alpha=2.0, beta=1.0, shape=(10,))
        p.model_varname = "x"
        draws, _ = p.draw(5)
        assert draws.shape == (5, 10)

    def test_no_lower_bound(self):
        """ExpGamma is log-transformed, so no lower bound."""
        p = ExpGamma(alpha=2.0, beta=1.0)
        assert p.LOWER_BOUND is None

    def test_stan_dist(self):
        p = ExpGamma(alpha=2.0, beta=1.0)
        assert p.STAN_DIST == "expgamma"

    def test_has_raw_varname_property(self):
        """ExpGamma has no raw variable."""
        p = ExpGamma(alpha=2.0, beta=1.0)
        assert p.has_raw_varname is False


# ---------------------------------------------------------------------------
# ExpExponential
# ---------------------------------------------------------------------------
class TestExpExponentialDistribution:
    """Test ExpExponential parameter distribution."""

    def test_draw_returns_values(self):
        p = ExpExponential(beta=1.0, shape=(10,))
        p.model_varname = "x"
        draws, _ = p.draw(5)
        assert draws.shape == (5, 10)

    def test_no_lower_bound(self):
        p = ExpExponential(beta=1.0)
        assert p.LOWER_BOUND is None

    def test_stan_dist(self):
        p = ExpExponential(beta=1.0)
        assert p.STAN_DIST == "expexponential"


# ---------------------------------------------------------------------------
# Lomax
# ---------------------------------------------------------------------------
class TestLomaxDistribution:
    """Test Lomax parameter distribution."""

    def test_draw_positive(self):
        p = Lomax(lambda_=1.0, alpha=2.0, shape=(10,))
        p.model_varname = "x"
        draws, _ = p.draw(5)
        assert np.all(draws >= 0)

    def test_lower_bound_zero(self):
        p = Lomax(lambda_=1.0, alpha=2.0)
        assert p.LOWER_BOUND == 0.0


# ---------------------------------------------------------------------------
# ExpLomax
# ---------------------------------------------------------------------------
class TestExpLomaxDistribution:
    """Test ExpLomax parameter distribution."""

    def test_draw_returns_values(self):
        p = ExpLomax(lambda_=1.0, alpha=2.0, shape=(10,))
        p.model_varname = "x"
        draws, _ = p.draw(5)
        assert draws.shape == (5, 10)

    def test_no_lower_bound(self):
        p = ExpLomax(lambda_=1.0, alpha=2.0)
        assert p.LOWER_BOUND is None


# ---------------------------------------------------------------------------
# MultinomialLogit
# ---------------------------------------------------------------------------
class TestMultinomialLogitDistribution:
    """Test MultinomialLogit distribution."""

    def test_creation(self):
        gamma = np.array([0.0, 0.0, 0.0])
        p = MultinomialLogit(gamma=gamma, N=10)
        assert p.shape == (3,)

    def test_stan_dist(self):
        gamma = np.array([0.0, 0.0])
        p = MultinomialLogit(gamma=gamma, N=10)
        assert p.STAN_DIST == "multinomial_logit"


# ---------------------------------------------------------------------------
# MultinomialLogTheta
# ---------------------------------------------------------------------------
class TestMultinomialLogThetaDistribution:
    """Test MultinomialLogTheta distribution."""

    def test_creation(self):
        log_theta = np.log(np.array([0.5, 0.5]))
        p = MultinomialLogTheta(log_theta=log_theta, N=10)
        assert p.shape == (2,)

    def test_has_coefficient(self):
        log_theta = np.log(np.array([0.5, 0.5]))
        p = MultinomialLogTheta(log_theta=log_theta, N=10)
        assert p.coefficient is not None


# ---------------------------------------------------------------------------
# Torch multinomial with a total count per batch element
# ---------------------------------------------------------------------------
class TestTorchMultinomial:
    """The batched log-pmf must match the multinomial log-pmf of each batch element."""

    @pytest.mark.parametrize(
        "cls, key",
        [
            (custom_torch_dists.Multinomial, "probs"),
            (custom_torch_dists.MultinomialLogit, "logits"),
        ],
    )
    @pytest.mark.parametrize("batch_shape", [(), (3,), (2, 4)])
    @pytest.mark.parametrize("count_dtype", [torch.int64, torch.float64])
    def test_log_prob_matches_scipy(self, cls, key, batch_shape, count_dtype):
        torch.manual_seed(0)
        logits = torch.randn(*batch_shape, 6, dtype=torch.float64)
        values = torch.softmax(logits, -1) if key == "probs" else logits
        # Distinct totals, so any use of a single total count for all rows shows up
        n_rows = math.prod(batch_shape)
        total_counts = (5 * torch.arange(1, n_rows + 1)).reshape(*batch_shape, 1)
        counts = torch.stack(
            [
                torch.distributions.Multinomial(int(n), probs=torch.ones(6)).sample()
                for n in total_counts.flatten()
            ]
        ).reshape(*batch_shape, 6)

        log_prob = cls(total_count=total_counts, **{key: values}).log_prob(
            counts.to(count_dtype)
        )

        expected = stats.multinomial.logpmf(
            counts.numpy(),
            n=total_counts.numpy()[..., 0],
            p=torch.softmax(logits, -1).numpy(),
        )
        assert log_prob.shape == batch_shape
        np.testing.assert_allclose(log_prob.numpy(), expected, rtol=1e-12)

    def test_zero_probability_category_without_counts(self):
        """A category with zero probability and zero counts contributes nothing."""
        log_prob = custom_torch_dists.MultinomialLogit(
            total_count=5,
            logits=torch.tensor([0.0, 0.0, -torch.inf], dtype=torch.float64),
        ).log_prob(torch.tensor([3, 2, 0]))
        expected = stats.multinomial.logpmf([3, 2], n=5, p=[0.5, 0.5])
        np.testing.assert_allclose(log_prob.item(), expected, rtol=1e-12)

    @pytest.mark.parametrize(
        "probs",
        [torch.tensor([[0.5, -0.1, 0.6]]), torch.tensor([[0.5, torch.nan, 0.5]])],
    )
    def test_invalid_probs_rejected(self, probs):
        with pytest.raises(ValueError):
            custom_torch_dists.Multinomial(total_count=3, probs=probs)

    def test_invalid_logits_rejected(self):
        with pytest.raises(ValueError):
            custom_torch_dists.MultinomialLogit(
                total_count=3, logits=torch.tensor([[0.0, torch.inf, 1.0]])
            )

    @pytest.mark.parametrize(
        "counts", [[[3.0, 0, 0], [1.0, 1, 1]], [[1.0, 1, 0], [-1.0, 1, 1]]]
    )
    def test_invalid_counts_rejected(self, counts):
        dist = custom_torch_dists.Multinomial(
            total_count=torch.tensor([[2], [10]]), probs=torch.full((2, 3), 1 / 3)
        )
        dist.log_prob(torch.tensor([[2.0, 0, 0], [3.0, 3, 4]]))
        with pytest.raises(ValueError):
            dist.log_prob(torch.tensor(counts))

    def test_validation_can_be_disabled(self):
        dist = custom_torch_dists.Multinomial(
            total_count=2, probs=torch.full((3,), 1 / 3), validate_args=False
        )
        assert torch.isfinite(dist.log_prob(torch.tensor([3.0, 0, 0])))

    def test_sample_uses_row_totals(self):
        dist = custom_torch_dists.Multinomial(
            total_count=torch.tensor([[2], [10]]), probs=torch.full((2, 3), 1 / 3)
        )
        samples = dist.sample((5,))
        assert samples.shape == (5, 2, 3)
        assert torch.equal(samples.sum(-1), torch.tensor([[2.0, 10.0]] * 5))


# ---------------------------------------------------------------------------
# CDF/SF/LogCDF/LogSF via distributions
# ---------------------------------------------------------------------------
class TestDistributionCDFs:
    """Test that distribution CDF helpers produce correct results."""

    def test_normal_cdf_at_zero(self):
        """Normal(0,1).CDF(0) should be ~0.5."""

        p = Normal(mu=0.0, sigma=1.0)
        cdf_tp = p.cdf(x=Constant(0.0))
        # CDF is a TransformedParameter; draw it via its parents
        cdf_tp.model_varname = "cdf_val"
        result = cdf_tp.run_np_torch_op(
            x=np.array(0.0), mu=np.array(0.0), sigma=np.array(1.0)
        )
        np.testing.assert_allclose(result, 0.5, atol=1e-10)

    def test_normal_sf_at_zero(self):
        """Normal(0,1).SF(0) should be ~0.5."""

        p = Normal(mu=0.0, sigma=1.0)
        sf_tp = p.ccdf(x=Constant(0.0))
        sf_tp.model_varname = "sf_val"
        result = sf_tp.run_np_torch_op(
            x=np.array(0.0), mu=np.array(0.0), sigma=np.array(1.0)
        )
        np.testing.assert_allclose(result, 0.5, atol=1e-10)

    def test_normal_log_cdf_at_zero(self):
        """Normal(0,1).LogCDF(0) should be ~log(0.5)."""

        p = Normal(mu=0.0, sigma=1.0)
        lcdf = p.log_cdf(x=Constant(0.0))
        lcdf.model_varname = "lcdf_val"
        result = lcdf.run_np_torch_op(
            x=np.array(0.0), mu=np.array(0.0), sigma=np.array(1.0)
        )
        np.testing.assert_allclose(result, np.log(0.5), atol=1e-10)

    def test_cdf_plus_sf_equals_one(self):
        """CDF(x) + SF(x) = 1 for any x."""

        p = Normal(mu=0.0, sigma=1.0)
        x_val = Constant(1.5)
        cdf_tp = p.cdf(x=x_val)
        sf_tp = p.ccdf(x=x_val)
        cdf_result = cdf_tp.run_np_torch_op(
            x=np.array(1.5), mu=np.array(0.0), sigma=np.array(1.0)
        )
        sf_result = sf_tp.run_np_torch_op(
            x=np.array(1.5), mu=np.array(0.0), sigma=np.array(1.0)
        )
        np.testing.assert_allclose(cdf_result + sf_result, 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# Batched SciPy distributions
# ---------------------------------------------------------------------------
class TestBatchedScipyDistributions:
    """Batched SciPy distributions draw each row independently."""

    @pytest.mark.parametrize(
        "rvs",
        [
            lambda seed: custom_scipy_dists.dirichlet.rvs(
                np.ones((3, 4)), size=(3, 4), random_state=seed
            ),
            lambda seed: custom_scipy_dists.expdirichlet.rvs(
                np.ones((3, 4)), size=(3, 4), random_state=seed
            ),
            lambda seed: custom_scipy_dists.multinomial.rvs(
                n=np.full((3, 1), 50),
                p=np.full((3, 4), 0.25),
                size=(3, 4),
                random_state=seed,
            ),
        ],
    )
    def test_integer_seed_does_not_repeat_rows(self, rvs):
        draws = rvs(5)
        assert not np.array_equal(draws[0], draws[1])
        np.testing.assert_array_equal(draws, rvs(5))  # Still reproducible

    def test_multinomial_rvs_has_no_deprecation_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            draws = custom_scipy_dists.multinomial.rvs(
                n=np.array([[10], [20]]), p=np.full((2, 3), 1 / 3), size=(2, 3)
            )
        np.testing.assert_array_equal(draws.sum(-1), [10, 20])

    def test_dirichlet_batched_methods(self):
        alpha = np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0]])
        x = np.array([[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]])
        logpdf = custom_scipy_dists.dirichlet.logpdf(x, alpha)
        assert logpdf.shape == (2,)
        np.testing.assert_allclose(
            logpdf, [stats.dirichlet(a).logpdf(xi) for a, xi in zip(alpha, x)]
        )
        np.testing.assert_allclose(
            custom_scipy_dists.dirichlet.mean(alpha),
            alpha / alpha.sum(-1, keepdims=True),
        )
        assert custom_scipy_dists.dirichlet.cov(alpha).shape == (2, 3, 3)

    def test_log_transform_logcdf(self):
        y = np.array([-1.0, 0.0, 1.5])
        np.testing.assert_allclose(
            custom_scipy_dists.expgamma.logcdf(y, a=2.0, scale=0.5),
            stats.gamma(2.0, scale=0.5).logcdf(np.exp(y)),
        )


# ---------------------------------------------------------------------------
# Log-scale distributions at extreme values
# ---------------------------------------------------------------------------
F64 = torch.float64
Y_EXTREME = np.array([-800.0, -110.0, -3.0, 0.0, 2.0, 50.0, 800.0])


def _t(x):
    return torch.as_tensor(x, dtype=F64)


class TestLogScaleNumerics:
    """Exp-Gamma, Exp-Lomax, and Exp-Dirichlet densities and samplers stay finite
    where exp(y) or the underlying draws underflow or overflow."""

    @pytest.mark.parametrize("alpha, beta", [(0.01, 2.0), (2.0, 0.5)])
    def test_expgamma_log_density(self, alpha, beta):
        expected = (
            alpha * (np.log(beta) + Y_EXTREME)
            - beta * np.exp(Y_EXTREME)
            - special.gammaln(alpha)
        )
        torch_lp = custom_torch_dists.ExpGamma(_t(alpha), _t(beta)).log_prob(
            _t(Y_EXTREME)
        )
        np.testing.assert_allclose(torch_lp.numpy(), expected, rtol=1e-12)
        np.testing.assert_allclose(
            custom_scipy_dists.expgamma.logpdf(Y_EXTREME, alpha, scale=1 / beta),
            expected,
            rtol=1e-12,
        )
        finite = np.isfinite(expected)
        np.testing.assert_allclose(
            expected[finite],
            stats.loggamma(alpha, loc=-np.log(beta)).logpdf(Y_EXTREME[finite]),
            rtol=1e-10,
        )

    def test_expgamma_draws_small_concentration(self):
        alpha, beta = 1e-3, 2.0
        reference = stats.loggamma(alpha, loc=-np.log(beta))
        torch_draws = custom_torch_dists.ExpGamma(_t(alpha), _t(beta)).sample((20000,))
        scipy_draws = custom_scipy_dists.expgamma.rvs(
            alpha, scale=1 / beta, size=20000, random_state=0
        )
        for draws in (torch_draws.numpy(), scipy_draws):
            assert np.isfinite(draws).all()
            assert stats.kstest(draws, reference.cdf).pvalue > 1e-4

    def test_explomax_log_density(self):
        lambda_, alpha = 1.5, 2.0
        t = Y_EXTREME - np.log(lambda_)
        expected = np.log(alpha) + t - (alpha + 1) * np.logaddexp(0.0, t)
        assert np.isfinite(expected).all()
        torch_lp = custom_torch_dists.ExpLomax(_t(lambda_), _t(alpha)).log_prob(
            _t(Y_EXTREME)
        )
        np.testing.assert_allclose(torch_lp.numpy(), expected, rtol=1e-12)
        np.testing.assert_allclose(
            custom_scipy_dists.explomax.logpdf(Y_EXTREME, alpha, scale=lambda_),
            expected,
            rtol=1e-12,
        )
        moderate = np.abs(Y_EXTREME) < 100
        np.testing.assert_allclose(
            expected[moderate],
            stats.lomax(alpha, scale=lambda_).logpdf(np.exp(Y_EXTREME[moderate]))
            + Y_EXTREME[moderate],
            rtol=1e-10,
        )

    @pytest.mark.parametrize("alpha", [0.5, 1000.0])
    def test_explomax_draws(self, alpha):
        lambda_ = 1.5
        draws = custom_torch_dists.ExpLomax(
            torch.tensor(lambda_), torch.tensor(alpha)
        ).sample((20000,))
        assert torch.isfinite(draws).all()
        cdf = lambda y: stats.lomax(alpha, scale=lambda_).cdf(np.exp(y))
        assert stats.kstest(draws.double().numpy(), cdf).pvalue > 1e-4

    @pytest.mark.parametrize(
        "torch_dist",
        [
            lambda: custom_torch_dists.ExpGamma(_t([1.0, 2.0]), _t(3.0)),
            lambda: custom_torch_dists.ExpLomax(_t([1.0, 2.0]), _t(3.0)),
            lambda: custom_torch_dists.ExpDirichlet(_t([1.0, 2.0, 3.0])),
        ],
    )
    def test_expand(self, torch_dist):
        d = torch_dist()
        expanded = d.expand((4,) + d.batch_shape)
        assert expanded.batch_shape == (4,) + d.batch_shape
        value = d.sample()
        np.testing.assert_allclose(
            expanded.log_prob(
                value.expand(expanded.batch_shape + d.event_shape)
            ).numpy(),
            np.broadcast_to(d.log_prob(value).numpy(), expanded.batch_shape),
        )

    def test_expdirichlet_support(self):
        d = custom_torch_dists.ExpDirichlet(torch.ones(194361))
        # Single-precision log-softmax output with many categories is accepted
        y = torch.log_softmax(
            5 * torch.randn(194361, generator=torch.Generator().manual_seed(0)), -1
        )
        assert torch.isfinite(d.log_prob(y))
        with pytest.raises(ValueError):
            d.log_prob(y + 0.1)  # Exponentials do not sum to one
        with pytest.raises(ValueError):
            custom_torch_dists.ExpDirichlet(torch.ones(3)).log_prob(
                torch.tensor([0.5, -1.0, -2.0])
            )
