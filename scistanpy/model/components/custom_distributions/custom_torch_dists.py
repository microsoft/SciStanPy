# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Custom PyTorch distribution implementations for SciStanPy models.

This module provides specialized PyTorch distribution classes that extend or
modify the standard PyTorch distributions to meet specific requirements of
SciStanPy modeling. These distributions handle edge cases, provide numerical
stability improvements, and enable functionality not available in the standard
PyTorch distribution library.

Key Features:
    - **Extended Multinomial**: Support for inhomogeneous total counts
    - **Numerical Stability**: Improved log-space probability computations
    - **Custom Distributions**: Implementations of distributions not in PyTorch
    - **SciStanPy Integration**: Designed for compatibility with SciStanPy parameter types
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.distributions as dist
from torch.distributions import constraints

if TYPE_CHECKING:
    from scistanpy import custom_types


def _log_gamma_variates(alpha: torch.Tensor) -> torch.Tensor:
    r"""Log of :math:`\text{Gamma}(\alpha, 1)` draws that stays finite for small
    :math:`\alpha`, using :math:`G = G' U^{1/\alpha}` with
    :math:`G' \sim \text{Gamma}(\alpha + 1, 1)` and :math:`U \sim \text{Uniform}(0, 1)`.
    """
    return (
        torch.log(dist.Gamma(alpha + 1, torch.ones_like(alpha)).rsample())
        + torch.log1p(-torch.rand_like(alpha)) / alpha  # 1 - U is never 0
    )


class _LogSimplex(constraints.Constraint):
    """Vectors of log-probabilities: non-positive entries whose exponentials sum
    to one. The tolerance allows for rounding in single precision with many
    categories."""

    event_dim = 1

    def __init__(self, atol: float = 1e-3):
        super().__init__()
        self.atol = atol

    def check(self, value: torch.Tensor) -> torch.Tensor:
        return (value <= self.atol).all(-1) & (
            torch.logsumexp(value, -1).abs() <= self.atol
        )


log_simplex = _LogSimplex()
"""Constraint for log-probability vectors (see :py:class:`ExpDirichlet`)."""


class CustomDistribution:
    """Base marker class for custom SciStanPy distributions.

    This class serves as a marker interface for custom distribution implementations
    in SciStanPy. It doesn't provide any functionality but is useful for type
    hinting and identifying custom distributions in the codebase.

    All custom distribution classes should inherit from this class to maintain
    consistency and enable type checking.
    """


class Multinomial(CustomDistribution):
    r"""Extended multinomial distribution supporting inhomogeneous total counts.

    This class extends the functionality of PyTorch's standard multinomial
    distribution to support different total counts across batch dimensions.
    The standard PyTorch implementation requires all trials to have the same
    total count, but this implementation allows each batch element to have
    its own total count.

    :param total_count: Total number of trials for each batch element. Defaults to 1.
    :type total_count: Union[custom_types.Integer, torch.Tensor]
    :param probs: Event probabilities (mutually exclusive with logits)
    :type probs: Optional[torch.Tensor]
    :param logits: Event log-odds (mutually exclusive with probs)
    :type logits: Optional[torch.Tensor]
    :param validate_args: Whether to validate arguments. Defaults to None.
    :type validate_args: Optional[bool]

    :raises ValueError: If neither or both probs and logits are provided

    Key Features:
        - Supports different total counts per batch element
        - Maintains PyTorch distribution interface compatibility
        - Log-probabilities computed for all batch elements in one vectorized call
        - Proper shape handling for multi-dimensional batch operations

    Given the observed counts :math:`x`, the number of trials is determined
    (:math:`n = \sum_k x_k`), so the log-pmf is computed directly from the counts
    for all batch elements at once (see :py:meth:`log_prob`). Sampling must be told
    the number of trials, so it uses one PyTorch multinomial per batch element
    (see :py:meth:`sample`).

    Example:
        >>> # Different total counts for each batch element
        >>> total_counts = torch.tensor([[10], [20], [15]])
        >>> probs = torch.tensor([[0.3, 0.4, 0.3],
        ...                       [0.2, 0.5, 0.3],
        ...                       [0.4, 0.3, 0.3]])
        >>> dist = Multinomial(total_count=total_counts, probs=probs)
        >>> samples = dist.sample()
    """

    def __init__(
        self,
        total_count: custom_types.Integer | torch.Tensor = 1,
        probs: Optional[torch.Tensor] = None,
        logits: Optional[torch.Tensor] = None,
        validate_args: Optional[bool] = None,
    ) -> None:
        """Initialize multinomial distribution with inhomogeneous total counts."""
        # Probs or logits must be provided. Not both.
        if probs is None and logits is None:
            raise ValueError("Either `probs` or `logits` must be provided.")
        if probs is not None and logits is not None:
            raise ValueError("Only one of `probs` or `logits` can be provided.")

        # Are we working with probs or logits?
        key, values = ("probs", probs) if logits is None else ("logits", logits)

        # Get the shape of all but the last dimension, which is the number of categories
        self._batch_shape = values.shape[:-1]
        self._n_categories = values.shape[-1]

        # Broadcast total_count to the same shape as the values
        total_count, values = torch.broadcast_tensors(
            torch.as_tensor(total_count), values
        )

        # The last dimension should have identical entries in each row for the total
        # count.
        assert torch.all(total_count[..., 0:1] == total_count)

        # Flatten all but the last dimension, giving one row per batch element
        self._param_name = key
        self._total_counts = total_count[..., 0].flatten()
        self._values = values.reshape(-1, self._n_categories)
        self._validate_args = (
            dist.Distribution._validate_args  # pylint: disable=protected-access
            if validate_args is None
            else validate_args
        )

        # Normalized log-probabilities of each row, computed as PyTorch's
        # categorical distributions do (including its clamping of probabilities)
        if key == "probs":
            probs = self._values / self._values.sum(-1, keepdim=True)
            if self._validate_args and not constraints.simplex.check(probs).all():
                raise ValueError(f"`probs` must be non-negative and finite: {values}")
            self._log_probs = dist.utils.probs_to_logits(probs)
        else:
            self._log_probs = self._values - self._values.logsumexp(-1, keepdim=True)
            if self._validate_args and self._log_probs.isnan().any():
                raise ValueError(f"`logits` must not be NaN or infinite: {values}")

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        r"""Compute log-probabilities for observed multinomial outcomes.

        :param value: Observed counts for each category
        :type value: torch.Tensor

        :returns: Log-probabilities for the observed outcomes
        :rtype: torch.Tensor

        :raises ValueError: If value shape doesn't match expected dimensions
        :raises ValueError: If validation is enabled and counts are negative or sum
            to more than the total count of their batch element

        For counts :math:`x` with :math:`n = \sum_k x_k` and normalized
        log-probabilities :math:`\log\theta`,

        .. math::
            \log p(x) = \log n! - \sum_k \log x_k! + \sum_k x_k \log\theta_k.

        The number of trials is taken from the counts, so the total count of each
        batch element is not needed (it only bounds the counts during validation).
        This lets one vectorized expression cover all batch elements, whatever
        their total counts. Terms with :math:`x_k = 0` and :math:`\theta_k = 0`
        contribute zero.
        """
        # Ensure that the value of our multinomial is the same shape as the batch
        # dimension of the input values.
        if value.shape[:-1] != self._batch_shape:
            raise ValueError(
                f"Value shape {value.shape[:-1]} does not match batch shape {self._batch_shape}"
            )
        if value.shape[-1] != self._n_categories:
            raise ValueError(
                f"Value shape {value.shape[-1]} does not match number of categories "
                f"{self._n_categories}"
            )

        # Flatten the counts at all but the last dimension. Integer counts are
        # converted so that the log-factorials are not computed in single precision.
        value = value.reshape(-1, self._n_categories).to(self._log_probs.dtype)
        if self._validate_args and not (
            (value >= 0).all() and (value.sum(-1) <= self._total_counts).all()
        ):
            raise ValueError(
                "Observed counts must be non-negative and sum to at most the total "
                "count of their batch element."
            )

        log_probs = torch.where(
            (value == 0) & (self._log_probs == -torch.inf), 0.0, self._log_probs
        )
        log_prob = (
            torch.lgamma(value.sum(-1) + 1)
            - torch.lgamma(value + 1).sum(-1)
            + (log_probs * value).sum(-1)
        )

        return log_prob.reshape(self._batch_shape)

    def sample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        """Generate samples from the multinomial distribution.

        :param sample_shape: Shape of samples to generate. Defaults to empty.
        :type sample_shape: torch.Size

        :returns: Sampled multinomial outcomes
        :rtype: torch.Tensor

        Unlike the log-pmf, sampling must be told the number of trials, and
        PyTorch's multinomial takes a single total count for all of its batch
        elements. Each batch element is therefore sampled from its own PyTorch
        multinomial with its own total count, and the results are stacked and
        reshaped to restore the sample and batch dimensions.
        """
        # Sample each row, stack the rows, then reshape to restore the batch shape
        return torch.stack(
            [
                dist.Multinomial(
                    total_count=N.item(),
                    validate_args=self._validate_args,
                    **{self._param_name: row},
                ).sample(sample_shape=sample_shape)
                for N, row in zip(self._total_counts, self._values)
            ],
            dim=-2,
        ).reshape((*sample_shape, *self._batch_shape, self._n_categories))


class MultinomialLogit(Multinomial, CustomDistribution):
    """Multinomial distribution parameterized by logits.

    This class provides a specialized interface for multinomial distributions
    where the parameters are specified as logits (log-odds) rather than
    probabilities. It's a convenience wrapper around the base
    :py:class:`~scistanpy.model.components.custom_distributions.custom_torch_dists.Multinomial`
    class.

    :param total_count: Total number of trials for each batch element. Defaults to 1.
    :type total_count: Union[custom_types.Integer, torch.Tensor]
    :param logits: Event logits (log-odds)
    :type logits: Optional[torch.Tensor]
    :param validate_args: Whether to validate arguments. Defaults to None.
    :type validate_args: Optional[bool]

    Example:
        >>> # Logit parameterization
        >>> logits = torch.randn(3, 4)  # No normalization needed
        >>> total_counts = torch.tensor([[50], [75], [100]])
        >>> dist = MultinomialLogit(total_count=total_counts, logits=logits)
    """

    def __init__(
        self,
        total_count: custom_types.Integer | torch.Tensor = 1,
        logits: Optional[torch.Tensor] = None,
        validate_args: Optional[bool] = None,
    ) -> None:
        """Initialize logit-parameterized multinomial distribution.

        :param total_count: Total trials per batch element
        :param logits: Logit parameters (must be provided)
        :param validate_args: Validation flag
        """
        # Call the parent class with logits
        super().__init__(
            total_count=total_count, logits=logits, validate_args=validate_args
        )


class MultinomialLogTheta(MultinomialLogit):
    """Multinomial distribution with normalized log-probabilities.

    This class extends
    :py:class:`~scistanpy.model.components.custom_distributions.custom_torch_dists.MultinomialLogit`
    with the additional constraint that
    the input log-probabilities must already be normalized (i.e., their
    exponentials sum to 1). This is useful when working with log-probability
    vectors that are guaranteed to be valid probability distributions.

    :param total_count: Total number of trials for each batch element. Defaults to 1.
    :type total_count: Union[custom_types.Integer, torch.Tensor]
    :param log_probs: Normalized log-probabilities (exp(log_probs) must sum to 1)
    :type log_probs: Optional[torch.Tensor]
    :param validate_args: Whether to validate arguments. Defaults to None.
    :type validate_args: Optional[bool]

    :raises AssertionError: If log_probs is None
    :raises AssertionError: If log_probs are not properly normalized

    This parameterization is particularly useful when:
        - Working with log-space normalized probability vectors
        - Ensuring numerical precision in log-space computations
        - Interfacing with other log-space probability calculations

    The normalization constraint is enforced at initialization to prevent
    invalid probability distributions.

    Example:
        >>> # Normalized log-probabilities
        >>> logits = torch.randn(3, 4)
        >>> log_probs = torch.log_softmax(logits, dim=-1)
        >>> total_counts = torch.tensor([[100], [200], [150]])
        >>> dist = MultinomialLogTheta(total_count=total_counts, log_probs=log_probs)
    """

    def __init__(
        self,
        total_count: custom_types.Integer | torch.Tensor = 1,
        log_probs: Optional[torch.Tensor] = None,
        validate_args: Optional[bool] = None,
    ) -> None:
        """Initialize normalized log-probability multinomial distribution.

        :param total_count: Total trials per batch element
        :param log_probs: Normalized log-probability parameters
        :param validate_args: Validation flag

        Validates that log_probs are properly normalized before initialization.
        """
        # Make sure the log_probs are normalized
        assert log_probs is not None, "log_probs must be provided"
        assert torch.allclose(
            log_probs.exp().sum(dim=-1), torch.ones_like(log_probs[..., 0])
        ), "log_probs must be normalized to sum to 1"

        # Otherwise, we can just call the parent class
        super().__init__(
            total_count=total_count,
            logits=log_probs,
            validate_args=validate_args,
        )


class Normal(dist.Normal):
    """Enhanced normal distribution with numerically stable log-space functions.

    This class extends PyTorch's standard Normal distribution with improved
    implementations of log-CDF and log-survival functions that provide better
    numerical stability, particularly in the tails of the distribution.

    The enhanced methods use PyTorch's special functions that are specifically
    designed for numerical stability in extreme value computations.

    Key Improvements:
        - Numerically stable log-CDF computation using ``log_ndtr``
        - Stable log-survival function using symmetry properties
        - Maintains full compatibility with PyTorch's Normal interface
        - Better precision for extreme tail probabilities

    These improvements are particularly important for:
        - Extreme value analysis
        - Tail probability computations
        - Log-likelihood calculations with extreme parameter values

    Example:
        >>> # Enhanced normal distribution
        >>> normal = Normal(loc=0.0, scale=1.0)
        >>> # Stable computation of very small tail probabilities
        >>> extreme_value = torch.tensor(10.0)
        >>> log_tail_prob = normal.log_cdf(extreme_value)  # Numerically stable
    """

    # pylint: disable=not-callable, abstract-method
    def log_cdf(self, value: torch.Tensor) -> torch.Tensor:
        """Compute logarithm of cumulative distribution function.

        :param value: Values at which to evaluate log-CDF
        :type value: torch.Tensor

        :returns: Log-CDF values
        :rtype: torch.Tensor

        Uses PyTorch's ``special.log_ndtr`` function for numerical stability,
        which is specifically designed to handle extreme values without
        overflow or underflow issues.
        """
        return torch.special.log_ndtr((value - self.loc) / self.scale)

    def log_sf(self, value: torch.Tensor) -> torch.Tensor:
        """Compute logarithm of survival function (1 - CDF).

        :param value: Values at which to evaluate log-survival function
        :type value: torch.Tensor

        :returns: Log-survival function values
        :rtype: torch.Tensor

        Leverages the symmetry of the normal distribution to compute the
        survival function as the CDF evaluated at the reflection about the mean.
        This approach maintains numerical stability while avoiding direct
        computation of 1 - CDF.
        """
        # We take advantage of the symmetry of the normal distribution. The CDF
        # evaluated at the reflection about the mean will be the survival function.
        return torch.special.log_ndtr((self.loc - value) / self.scale)


class LogNormal(dist.LogNormal):
    """Enhanced log-normal distribution with numerically stable log-space functions.

    This class extends PyTorch's standard LogNormal distribution with improved
    implementations of log-CDF and log-survival functions for better numerical
    stability, particularly important given the log-normal's heavy tail behavior.

    Key Improvements:
        - Stable log-CDF computation using ``log_ndtr``
        - Numerically stable log-survival function
        - Maintains compatibility with PyTorch's LogNormal interface
        - Better handling of extreme values in both tails

    The log-normal distribution is particularly sensitive to numerical issues
    because of its relationship to the normal distribution through logarithmic
    transformation and its heavy-tailed nature.

    Example:
        >>> # Enhanced log-normal distribution
        >>> lognormal = LogNormal(loc=0.0, scale=1.0)
        >>> # Stable computation for extreme values
        >>> large_value = torch.tensor(1000.0)
        >>> log_tail_prob = lognormal.log_sf(large_value)  # Numerically stable
    """

    # pylint: disable=not-callable, abstract-method
    def log_cdf(self, value: torch.Tensor) -> torch.Tensor:
        """Compute logarithm of cumulative distribution function.

        :param value: Values at which to evaluate log-CDF
        :type value: torch.Tensor

        :returns: Log-CDF values
        :rtype: torch.Tensor

        Transforms the problem to the underlying normal distribution for
        stable computation using log_ndtr.
        """
        return torch.special.log_ndtr((torch.log(value) - self.loc) / self.scale)

    def log_sf(self, value: torch.Tensor) -> torch.Tensor:
        """Compute logarithm of survival function.

        :param value: Values at which to evaluate log-survival function
        :type value: torch.Tensor

        :returns: Log-survival function values
        :rtype: torch.Tensor

        Uses the relationship between log-normal and normal distributions
        to compute stable log-survival probabilities.
        """
        return torch.special.log_ndtr((self.loc - torch.log(value)) / self.scale)


# pylint: disable=abstract-method
class Lomax(dist.transformed_distribution.TransformedDistribution, CustomDistribution):
    r"""Lomax distribution implementation (shifted Pareto distribution).

    The Lomax distribution is a shifted version of the Pareto distribution,
    also known as the Pareto Type II distribution. It's implemented as a
    transformed Pareto distribution with an affine transformation.

    :param lambda_: Scale parameter (must be positive)
    :type lambda_: torch.Tensor
    :param alpha: Shape parameter (must be positive)
    :type alpha: torch.Tensor
    :param args: Additional arguments for the base distribution
    :param kwargs: Additional keyword arguments for the base distribution

    Mathematical Definition:
        .. math::
            \begin{align*}
            \text{If } X &\sim \text{Pareto}(\lambda, \alpha), \text{then } \\ \\
                Y &\sim \text{Lomax}(\lambda, \alpha), \text{where } \\ \\
                    Y &= X - \lambda
            \end{align*}

    The distribution is implemented using PyTorch's TransformedDistribution
    framework with a Pareto base distribution and an affine transformation.

    Example:
        >>> # Lomax distribution for modeling heavy-tailed phenomena
        >>> lambda_param = torch.tensor(1.0)
        >>> alpha_param = torch.tensor(2.0)
        >>> lomax = Lomax(lambda_=lambda_param, alpha=alpha_param)
        >>> samples = lomax.sample((1000,))
    """

    def __init__(self, lambda_: torch.Tensor, alpha: torch.Tensor, *args, **kwargs):
        """Initialize Lomax distribution as transformed Pareto.

        :param lambda_: Scale parameter
        :param alpha: Shape parameter
        :param args: Additional base distribution arguments
        :param kwargs: Additional base distribution keyword arguments
        """
        # Build the base distribution and the transforms (just a shift in the output)
        base_dist = dist.Pareto(scale=lambda_, alpha=alpha)
        transforms = [dist.transforms.AffineTransform(loc=-lambda_, scale=1)]
        super().__init__(base_dist, transforms, *args, **kwargs)


class ExpLomax(dist.Distribution, CustomDistribution):
    r"""Exponential-Lomax distribution implementation.

    This distribution is created by taking the logarithm of a Lomax-distributed
    random variable. It's useful for modeling log-scale phenomena that exhibit
    heavy-tailed behavior.

    :param lambda_: Scale parameter for the underlying Lomax distribution
    :type lambda_: torch.Tensor
    :param alpha: Shape parameter for the underlying Lomax distribution
    :type alpha: torch.Tensor
    :param validate_args: Whether to validate arguments. Defaults to None.
    :type validate_args: Optional[bool]

    Mathematical Definition:
        .. math::
            \begin{align*}
            \text{If } X &\sim \text{Lomax}(\lambda, \alpha), \text{then } \\ \\
                Y &= \log(X) \sim \text{ExpLomax}(\lambda, \alpha)
            \end{align*}

    The density and sampler are written on the log scale, so they stay finite
    where :math:`\exp(y)` would overflow or underflow.
    """

    arg_constraints = {"lambda_": constraints.positive, "alpha": constraints.positive}
    support = constraints.real
    has_rsample = True

    def __init__(
        self,
        lambda_: torch.Tensor,
        alpha: torch.Tensor,
        validate_args: Optional[bool] = None,
    ):
        """Initialize Exponential-Lomax distribution.

        :param lambda_: Scale parameter
        :param alpha: Shape parameter
        :param validate_args: Validation flag
        """
        self.lambda_, self.alpha = dist.utils.broadcast_all(lambda_, alpha)
        super().__init__(self.alpha.shape, validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        """Return a copy of the distribution with a new batch shape."""
        new = self._get_checked_instance(ExpLomax, _instance)
        batch_shape = torch.Size(batch_shape)
        new.lambda_ = self.lambda_.expand(batch_shape)
        new.alpha = self.alpha.expand(batch_shape)
        super(ExpLomax, new).__init__(batch_shape, validate_args=False)
        new._validate_args = self._validate_args  # pylint: disable=protected-access
        return new

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        r"""With :math:`t = y - \log\lambda`,
        :math:`\log p(y) = \log\alpha + t - (\alpha + 1)\log(1 + e^t)`."""
        if self._validate_args:
            self._validate_sample(value)
        t = value - torch.log(self.lambda_)
        return (
            torch.log(self.alpha)
            + t
            - (self.alpha + 1) * torch.logaddexp(t, torch.zeros_like(t))
        )

    def cdf(self, value: torch.Tensor) -> torch.Tensor:
        r""":math:`1 - (1 + e^t)^{-\alpha}` with :math:`t = y - \log\lambda`."""
        if self._validate_args:
            self._validate_sample(value)
        t = value - torch.log(self.lambda_)
        return -torch.expm1(-self.alpha * torch.logaddexp(t, torch.zeros_like(t)))

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        r"""Draw :math:`\log\lambda + \log(e^{E/\alpha} - 1)` with
        :math:`E \sim \text{Exponential}(1)`, evaluating
        :math:`\log(e^t - 1)` stably for both small and large :math:`t`."""
        shape = self._extended_shape(sample_shape)
        alpha = self.alpha.expand(shape)
        t = torch.empty_like(alpha).exponential_() / alpha
        log_expm1 = torch.where(
            t < 1,
            torch.log(torch.expm1(t.clamp(max=1))),
            t + torch.log1p(-torch.exp(-t.clamp(min=1))),
        )
        return torch.log(self.lambda_.expand(shape)) + log_expm1


class ExpExponential(
    dist.transformed_distribution.TransformedDistribution, CustomDistribution
):
    r"""Exponential-Exponential distribution implementation.

    This distribution is created by taking the logarithm of an exponentially
    distributed random variable. It's also known as the Gumbel distribution
    and is useful for extreme value modeling.

    :param rate: Rate parameter for the underlying exponential distribution
    :type rate: torch.Tensor
    :param args: Additional arguments for the base distribution
    :param kwargs: Additional keyword arguments for the base distribution

    Mathematical Definition:
        .. math::
            \begin{align*}
            \text{If } X &\sim \text{Exponential}(\text{rate}), \text{then } \\ \\
                Y &= \log(X) \sim \text{ExpExponential}(\text{rate})
            \end{align*}
    """

    def __init__(self, rate: torch.Tensor, *args, **kwargs):
        """Initialize Exponential-Exponential distribution.

        :param rate: Rate parameter for base exponential distribution
        :param args: Additional arguments
        :param kwargs: Additional keyword arguments
        """
        # Build the base distribution (Exponential) and transforms (log)
        base_dist = dist.Exponential(rate=rate)
        transforms = [dist.transforms.ExpTransform().inv]
        super().__init__(base_dist, transforms, *args, **kwargs)


class ExpGamma(dist.Distribution, CustomDistribution):
    r"""Exponential-Gamma distribution implementation.

    This distribution is created by taking the logarithm of a Gamma-distributed
    random variable. It's useful for modeling log-scale phenomena that exhibit
    gamma-like behavior.

    :param concentration: Shape parameter for the underlying Gamma distribution
    :type concentration: torch.Tensor
    :param rate: Rate parameter for the underlying Gamma distribution
    :type rate: torch.Tensor
    :param validate_args: Whether to validate arguments. Defaults to None.
    :type validate_args: Optional[bool]

    Mathematical Definition:
        .. math::
            \begin{align*}
            \text{If } X &\sim \text{Gamma}(\text{concentration}, \text{rate}), \text{then } \\ \\
                Y &= \log(X) \sim \text{ExpGamma}(\text{concentration}, \text{rate})
            \end{align*}

    The density and sampler are written on the log scale. Computing them through
    :math:`\exp(y)` fails for small concentrations, where gamma variates and
    :math:`\exp(y)` underflow to zero.
    """

    arg_constraints = {
        "concentration": constraints.positive,
        "rate": constraints.positive,
    }
    support = constraints.real
    has_rsample = True

    def __init__(
        self,
        concentration: torch.Tensor,
        rate: torch.Tensor,
        validate_args: Optional[bool] = None,
    ):
        """Initialize Exponential-Gamma distribution.

        :param concentration: Shape parameter for base Gamma distribution
        :param rate: Rate parameter for base Gamma distribution
        :param validate_args: Validation flag
        """
        self.concentration, self.rate = dist.utils.broadcast_all(concentration, rate)
        super().__init__(self.concentration.shape, validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        """Return a copy of the distribution with a new batch shape."""
        new = self._get_checked_instance(ExpGamma, _instance)
        batch_shape = torch.Size(batch_shape)
        new.concentration = self.concentration.expand(batch_shape)
        new.rate = self.rate.expand(batch_shape)
        super(ExpGamma, new).__init__(batch_shape, validate_args=False)
        new._validate_args = self._validate_args  # pylint: disable=protected-access
        return new

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        r""":math:`\log p(y) = \alpha(\log\beta + y) - \beta e^y - \log\Gamma(\alpha)`."""
        if self._validate_args:
            self._validate_sample(value)
        return (
            self.concentration * (torch.log(self.rate) + value)
            - self.rate * torch.exp(value)
            - torch.lgamma(self.concentration)
        )

    def cdf(self, value: torch.Tensor) -> torch.Tensor:
        """Regularized lower incomplete gamma function at ``rate * exp(value)``."""
        if self._validate_args:
            self._validate_sample(value)
        return torch.special.gammainc(self.concentration, self.rate * torch.exp(value))

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        """Draw log-gamma variates that stay finite for small concentrations."""
        shape = self._extended_shape(sample_shape)
        return _log_gamma_variates(self.concentration.expand(shape)) - torch.log(
            self.rate.expand(shape)
        )


class ExpDirichlet(dist.Distribution, CustomDistribution):
    r"""Exponential-Dirichlet distribution implementation.

    This distribution is created by taking the element-wise logarithm of a
    Dirichlet-distributed random vector. It's useful for modeling log-scale
    compositional data and log-probability vectors.

    :param concentration: Concentration parameters for the underlying Dirichlet
    :type concentration: torch.Tensor
    :param validate_args: Whether to validate arguments. Defaults to None.
    :type validate_args: Optional[bool]

    Mathematical Definition:
        .. math::
            \begin{align*}
            \text{If } X &\sim \text{Dirichlet}(\alpha), \text{then } \\ \\
            Y &= \log(X) \sim \text{ExpDirichlet}(\alpha)
            \end{align*}

    The support is the log-simplex (:py:data:`log_simplex`): non-positive vectors
    whose exponentials sum to one.
    """

    arg_constraints = {
        "concentration": constraints.independent(constraints.positive, 1)
    }
    support = log_simplex
    has_rsample = True

    def __init__(
        self,
        concentration: torch.Tensor,
        validate_args: Optional[bool] = None,
    ):
        """Initialize Exponential-Dirichlet distribution.

        :param concentration: Concentration parameter vector
        :param validate_args: Validation flag
        """
        if concentration.dim() < 1:
            raise ValueError("`concentration` must be at least one-dimensional.")
        self.concentration = concentration
        super().__init__(
            concentration.shape[:-1],
            concentration.shape[-1:],
            validate_args=validate_args,
        )

    def expand(self, batch_shape, _instance=None):
        """Return a copy of the distribution with a new batch shape."""
        new = self._get_checked_instance(ExpDirichlet, _instance)
        batch_shape = torch.Size(batch_shape)
        new.concentration = self.concentration.expand(batch_shape + self.event_shape)
        super(ExpDirichlet, new).__init__(
            batch_shape, self.event_shape, validate_args=False
        )
        new._validate_args = self._validate_args  # pylint: disable=protected-access
        return new

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        r"""Log density of the first :math:`K-1` components of ``value``.

        Because :math:`\sum_i \exp(y_i) = 1`, the last component is determined by
        the others. With :math:`x = \exp(y)`, the Dirichlet density of the first
        :math:`K-1` components of :math:`x` times the Jacobian
        :math:`\prod_{i < K} x_i` of the change of variables is

        .. math::
            \log p(y_{1:K-1}) = \sum_{i=1}^{K} (\alpha_i - 1) y_i + \sum_{i < K} y_i
            - \log B(\alpha) = \sum_{i=1}^{K} \alpha_i y_i - y_K - \log B(\alpha).

        The :math:`-y_K` remains because the Dirichlet kernel has :math:`K` factors
        but the Jacobian has only :math:`K-1`.
        """
        if self._validate_args:
            self._validate_sample(value)
        alpha = self.concentration
        return (
            (alpha * value).sum(-1)
            - value[..., -1]
            + torch.lgamma(alpha.sum(-1))
            - torch.lgamma(alpha).sum(-1)
        )

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        """Draw reparameterized samples as normalized log-gamma variates, which
        stay finite for small concentrations (unlike the log of a Dirichlet draw).
        """
        log_gamma = _log_gamma_variates(
            self.concentration.expand(self._extended_shape(sample_shape))
        )
        return log_gamma - torch.logsumexp(log_gamma, dim=-1, keepdim=True)

    def sample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        """Draw samples (without gradients) using :py:meth:`rsample`."""
        with torch.no_grad():
            return self.rsample(sample_shape)


# pylint: enable=abstract-method
