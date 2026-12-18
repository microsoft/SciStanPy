# Distributions and operations

Every distribution in SciStanPy has three implementations, in SciPy, PyTorch, and
Stan, with parameter conventions translated automatically. That is what lets one
model run on all three backends. This page lists what is available.

## Distributions

All distributions are in {py:mod}`scistanpy.parameters
<scistanpy.model.components.parameters>`. Parameters follow Stan's conventions and
are always passed by keyword, for example `ssp.parameters.Gamma(alpha=2.0, beta=1.0)`.

### Continuous

| Distribution | Arguments | Support | Notes |
|---|---|---|---|
| {py:class}`~scistanpy.model.components.parameters.Normal` | `mu`, `sigma` | $\mathbb{R}$ | Non-centered automatically in hierarchies |
| {py:class}`~scistanpy.model.components.parameters.UnitNormal` | | $\mathbb{R}$ | $\operatorname{Normal}(0, 1)$ |
| {py:class}`~scistanpy.model.components.parameters.HalfNormal` | `sigma` | $[0, \infty)$ | Common prior for scale parameters |
| {py:class}`~scistanpy.model.components.parameters.LogNormal` | `mu`, `sigma` | $(0, \infty)$ | |
| {py:class}`~scistanpy.model.components.parameters.Beta` | `alpha`, `beta` | $(0, 1)$ | |
| {py:class}`~scistanpy.model.components.parameters.Gamma` | `alpha`, `beta` | $(0, \infty)$ | Shape and rate |
| {py:class}`~scistanpy.model.components.parameters.InverseGamma` | `alpha`, `beta` | $(0, \infty)$ | Shape and scale |
| {py:class}`~scistanpy.model.components.parameters.Exponential` | `beta` | $(0, \infty)$ | Rate |
| {py:class}`~scistanpy.model.components.parameters.Lomax` | `lambda_`, `alpha` | $[0, \infty)$ | Pareto type II with zero location; heavy-tailed |
| {py:class}`~scistanpy.model.components.parameters.Dirichlet` | `alpha` | Simplex | Proportions that sum to 1 over the last dimension |

### Log-space

These distributions describe the *logarithm* of a positive or simplex-valued random
variable. Use them for quantities that span orders of magnitude, such as growth
rates, concentrations, or variant frequencies, so that they are sampled on the scale
where Hamiltonian Monte Carlo works best:

| Distribution | Arguments | Distribution of | Support |
|---|---|---|---|
| {py:class}`~scistanpy.model.components.parameters.ExpExponential` | `beta` | $\log x$, $x \sim \operatorname{Exponential}$ | $\mathbb{R}$ |
| {py:class}`~scistanpy.model.components.parameters.ExpGamma` | `alpha`, `beta` | $\log x$, $x \sim \operatorname{Gamma}$ | $\mathbb{R}$ |
| {py:class}`~scistanpy.model.components.parameters.ExpLomax` | `lambda_`, `alpha` | $\log x$, $x \sim \operatorname{Lomax}$ | $\mathbb{R}$ |
| {py:class}`~scistanpy.model.components.parameters.ExpDirichlet` | `alpha` | $\log \boldsymbol{\theta}$, $\boldsymbol{\theta} \sim \operatorname{Dirichlet}$ | Log-simplex |

{py:class}`~scistanpy.model.components.parameters.ExpDirichlet` represents
high-dimensional compositions, such as the frequencies of every variant in a deep
mutational scan, as log-proportions, which do not underflow even for very rare
components. In Stan, it uses an isometric log-ratio transform. It pairs with
{py:class}`~scistanpy.model.components.parameters.MultinomialLogTheta` below, as in
the {doc}`deep mutational scanning example </examples/dms_enrichment>`.

### Discrete

Discrete distributions are for observed data. As in Stan, latent parameters must be
continuous.

| Distribution | Arguments | Support | Notes |
|---|---|---|---|
| {py:class}`~scistanpy.model.components.parameters.Binomial` | `N`, `theta` | $\{0, \ldots, N\}$ | |
| {py:class}`~scistanpy.model.components.parameters.Poisson` | `lambda_` | $\{0, 1, \ldots\}$ | |
| {py:class}`~scistanpy.model.components.parameters.Multinomial` | `theta`, `N` | Count vectors summing to $N$ | Probabilities |
| {py:class}`~scistanpy.model.components.parameters.MultinomialLogit` | `gamma`, `N` | Count vectors summing to $N$ | Unnormalized log-probabilities |
| {py:class}`~scistanpy.model.components.parameters.MultinomialLogTheta` | `log_theta`, `N` | Count vectors summing to $N$ | Log-probabilities |

Multinomial distributions are defined over the last dimension. Their multinomial
coefficients depend only on the data, so the generated Stan program computes them
once rather than at every step of the sampler.

## Operations

Arithmetic (`+`, `-`, `*`, `/`, `**`, and unary `-`) and indexing work directly on
model components. Other transformations are functions in
{py:mod}`scistanpy.operations`. They accept model components, arrays, and numbers,
and they broadcast like their NumPy counterparts.

| Operation | Computes |
|---|---|
| {py:func}`~scistanpy.operations.exp`, {py:func}`~scistanpy.operations.log`, {py:func}`~scistanpy.operations.abs_` | Elementwise functions |
| {py:func}`~scistanpy.operations.sigmoid`, {py:func}`~scistanpy.operations.log_sigmoid` | $1 / (1 + e^{-x})$ and its logarithm, computed stably |
| {py:func}`~scistanpy.operations.log1p_exp` | $\log(1 + e^{x})$, computed stably |
| {py:func}`~scistanpy.operations.sum_`, {py:func}`~scistanpy.operations.logsumexp` | Sum and log-sum-exp over the last dimension |
| {py:func}`~scistanpy.operations.normalize`, {py:func}`~scistanpy.operations.normalize_log` | Normalize to sum to 1 over the last dimension, in linear or log space |
| {py:func}`~scistanpy.operations.exponential_growth`, {py:func}`~scistanpy.operations.log_exponential_growth` | Exponential growth curves |
| {py:func}`~scistanpy.operations.binary_exponential_growth`, {py:func}`~scistanpy.operations.binary_log_exponential_growth` | Exponential growth between two time points |
| {py:func}`~scistanpy.operations.sigmoid_growth`, {py:func}`~scistanpy.operations.log_sigmoid_growth` | Logistic growth with a carrying capacity |
| {py:func}`~scistanpy.operations.sigmoid_growth_init_param`, {py:func}`~scistanpy.operations.log_sigmoid_growth_init_param` | Logistic growth parameterized by the initial value |
| {py:func}`~scistanpy.operations.convolve_sequence` | Convolution of a weight matrix over encoded sequences |

The log-space versions compute the logarithm of the result directly, which is more
accurate than taking the log of a tiny or huge value. The
{doc}`growth curves example </examples/growth_curves>` uses `log_sigmoid_growth`,
and the {doc}`growth model background </background/growth_models>` derives the growth
models.

## Cumulative distribution functions

Univariate distributions provide their CDFs and survival functions, and the
logarithms of both, as model components: `cdf`, `ccdf`, `log_cdf`, and `log_ccdf`.
The log versions are numerically stable far into the tails. For example, the
fraction of a cell population that is brighter than a sorting gate is a survival
function:

```python
import numpy as np
import scistanpy as ssp


class Sorting(ssp.Model):
    def __init__(self, n_cells, n_sorted, gate):
        super().__init__(default_data={"n_sorted": n_sorted})
        n_variants = len(n_cells)
        self.mean_brightness = ssp.parameters.Normal(mu=0.0, sigma=2.0, shape=(n_variants,))
        self.spread = ssp.parameters.HalfNormal(sigma=1.0)
        self.fraction_sorted = ssp.parameters.Normal.ccdf(
            x=gate, mu=self.mean_brightness, sigma=self.spread
        )
        self.n_sorted = ssp.parameters.Binomial(N=n_cells, theta=self.fraction_sorted)


model = Sorting(n_cells=np.array([500, 800, 650]), n_sorted=np.array([20, 310, 600]), gate=1.0)
```

## Next steps

- {doc}`inference` shows how to fit a model.
- The {doc}`API reference </api/index>` documents every distribution and operation
  in detail.
