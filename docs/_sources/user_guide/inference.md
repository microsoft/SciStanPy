# Fitting models

One SciStanPy model supports three kinds of computation, each on the backend best
suited to it:

| Method | Backend | Returns | Use it to |
|---|---|---|---|
| {py:meth}`~scistanpy.model.model.Model.draw` | NumPy and SciPy | Arrays of draws | Simulate from the prior |
| {py:meth}`~scistanpy.model.model.Model.prior_predictive` | NumPy and SciPy | Interactive dashboard | Tune priors |
| {py:meth}`~scistanpy.model.model.Model.map` | PyTorch | {py:class}`~scistanpy.model.results.map.MAP` | Find the most probable parameters quickly, on CPU or GPU |
| {py:meth}`~scistanpy.model.model.Model.mcmc` | Stan | {py:class}`~scistanpy.model.results.hmc.SampleResults` | Sample the full posterior |

The examples on this page use the linear regression from {doc}`models`:

```python
import numpy as np
import scistanpy as ssp


class LinearRegression(ssp.Model):
    def __init__(self, x, y):
        super().__init__(default_data={"y": y})
        self.intercept = ssp.parameters.Normal(mu=0.0, sigma=10.0)
        self.slope = ssp.parameters.Normal(mu=0.0, sigma=10.0)
        self.noise = ssp.parameters.HalfNormal(sigma=5.0)
        self.x = ssp.Constant(x, togglable=False)
        self.y = ssp.parameters.Normal(mu=self.intercept + self.slope * self.x, sigma=self.noise)


ssp.manual_seed(0)  # Makes all of SciStanPy's random numbers reproducible
x = np.linspace(0, 10, 20)
model = LinearRegression(x, y=1.5 + 0.8 * x + np.random.default_rng(0).normal(0, 1, size=20))
```

## Simulate from the prior

`draw` samples every named variable in the model, passing each draw down the
model's dependency graph:

```python
prior = model.draw(1000)  # {"intercept": array of shape (1000,), ..., "y": (1000, 20)}
prior_xr = model.draw(1000, as_xarray=True)  # The same, as a labeled xarray Dataset
```

Prior draws answer the question "what does my model think the data could look
like?" before any fitting. If the answer is implausible, change the priors.

## Explore priors interactively

In Jupyter, {py:meth}`~scistanpy.model.model.Model.prior_predictive` opens a
dashboard with a slider for every floating-point constant in the model. Move the
sliders, press the update button, and the plots of the prior predictive
distribution update. You can choose which variable to plot and how: as an ECDF, a
kernel density estimate, violin plots across a dimension, or a relationship with an
independent variable. The {doc}`quickstart </getting_started/quickstart>` shows the
dashboard.

## Find the most probable parameters with PyTorch

{py:meth}`~scistanpy.model.model.Model.map` converts the model to a PyTorch module
and maximizes the posterior density with the Adam optimizer:

```python
map_fit = model.map(lr=0.01)
print(map_fit.slope.map)  # The MAP estimate of the slope
```

Every named variable is an attribute of the result, with its MAP estimate in `.map`.
The optimization stops when the loss has not improved for `early_stop` epochs (10 by
default), and `map_fit.losses` holds its trajectory. If repeated fits from different
starting points disagree, the optimizer stopped too early: increase `lr`,
`early_stop`, or both.

MAP estimation is fast, so it is a good first check of a new model, and it scales
to very large models. To run on a GPU, pass `device="cuda"`. To check the fit,
{py:meth}`~scistanpy.model.results.map.MAP.get_inference_obj` draws from the model
with every parameter fixed at its MAP estimate and returns an object with the same
model-checking tools as MCMC results:

```python
map_checks = map_fit.get_inference_obj(n=1000)
map_checks.run_ppc()  # Posterior predictive checks at the MAP estimate
```

These draws ignore the uncertainty in the parameters themselves. For that, and for
hierarchical models, where the posterior mode can be misleading, use MCMC. The
{doc}`deep mutational scanning example </examples/dms_enrichment>` shows the
difference.

### Using the PyTorch module directly

{py:meth}`~scistanpy.model.model.Model.to_pytorch` returns the underlying
`torch.nn.Module`. Calling it with observed data returns the log joint density of
the data and the current parameter values, so you can write your own training loop
or use the model as a differentiable component of a larger system:

```python
import torch

module = model.to_pytorch(seed=0)
optimizer = torch.optim.Adam(module.parameters(), lr=0.01)
y = torch.tensor(model.default_data["y"])
for _ in range(2000):
    optimizer.zero_grad()
    loss = -module(y=y)  # Negative log density
    loss.backward()
    optimizer.step()
estimates = module.export_params()  # {"intercept": tensor, "slope": tensor, ...}
```

## Sample the posterior with Stan

{py:meth}`~scistanpy.model.model.Model.mcmc` writes a Stan program for the model,
compiles it, and samples it with Stan's No-U-Turn sampler:

```python
results = model.mcmc()
results.diagnose()
```

By default, `mcmc` runs four chains of 1,000 warmup and 1,000 sampling iterations
each. Keyword arguments are passed to CmdStanPy's
{py:meth}`~cmdstanpy.CmdStanModel.sample`, so all of Stan's sampler settings are
available:

```python
results = model.mcmc(
    chains=8,
    iter_sampling=2000,
    adapt_delta=0.95,  # Smaller steps, which can remove divergences
    seed=42,
)
```

SciStanPy adds a few options of its own:

`output_dir`
: Where to write the Stan program, the compiled executable, and the sampler output.
  By default, these go to a temporary directory that is deleted when Python exits.
  A compiled program is reused for as long as the model's Stan code does not
  change, including across Python sessions when `output_dir` is fixed.

`data`
: Observed data to use instead of the model's `default_data`.

`inits`
: Pass `"prior"` to start each chain from a draw from the prior.

`precision`
: The floating-point precision in which samples are stored: `"single"` (the
  default), `"double"`, or `"half"`.

`use_dask`
: Analyze the results lazily with Dask. See {doc}`results`.

Because hyperparameters are data in the generated program, changing a prior (or the
data) does not require recompiling.

### Run on a cluster

Large models can take hours to sample. With `delay_run=True`, `mcmc` compiles the
model and saves everything needed to sample it, including the model itself, without
sampling:

```python
import os

os.makedirs("fits/regression", exist_ok=True)
model.mcmc(output_dir="fits/regression", delay_run=True, chains=8)
```

This writes `fits/regression/model-delay.pkl`. Later, on a machine that shares the
output directory, such as a cluster node, run the sampling with
{py:func}`~scistanpy.model.model.run_delayed_mcmc`:

```python
from scistanpy.model.model import run_delayed_mcmc

results = run_delayed_mcmc("fits/regression/model-delay.pkl")
```

## Check that a model can recover its parameters

Before fitting real data, it is good practice to fit data simulated from the model
itself and check that the fit recovers the parameters that generated them.
{py:meth}`~scistanpy.model.model.Model.simulate_mcmc` and
{py:meth}`~scistanpy.model.model.Model.simulate_map` do both steps at once:

```python
simulated_data, results = model.simulate_mcmc()
```

## Next steps

- {doc}`results` covers diagnostics, model checking, and large results.
- {doc}`stan_code` explains what the generated Stan program contains.
