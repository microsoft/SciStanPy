# Working with results

{py:meth}`~scistanpy.model.model.Model.mcmc` returns a
{py:class}`~scistanpy.model.results.hmc.SampleResults` object. This page covers how
to check it, explore it, and store it.

## The samples

The samples are an [ArviZ](https://python.arviz.org/) `InferenceData` object,
`results.inference_obj`, with these groups:

| Group | Contents |
|---|---|
| `posterior` | Every named parameter and transformed parameter |
| `posterior_predictive` | Replicated data for every observable, under the observable's name |
| `observed_data` | The data that the model was fit to |
| `sample_stats` | Sampler statistics from CmdStan, such as `divergent__` and `treedepth__` |

Every ArviZ function therefore works directly:

```python
import arviz as az

az.summary(results.inference_obj, var_names=["intercept", "slope"])
az.plot_trace(results.inference_obj, var_names=["slope"])
draws = az.extract(results.inference_obj)  # Chains and draws pooled into one dimension
```

Dimensions of size 1 are dropped, and dimensions of the same size at the same
position, counting from the right, share a name across variables.

## Diagnose the sampler

Check the sampler's diagnostics before trusting any result.
{py:meth}`~scistanpy.model.results.hmc.SampleResults.diagnose` runs every standard
check and reports the failures:

```python
results.diagnose()
```

| Check | Fails when | Default |
|---|---|---|
| Divergent transitions | Any transition diverged | |
| Tree depth | A transition reached the maximum tree depth | The sampler's `max_treedepth` |
| E-BFMI | A chain's energy Bayesian fraction of missing information is low | Below 0.2 |
| $\hat{R}$ | Chains disagree about a variable | 1.01 or more |
| Bulk and tail ESS | The effective sample size of a variable is small | 100 per chain or fewer |

Thresholds are arguments of `diagnose`. It also returns the indices of the failing
draws, chains, and variables, and stores all test results in
`results.inference_obj` for later use. Stan's guide to
[runtime warnings](https://mc-stan.org/learn-stan/diagnostics-warnings.html)
explains what each failure means and how to address it.

When some checks fail, two interactive tools help locate the problem:

- {py:meth}`~scistanpy.model.results.hmc.SampleResults.plot_sample_failure_quantile_traces`
  shows where the failing draws, such as divergent transitions, lie relative to the
  other draws, across all variables.
- {py:meth}`~scistanpy.model.results.hmc.SampleResults.plot_variable_failure_quantile_traces`
  lets you select a variable that failed a test and inspect its traces in every
  chain.

## Check the model

Passing diagnostics means that the sampler worked, not that the model is right.
Posterior predictive checks compare the data with replicated data from the fitted
model. {py:meth}`~scistanpy.model.results.base_classes.InferenceRes.run_ppc` builds
a dashboard of three complementary views:

- {py:meth}`~scistanpy.model.results.base_classes.InferenceRes.plot_posterior_predictive_samples`:
  each observation against intervals of its posterior predictive distribution.
- {py:meth}`~scistanpy.model.results.base_classes.InferenceRes.plot_observed_quantiles`:
  where each observation falls within its predictive distribution, which reveals
  systematic trends.
- {py:meth}`~scistanpy.model.results.base_classes.InferenceRes.check_calibration`:
  whether those quantiles are uniformly distributed, as they should be for a
  well-calibrated model.

The same tools work on the plug-in predictive draws from a MAP fit (see
{doc}`inference`).

## Save and load results

When `mcmc` runs, SciStanPy streams CmdStan's CSV output into a NetCDF file,
`model-<timestamp>.nc`, in the output directory. With a fixed `output_dir`, you can
load the results in a later session:

```python
import scistanpy as ssp

results = ssp.results.SampleResults.from_disk("fits/regression/model-20250101120000.nc")
```

CmdStan's CSV files with the same name prefix are found automatically. To save
results elsewhere, use
{py:meth}`~scistanpy.model.results.base_classes.InferenceRes.save_netcdf`.

## Results larger than memory

High-dimensional models can produce posteriors with billions of stored values.
Samples are stored in single precision by default (pass `precision="double"` to
`mcmc` to change that), and with `use_dask=True`, SciStanPy reads them lazily, in
chunks, and computes summaries and diagnostics with [Dask](https://www.dask.org/):

```python
results = model.mcmc(use_dask=True)
# Or, for results already on disk:
results = ssp.results.SampleResults.from_disk(
    "fits/large/model-20250101120000.nc", use_dask=True
)
```

You do not need to know Dask to use this. The same methods work, and SciStanPy
manages the chunking.
