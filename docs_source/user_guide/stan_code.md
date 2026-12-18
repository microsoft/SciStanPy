# How SciStanPy writes Stan

SciStanPy translates each model into a Stan program. You never have to read that
program, but you always can, and knowing what goes into it helps you write models
that sample well.

## Inspect the program

{py:meth}`~scistanpy.model.model.Model.to_stan` writes and compiles the program and
returns a {py:class}`~scistanpy.model.stan.stan_model.StanModel`, a subclass of
CmdStanPy's {py:class}`~cmdstanpy.CmdStanModel`:

```python
stan_model = model.to_stan()
print(stan_model.code())
```

`code()` shows SciStanPy's custom functions as `#include` lines. The `model.stan`
file in `stan_model.output_dir` has them expanded and is formatted by Stan's own
formatter, so it is a complete, self-contained Stan program that you can share or
modify.

For the eight schools model from the {doc}`examples </examples/eight_schools>`,
SciStanPy writes:

```stan
data {
    vector[8] effect;
    vector<lower=0>[8] effect__sigma;
    real mu__mu;
    real<lower=0> mu__sigma;
    real<lower=0> tau__sigma;
}

parameters {
    real mu;
    real<lower=0.0> tau;
    vector[8] theta_raw;
}

transformed parameters {
    vector[8] theta;

    theta = mu + tau .* theta_raw;
}

model {
    mu ~ normal(mu__mu, mu__sigma);
    tau ~ normal(0, tau__sigma);
    theta_raw ~ std_normal();
    effect ~ normal(theta, effect__sigma);
}

generated quantities {
    array[8] real effect_ppc;

    effect_ppc = normal_rng(theta, effect__sigma);
}
```

## Where each component goes

SciStanPy sorts the model's components so that each is defined before it is used,
and places each in the appropriate Stan block:

| Component | Stan block |
|---|---|
| Constants, including hyperparameters, and observed data | `data` |
| Computations that depend only on data | `transformed data` |
| Parameters | `parameters` |
| Transformed parameters | `transformed parameters` |
| Distributions of parameters and observables | `model` |
| A replicated draw of every observable, named `<observable>_ppc` | `generated quantities` |

Unnamed constants are named after the component and argument that they belong to,
such as `mu__sigma` for the `sigma` of `mu`. Types, sizes, and bounds are inferred
from the values and distributions. Loops are derived from array shapes, shared
across consecutive statements, and vectorized along the last dimension.

## Optimizations applied for you

SciStanPy applies several techniques that experienced Stan programmers use by hand:

Non-centered hierarchies
: Normal parameters whose location or scale are themselves parameters are sampled
  through a standard normal `_raw` variable, as `theta` is above. This removes the
  funnel geometry that causes divergences in hierarchical models. Pass
  `noncentered=False` to turn it off for a parameter.

Hyperparameters as data
: Prior settings are data, not literals in the code, so one compiled program serves
  any prior settings. A new model instance that differs only in its priors or data
  reuses the existing executable.

Computations done once
: Terms that depend only on data, such as multinomial coefficients, are computed
  once in `transformed data` rather than at every evaluation of the log density.

Numerically stable functions
: Log-space operations, such as `log_sigmoid_growth` and `normalize_log`, and
  log-space distributions, such as `ExpDirichlet` and `MultinomialLogTheta`,
  compile to log-space Stan code. Custom functions are included only when a model
  uses them.

## Compilation options

By default, programs are compiled with the Stan compiler's `O1` optimizations and
multithreading support (`STAN_THREADS`). `to_stan` and `mcmc` accept CmdStanPy's
compilation options, including `stanc_options`, `cpp_options`, `user_header`, and
`force_compile`. Options that you pass replace the defaults:

```python
stan_model = model.to_stan(
    stanc_options={"O1": True},
    cpp_options={"STAN_THREADS": True, "STAN_CPP_OPTIMS": True},
)
```

## Other Stan algorithms

`StanModel` also wraps CmdStanPy's other methods, including `optimize`,
`variational`, `pathfinder`, `laplace_sample`, `log_prob`, and
`generate_quantities`. Pass the observed data as `data`, and SciStanPy fills in the
rest. Support for these methods is experimental, and they return CmdStanPy's result
objects rather than SciStanPy's:

```python
pathfinder_fit = model.to_stan().pathfinder(data=model.default_data)
```
