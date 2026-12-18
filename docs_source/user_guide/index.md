# User guide

The user guide explains how SciStanPy works, one step of the Bayesian workflow at a
time. For complete worked analyses, see the {doc}`/examples/index`. For every class
and function, see the {doc}`/api/index`.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} {fas}`diagram-project` Building models
:link: models
:link-type: doc

Parameters, constants, observables, shapes, and naming.
:::

:::{grid-item-card} {fas}`chart-area` Distributions and operations
:link: distributions
:link-type: doc

Every available distribution, the transformations that connect them, and when to
use the log-space variants.
:::

:::{grid-item-card} {fas}`gears` Fitting models
:link: inference
:link-type: doc

Prior simulation with NumPy, MAP estimation with PyTorch, and MCMC with Stan.
:::

:::{grid-item-card} {fas}`magnifying-glass-chart` Working with results
:link: results
:link-type: doc

Diagnostics, predictive checks, ArviZ, and saving and loading large results.
:::

:::{grid-item-card} {fas}`code` How SciStanPy writes Stan
:link: stan_code
:link-type: doc

What the generated program contains, and the optimizations applied for you.
:::

::::

```{toctree}
:hidden:

models
distributions
inference
results
stan_code
```
