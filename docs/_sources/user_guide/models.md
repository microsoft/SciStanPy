# Building models

A SciStanPy model is a Python class that describes how your data were generated.
This page covers the building blocks and the rules that connect them.

## A model is a class

Subclass {py:class}`~scistanpy.model.model.Model`, call `super().__init__()`, and
assign the model's components as attributes in `__init__`. Here is a linear
regression:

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


x = np.linspace(0, 10, 20)
model = LinearRegression(x, y=1.5 + 0.8 * x + np.random.normal(0, 1, size=20))
```

The attribute names become the variable names everywhere: in the generated Stan
program, in prior draws, and in fit results. `print(model)` lists every component.

## Components

Models are built from four kinds of components.

Parameters
: Random variables, created from the distributions in
  {py:mod}`scistanpy.parameters <scistanpy.model.components.parameters>`, such as
  `ssp.parameters.Normal(mu=0.0, sigma=1.0)`. Distribution arguments are always
  passed by keyword. A parameter's arguments can be numbers, arrays, or other model
  components, which is how dependencies between variables are expressed.

Observables
: Parameters whose values are measured. You do not declare them: any parameter
  that no other component depends on is observed, like `y` above. Its data are
  matched by name, from the `default_data` given to `super().__init__()` or from the
  `data` argument of the fitting methods.

Transformed parameters
: Deterministic functions of other components, created with arithmetic (`+`, `-`,
  `*`, `/`, `**`, and unary `-`), indexing, and the functions in
  {py:mod}`scistanpy.operations`. `self.intercept + self.slope * self.x` above is a
  transformed parameter.

Constants
: Fixed values, such as data that are not modeled and hyperparameters. Numbers and
  arrays passed to distributions and operations are converted to constants
  automatically. Wrap a value in
  {py:class}`ssp.Constant <scistanpy.model.components.constants.Constant>` yourself
  to give it a name.

## Shapes and broadcasting

Every component has a shape. Parameters take a `shape` argument, and shapes combine
by NumPy's broadcasting rules. In this model, every group's mean has its own prior,
and the observations in each row share their group's mean:

```python
class Groups(ssp.Model):
    def __init__(self, y):  # y has shape (n_groups, n_replicates)
        super().__init__(default_data={"y": y})
        n_groups = y.shape[0]
        self.group_mean = ssp.parameters.Normal(mu=0.0, sigma=5.0, shape=(n_groups, 1))
        self.noise = ssp.parameters.HalfNormal(sigma=1.0)
        self.y = ssp.parameters.Normal(mu=self.group_mean, sigma=self.noise, shape=y.shape)


model = Groups(np.random.normal(size=(4, 10)))
```

The size-1 dimension of `group_mean` broadcasts across replicates. The observable's
`shape` must match its data. SciStanPy checks every shape when the model is created,
so a mismatch raises an error immediately, in Python.

Indexing also works as in NumPy, with slices and integer arrays. Integer arrays are
the usual way to give each observation its group's parameters, as in the
{doc}`quickstart </getting_started/quickstart>`:

```python
group = np.array([0, 0, 1, 1, 1, 2])  # Group of each observation
means = ssp.parameters.Normal(mu=0.0, sigma=1.0, shape=(3,))
mean_of_each_observation = means[group]  # Shape (6,)
```

Shapes are fixed when the model is created. To fit the same model structure to a
dataset of a different size, create a new instance.

## Hierarchical models

A parameter whose arguments are other parameters forms a hierarchy:

```python
class Hierarchy(ssp.Model):
    def __init__(self, y):  # y has shape (n_groups, n_replicates)
        super().__init__(default_data={"y": y})
        self.population_mean = ssp.parameters.Normal(mu=0.0, sigma=5.0)
        self.population_sd = ssp.parameters.HalfNormal(sigma=2.0)
        self.group_mean = ssp.parameters.Normal(
            mu=self.population_mean, sigma=self.population_sd, shape=(y.shape[0], 1)
        )
        self.noise = ssp.parameters.HalfNormal(sigma=1.0)
        self.y = ssp.parameters.Normal(mu=self.group_mean, sigma=self.noise, shape=y.shape)
```

In Stan, SciStanPy samples hierarchical normal parameters such as `group_mean` in
their *non-centered* form, which avoids the funnel-shaped posteriors that make
hierarchical models hard to sample. When each group is measured precisely, the
centered form samples better: pass `noncentered=False`. The
{doc}`eight schools example </examples/eight_schools>` shows both.

## Constants and hyperparameters

The numbers in `Normal(mu=0.0, sigma=10.0)` become named constants, `intercept.mu`
and `intercept.sigma` (`intercept__mu` and `intercept__sigma` in Stan), which are
passed to Stan as data. Changing a prior therefore never requires recompiling.

Floating-point constants appear as sliders in the
{doc}`prior predictive dashboard <inference>`, so you can explore how they shape the
model's predictions. Integer constants have no slider and are integers in Stan, so
write hyperparameters as floats (`sigma=5.0`, not `sigma=5`). Pass `togglable=False`
for floating-point data that should not get a slider:

```python
concentration = ssp.Constant(np.array([0.02, 0.06, 0.11, 0.22]), togglable=False)
```

## Naming

Every attribute becomes a named variable, and intermediate results that are not
assigned to an attribute get generated names. Assign the intermediate quantities
you care about to attributes, as the `expected_rate` in the quickstart does, so that
they are easy to find in the Stan program and in the results. A few names are
reserved: names cannot start with an underscore, contain a double underscore, or end
in `_ppc`, which marks posterior predictive variables.

Every named component must contribute to at least one observable. To study a
derived quantity, such as a ratio of two parameters, compute it from the posterior
draws after fitting, as in the {doc}`bioassay example </examples/bioassay>`.

## Next steps

- {doc}`distributions` lists every distribution and operation.
- {doc}`inference` shows how to fit a model.
