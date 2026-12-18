# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for scistanpy.model.stan.stan_model module.

These tests verify Stan code generation without requiring CmdStan.
"""

# pylint: disable=missing-function-docstring, missing-class-docstring

import copy
import gc
import os
import shutil

import numpy as np
import pytest
from cmdstanpy import CmdStanModel

from scistanpy.defaults import DEFAULT_STANC_OPTIONS
from scistanpy.model import stan
from scistanpy.model.components.constants import Constant
from scistanpy.model.components.parameters import (
    Beta,
    Dirichlet,
    ExpDirichlet,
    Exponential,
    HalfNormal,
    Multinomial,
    MultinomialLogTheta,
    Normal,
    Poisson,
)
from scistanpy.model.model import Model
from scistanpy.model.stan.stan_model import (
    StanForLoop,
    StanModel,
    StanProgram,
    _update_cmdstanpy_func,
)


# ---------------------------------------------------------------------------
# Helper models
# ---------------------------------------------------------------------------
class SimpleModel(Model):
    def __init__(self):
        super().__init__()
        self.mu = Normal(mu=0.0, sigma=1.0)
        self.y = Normal(mu=self.mu, sigma=1.0, shape=(5,))


class HierarchicalModel(Model):
    def __init__(self):
        super().__init__()
        self.mu = Normal(mu=0.0, sigma=1.0)
        self.sigma = HalfNormal(sigma=1.0)
        self.y = Normal(mu=self.mu, sigma=self.sigma, shape=(10,))


class TransformedModel(Model):
    def __init__(self):
        super().__init__()
        self.a = Normal(mu=0.0, sigma=1.0)
        self.b = Normal(mu=0.0, sigma=1.0)
        self.ab = self.a + self.b
        self.y = Normal(mu=self.ab, sigma=1.0)


class BoundedModel(Model):
    def __init__(self):
        super().__init__()
        self.theta = Beta(alpha=2.0, beta=2.0)
        self.y = Normal(mu=self.theta, sigma=1.0, shape=(5,))


class ConstantInModel(Model):
    def __init__(self):
        super().__init__()
        self.shift = Constant(np.array([1.0, 2.0, 3.0]))
        self.mu = Normal(mu=0.0, sigma=1.0)
        self.y = Normal(mu=self.mu + self.shift, sigma=1.0)


class DiscreteModel(Model):
    def __init__(self):
        super().__init__()
        self.rate = HalfNormal(sigma=5.0)
        self.counts = Poisson(lambda_=self.rate, shape=(10,))


class SimplexModel(Model):
    def __init__(self):
        super().__init__()
        self.theta = Dirichlet(alpha=1.0, shape=(4,))
        self.counts = Multinomial(theta=self.theta, N=10)


# ---------------------------------------------------------------------------
# StanProgram construction
# ---------------------------------------------------------------------------
class TestStanProgram:
    """Test Stan program generation."""

    def test_construction(self):
        m = SimpleModel()
        prog = StanProgram(m)
        assert prog is not None

    def test_code_is_string(self):
        m = SimpleModel()
        prog = StanProgram(m)
        code = prog.code
        assert isinstance(code, str)
        assert len(code) > 0

    def test_code_contains_data_block(self):
        m = SimpleModel()
        prog = StanProgram(m)
        code = prog.code
        assert "data {" in code or "data{" in code

    def test_code_contains_parameters_block(self):
        m = SimpleModel()
        prog = StanProgram(m)
        code = prog.code
        assert "parameters {" in code or "parameters{" in code

    def test_code_contains_model_block(self):
        m = SimpleModel()
        prog = StanProgram(m)
        code = prog.code
        assert "model {" in code or "model{" in code

    def test_reserved_names_rejected(self):
        class ReservedModel(Model):
            def __init__(self):
                super().__init__()
                self.offset = Normal(mu=0.0, sigma=1.0)
                self.lower = Normal(mu=self.offset, sigma=1.0)
                self.y = Normal(mu=self.lower, sigma=1.0)

        # The model itself can be built (e.g., for PyTorch)
        model = ReservedModel()
        with pytest.raises(
            ValueError, match="reserved words in Stan.*: lower, offset$"
        ):
            StanProgram(model)


# ---------------------------------------------------------------------------
# Data block
# ---------------------------------------------------------------------------
class TestDataBlock:
    """Test data block generation."""

    def test_observable_in_data(self):
        m = SimpleModel()
        prog = StanProgram(m)
        data_code = prog.data_block
        assert "y" in data_code

    def test_constant_in_data(self):
        m = ConstantInModel()
        prog = StanProgram(m)
        data_code = prog.data_block
        assert "shift" in data_code

    def test_int_observable_declared_as_int(self):
        m = DiscreteModel()
        prog = StanProgram(m)
        data_code = prog.data_block
        assert "int" in data_code

    def test_half_normal_scale_declared_positive(self):
        data_code = StanProgram(HierarchicalModel()).data_block
        assert "real<lower=0> sigma__sigma;" in data_code


# ---------------------------------------------------------------------------
# Parameters block
# ---------------------------------------------------------------------------
class TestParametersBlock:
    """Test parameters block generation."""

    def test_latent_param_in_parameters(self):
        m = SimpleModel()
        prog = StanProgram(m)
        params_code = prog.parameters_block
        assert "mu" in params_code

    def test_bounded_param_declared_with_bounds(self):
        m = BoundedModel()
        prog = StanProgram(m)
        params_code = prog.parameters_block
        assert "lower" in params_code and "upper" in params_code

    def test_half_normal_has_lower_bound(self):
        m = HierarchicalModel()
        prog = StanProgram(m)
        params_code = prog.parameters_block
        assert "lower" in params_code

    def test_simplex_declared(self):
        m = SimplexModel()
        prog = StanProgram(m)
        params_code = prog.parameters_block
        assert "simplex" in params_code


# ---------------------------------------------------------------------------
# Model block
# ---------------------------------------------------------------------------
class TestModelBlock:
    """Test model block generation."""

    def test_contains_target_increment(self):
        m = SimpleModel()
        prog = StanProgram(m)
        model_code = prog.model_block
        assert "~" in model_code or "target" in model_code

    def test_normal_distribution_referenced(self):
        m = SimpleModel()
        prog = StanProgram(m)
        model_code = prog.model_block
        assert "normal" in model_code


# ---------------------------------------------------------------------------
# Transformed parameters block
# ---------------------------------------------------------------------------
class TestTransformedParametersBlock:
    """Test transformed parameters block."""

    def test_named_transformation_present(self):
        m = TransformedModel()
        prog = StanProgram(m)
        tp_code = prog.transformed_parameters_block
        assert "ab" in tp_code


# ---------------------------------------------------------------------------
# Generated quantities block
# ---------------------------------------------------------------------------
class TestGeneratedQuantities:
    """Test generated quantities block for posterior predictive."""

    def test_generated_quantities_present(self):
        m = SimpleModel()
        prog = StanProgram(m)
        code = prog.code
        assert "generated quantities" in code

    def test_scalar_parents_loop_over_last_dim(self):
        gq = StanProgram(SimpleModel()).generated_quantities_block
        assert "for (i in 1:5) y_ppc[i] = normal_rng(mu, y__sigma);" in gq

    def test_scalar_parents_loop_over_last_dim_discrete(self):
        gq = StanProgram(DiscreteModel()).generated_quantities_block
        assert "for (i in 1:10) counts_ppc[i] = poisson_rng(rate);" in gq

    def test_scalar_parents_loop_nested_in_outer_loop(self):
        class MatrixModel(Model):
            def __init__(self):
                super().__init__()
                self.mu = Normal(mu=0.0, sigma=1.0, shape=(3, 1))
                self.y = Normal(mu=self.mu, sigma=1.0, shape=(3, 5))

        gq = StanProgram(MatrixModel()).generated_quantities_block
        assert "for (i in 1:3) {" in gq
        assert "for (j in 1:5) y_ppc[i,j] = normal_rng(mu[i], y__sigma);" in gq

    def test_vector_parent_is_vectorized(self):
        class VectorModel(Model):
            def __init__(self):
                super().__init__()
                self.mu = Normal(mu=0.0, sigma=1.0, shape=(5,))
                self.y = Normal(mu=self.mu, sigma=1.0, shape=(5,))

        gq = StanProgram(VectorModel()).generated_quantities_block
        assert "y_ppc = normal_rng(mu, y__sigma);" in gq
        assert "for (" not in gq

    def test_multivariate_rng_is_not_looped(self):
        gq = StanProgram(SimplexModel()).generated_quantities_block
        assert "counts_ppc = multinomial_rng(theta, counts__N);" in gq


# ---------------------------------------------------------------------------
# Full code validity
# ---------------------------------------------------------------------------
class TestFullCode:
    """Test properties of complete Stan code."""

    def test_hierarchical_model_code(self):
        m = HierarchicalModel()
        prog = StanProgram(m)
        code = prog.code
        # Should contain all blocks
        assert "data" in code
        assert "parameters" in code
        assert "model" in code

    def test_no_python_artifacts(self):
        """Stan code should not contain Python-specific syntax."""
        m = SimpleModel()
        prog = StanProgram(m)
        code = prog.code
        assert "import " not in code
        assert "def " not in code
        assert "self." not in code

    def test_balanced_braces(self):
        """Stan code should have balanced curly braces."""
        m = SimpleModel()
        prog = StanProgram(m)
        code = prog.code
        assert code.count("{") == code.count("}")


# ---------------------------------------------------------------------------
# Loop structure
# ---------------------------------------------------------------------------
def _build(builder):
    class BuiltModel(Model):
        def __init__(self):
            super().__init__()
            builder(self)

    return BuiltModel()


def _loop_mismatches(program):
    """Components placed in a loop over a dimension they do not have. Loops keep
    their depth (and index variable) when an enclosing singleton loop is squashed."""
    mismatches = []

    def visit(block, loops):
        for item in block:
            if isinstance(item, StanForLoop):
                visit(item, loops + [item])
            else:
                mismatches.extend(
                    (item.model_varname, loop.depth)
                    for loop in loops
                    if item.shape[loop.depth - 1] != loop.end
                )

    visit(program, [])
    return mismatches


class TestLoopStructure:
    """Statements are only placed in loops over their own dimensions."""

    def test_interior_singleton_is_not_looped(self):
        def builder(m):
            m.a = Normal(mu=0.0, sigma=1.0, shape=(2, 3, 4, 5))
            m.b = Normal(mu=0.0, sigma=1.0, shape=(2, 1, 4, 5))
            m.y = Normal(mu=m.a + m.b, sigma=1.0)

        program = StanProgram(_build(builder))
        assert _loop_mismatches(program) == []

    def test_shallower_component_after_deeper_one(self):
        def builder(m):
            m.x = Normal(mu=0.0, sigma=1.0)
            m.a = Normal(mu=0.0, sigma=1.0, shape=(3, 4, 5))
            m.b = Normal(mu=m.x, sigma=1.0, shape=(3, 1, 5))
            m.y = Normal(mu=m.a + m.b, sigma=1.0)

        program = StanProgram(_build(builder))
        assert _loop_mismatches(program) == []

    def test_transformed_parameter_does_not_read_ahead(self):
        """A child with more dimensions is not computed inside a loop of its parent
        (it would read parent elements that are not yet computed)."""

        def builder(m):
            m.x = Normal(mu=0.0, sigma=1.0, shape=(3, 3))
            m.p = m.x * 2.0
            m.z = Normal(mu=0.0, sigma=1.0, shape=(3, 3, 3))
            m.c = m.p + m.z
            m.y = Normal(mu=m.c, sigma=1.0)

        program = StanProgram(_build(builder))
        tp_block = program.transformed_parameters_block
        p_loop = tp_block.index("p[i] =")
        c_loop = tp_block.index("c[i,j] =")
        assert tp_block.index("}", p_loop) < c_loop  # p is complete before c

    @pytest.mark.parametrize(
        "builder, statement",
        [
            (
                lambda m: setattr(
                    m, "x", Dirichlet(alpha=np.ones((2, 4)), shape=(2, 4))
                ),
                "x[i] ~ dirichlet(x__alpha[i])",
            ),
            (
                lambda m: setattr(
                    m, "x", Normal(mu=np.zeros((3, 4)), sigma=np.ones((3, 4)))
                ),
                "x[i] ~ normal(x__mu[i], x__sigma[i])",
            ),
        ],
    )
    def test_all_constants_multidimensional(self, builder, statement):
        """The first component compiled need not be at assignment depth 0."""
        program = StanProgram(_build(builder))
        first = min(
            program.node_to_depth,
            key=lambda c: (program.node_to_depth[c], c.assign_depth),
        )
        assert first.assign_depth > 0
        assert statement in program.model_block
        assert _loop_mismatches(program) == []


# ---------------------------------------------------------------------------
# Distribution-specific code
# ---------------------------------------------------------------------------
class TestDistributionCodegen:
    def test_dirichlet_observable_ppc_is_vector(self):
        def builder(m):
            m.x = Dirichlet(alpha=np.ones((2, 4)), shape=(2, 4))

        gq = StanProgram(_build(builder)).generated_quantities_block
        assert "array[2] simplex[4] x_ppc;" in gq
        assert "x_ppc[i] = dirichlet_rng(x__alpha[i]);" in gq

    def test_dirichlet_scalar_concentration_parameter(self):
        def builder(m):
            m.conc = HalfNormal(sigma=1.0)
            m.theta = Dirichlet(alpha=m.conc, shape=(4,))
            m.y = Multinomial(theta=m.theta, N=10)

        code = StanProgram(_build(builder)).code
        assert "theta ~ dirichlet(rep_vector(conc, 4));" in code

    def test_observed_expdirichlet_is_data(self):
        def builder(m):
            m.x = ExpDirichlet(alpha=np.ones(4), shape=(4,))

        code = StanProgram(_build(builder)).code
        assert "x_raw" not in code
        assert "inv_ilr" not in code
        assert "vector<upper=0.0>[4] x_ppc;" in code

    def test_halfnormal_ppc_is_positive(self):
        def builder(m):
            m.y = HalfNormal(sigma=2.0, shape=(3,))

        gq = StanProgram(_build(builder)).generated_quantities_block
        assert "abs(normal_rng(0, y__sigma))" in gq

    def test_multinomial_log_theta_keeps_all_children(self):
        def builder(m):
            m.lt = ExpDirichlet(alpha=1.0, shape=(3,))
            m.counts = MultinomialLogTheta(log_theta=m.lt, N=10)

        model = _build(builder)
        assert model.counts.coefficient is not None
        latent = MultinomialLogTheta(log_theta=np.log(np.full(3, 1 / 3)), N=10)
        first = Normal(mu=latent, sigma=1.0, shape=(3,))
        second = Normal(mu=latent, sigma=2.0, shape=(3,))
        assert latent.children == [first, second]
        assert latent.coefficient is None


# ---------------------------------------------------------------------------
# CDF-like functions
# ---------------------------------------------------------------------------
class TestCDFCodegen:
    def test_wrapper_calls_distribution_function(self):
        def builder(m):
            m.b = Exponential(beta=1.0, shape=(3,))
            m.c = Exponential.cdf(x=np.array([0.5, 1.0, 2.0]), beta=m.b)
            m.s = Exponential.ccdf(x=np.array([0.5, 1.0, 2.0]), beta=m.b)
            m.y = Normal(mu=m.c + m.s, sigma=1.0)

        code = StanProgram(_build(builder)).code
        assert "out[i] = exponential_cdf(arg_x[i] | arg_beta[i]);" in code
        # Stan has no `_ccdf` functions
        assert "out[i] = exp(exponential_lccdf(arg_x[i] | arg_beta[i]));" in code
        assert "c = exponential_cdf_custom(c__x, b);" in code

    def test_vector_x_scalar_parameters(self):
        def builder(m):
            m.b = Exponential(beta=1.0)
            m.x = Exponential(beta=1.0, shape=(3,))
            m.c = Exponential.log_cdf(x=m.x, beta=m.b)
            m.y = Normal(mu=m.c, sigma=1.0)

        code = StanProgram(_build(builder)).code
        assert "vector exponential_lcdf_custom(vector arg_x, real arg_beta)" in code
        assert "exponential_lcdf(arg_x[i] | arg_beta)" in code

    def test_multivariate_cdf_not_available(self):
        def builder(m):
            m.theta = Dirichlet(alpha=1.0, shape=(3,))
            m.c = Dirichlet.cdf(x=np.full(3, 1 / 3), alpha=m.theta)
            m.y = Normal(mu=m.c, sigma=1.0)

        with pytest.raises(NotImplementedError):
            StanProgram(_build(builder)).code  # pylint: disable=expression-not-assigned


# ---------------------------------------------------------------------------
# Stan model wrapper (no compilation)
# ---------------------------------------------------------------------------
@pytest.fixture
def uncompiled_stan_model(monkeypatch, tmp_path):
    """Builds StanModel instances without compiling them."""
    monkeypatch.setattr(CmdStanModel, "__init__", lambda self, **kwargs: None)

    def factory(model):
        return StanModel(model, output_dir=str(tmp_path))

    return factory


class TestStanModelWrapper:
    def test_default_options_are_not_modified(self, uncompiled_stan_model):
        before = copy.deepcopy(DEFAULT_STANC_OPTIONS)
        uncompiled_stan_model(SimpleModel())
        uncompiled_stan_model(SimpleModel())
        assert DEFAULT_STANC_OPTIONS == before

    def test_unchanged_program_is_not_rewritten(self, uncompiled_stan_model):
        stan_model = uncompiled_stan_model(SimpleModel())
        path = stan_model.stan_program_path
        os.utime(path, (0, 0))
        uncompiled_stan_model(SimpleModel())
        assert os.path.getmtime(path) == 0
        uncompiled_stan_model(HierarchicalModel())
        assert os.path.getmtime(path) > 0

    def test_only_the_program_is_written(self, uncompiled_stan_model):
        stan_model = uncompiled_stan_model(SimpleModel())
        assert os.listdir(stan_model.output_dir) == ["model.stan"]

    def test_temporary_output_dir_outlives_model(self, monkeypatch):
        """Sampling results are read lazily from the output directory, so it must
        not be removed when the StanModel is garbage collected."""
        monkeypatch.setattr(CmdStanModel, "__init__", lambda self, **kwargs: None)
        stan_model = StanModel(SimpleModel())
        output_dir = stan_model.output_dir
        del stan_model
        gc.collect()
        assert os.path.isfile(os.path.join(output_dir, "model.stan"))
        shutil.rmtree(output_dir)

    def test_seed_only_passed_to_functions_that_take_it(self, uncompiled_stan_model):
        stan_model = uncompiled_stan_model(SimpleModel())
        received = {}

        def log_prob(
            self, params, data=None, *, jacobian=True
        ):  # pylint: disable=W0613
            received.update(params=params, jacobian=jacobian)

        def sample(self, data=None, seed=None):  # pylint: disable=W0613
            received.update(seed=seed)

        data = {"y": np.zeros(5)}
        with pytest.warns(UserWarning):
            _update_cmdstanpy_func(log_prob, warn=True)(
                stan_model, params={}, data=data
            )
        assert "seed" not in received
        _update_cmdstanpy_func(sample)(stan_model, data=data)
        assert isinstance(received["seed"], int)

    def test_prior_inits_use_stan_names_and_shapes(self, uncompiled_stan_model):
        def builder(m):
            m.mu = Normal(mu=0.0, sigma=1.0, shape=(3, 1))
            m.sigma = HalfNormal(sigma=1.0)
            m.x = Normal(mu=m.mu, sigma=m.sigma, shape=(3, 2))
            m.lt = ExpDirichlet(alpha=1.0, shape=(4,))
            m.y = Normal(mu=m.x, sigma=1.0)
            m.counts = MultinomialLogTheta(log_theta=m.lt, N=10)

        inits = uncompiled_stan_model(
            _build(builder)
        )._get_sample_init(  # pylint: disable=W0212
            chains=2, seed=0
        )
        assert len(inits) == 2
        assert {k: np.shape(v) for k, v in inits[0].items()} == {
            "mu": (3,),
            "sigma": (),
            "x_raw": (3, 2),
            "lt_raw": (3,),
        }


def test_pssm_functions_do_not_print():
    path = os.path.join(stan.STAN_INCLUDE_PATHS[0], "pssm.stanfunctions")
    with open(path, encoding="utf-8") as f:
        assert "print(" not in f.read()
