# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for scistanpy Model class."""

# pylint: disable=missing-function-docstring, missing-class-docstring

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from cmdstanpy import CmdStanModel
from scipy import optimize, stats

from scistanpy import operations as ops
from scistanpy.model.components.constants import Constant
from scistanpy.model.components.parameters import (
    Dirichlet,
    ExpDirichlet,
    HalfNormal,
    Multinomial,
    MultinomialLogTheta,
    Normal,
    Poisson,
)
from scistanpy.model.model import Model
from scistanpy.plotting.prior_predictive import PriorPredictiveCheck


# ---------------------------------------------------------------------------
# Helper: minimal model subclasses
# ---------------------------------------------------------------------------
class SimpleModel(Model):
    def __init__(self):
        super().__init__()
        self.mu = Normal(mu=0.0, sigma=1.0)
        self.y = Normal(mu=self.mu, sigma=1.0, shape=(5,))


class TwoObservableModel(Model):
    def __init__(self):
        super().__init__()
        self.mu = Normal(mu=0.0, sigma=1.0)
        self.sigma = HalfNormal(sigma=1.0)
        self.y1 = Normal(mu=self.mu, sigma=self.sigma, shape=(3,))
        self.y2 = Normal(mu=0.0, sigma=self.sigma, shape=(4,))


class TransformedModel(Model):
    def __init__(self):
        super().__init__()
        self.a = Normal(mu=0.0, sigma=1.0)
        self.b = Normal(mu=0.0, sigma=1.0)
        self.ab = self.a + self.b
        self.y = Normal(mu=self.ab, sigma=1.0)


class ConstantModel(Model):
    def __init__(self):
        super().__init__()
        self.offset = Constant(5.0)
        self.mu = Normal(mu=0.0, sigma=1.0)
        self.y = Normal(mu=self.mu + self.offset, sigma=1.0)


class DiscreteModel(Model):
    def __init__(self):
        super().__init__()
        self.rate = HalfNormal(sigma=5.0)
        self.counts = Poisson(lambda_=self.rate, shape=(10,))


class TwoParamModel(Model):
    def __init__(self):
        super().__init__()
        self.mu = Normal(mu=0.0, sigma=1.0)
        self.sigma = HalfNormal(sigma=1.0)
        self.y = Normal(mu=self.mu, sigma=self.sigma, shape=(20,))


# ---------------------------------------------------------------------------
# Model construction / __init_subclass__
# ---------------------------------------------------------------------------
class TestModelConstruction:
    """Test model auto-discovery of components."""

    def test_simple_model_construction(self):
        m = SimpleModel()
        assert "mu" in m
        assert "y" in m

    def test_parameters_property(self):
        m = SimpleModel()
        params = m.parameters
        names = [p.model_varname for p in params]
        assert "mu" in names

    def test_observables_property(self):
        m = SimpleModel()
        obs = m.observables
        names = [p.model_varname for p in obs]
        assert "y" in names

    def test_constants_property(self):
        m = ConstantModel()
        consts = m.constants
        names = [c.model_varname for c in consts]
        assert "offset" in names

    def test_transformed_parameters_property(self):
        m = TransformedModel()
        tps = m.transformed_parameters
        names = [tp.model_varname for tp in tps]
        assert "ab" in names

    def test_hyperparameters_property(self):
        m = SimpleModel()
        hypers = m.hyperparameters
        # mu has only constant parents -> hyperparameter
        names = [p.model_varname for p in hypers]
        assert "mu" in names

    def test_two_observable_model(self):
        m = TwoObservableModel()
        obs = m.observables
        names = [p.model_varname for p in obs]
        assert "y1" in names and "y2" in names


# ---------------------------------------------------------------------------
# Forbidden names
# ---------------------------------------------------------------------------
class TestForbiddenNames:
    """Test that forbidden attribute names raise errors at model construction."""

    def test_double_underscore_forbidden(self):
        with pytest.raises(ValueError, match="__"):

            class BadModel(Model):
                def __init__(self):
                    super().__init__()
                    self.my__param = Normal(mu=0.0, sigma=1.0)

            BadModel()

    def test_leading_underscore_forbidden(self):
        with pytest.raises(ValueError, match="_"):

            class BadModel(Model):
                def __init__(self):
                    super().__init__()
                    self._hidden = Normal(mu=0.0, sigma=1.0)

            BadModel()

    def test_ppc_suffix_forbidden(self):
        # The suffix is used to route posterior predictive draws in results
        class BadModel(Model):
            def __init__(self):
                super().__init__()
                self.mu_ppc = Normal(mu=0.0, sigma=1.0)
                self.y = Normal(mu=self.mu_ppc, sigma=1.0, shape=(3,))

        with pytest.raises(ValueError, match="_ppc"):
            BadModel()

    def test_raw_name_clash_forbidden(self):
        class BadModel(Model):
            def __init__(self):
                super().__init__()
                self.x_raw = Normal(mu=0.0, sigma=1.0)
                self.x = Normal(mu=self.x_raw, sigma=1.0, shape=(3,), noncentered=True)
                self.y = Normal(mu=self.x, sigma=1.0)

        with pytest.raises(ValueError, match="x_raw"):
            BadModel()

    def test_raw_suffix_allowed_without_clash(self):
        class OkModel(Model):
            def __init__(self):
                super().__init__()
                self.x_raw = Normal(mu=0.0, sigma=1.0)
                self.x = Normal(mu=self.x_raw, sigma=1.0, noncentered=False)
                self.y = Normal(mu=self.x, sigma=1.0)

        assert "x_raw" in OkModel()


# ---------------------------------------------------------------------------
# __contains__ / __getitem__
# ---------------------------------------------------------------------------
class TestModelAccess:
    """Test component access via __contains__ and __getitem__."""

    def test_contains(self):
        m = SimpleModel()
        assert "mu" in m
        assert "y" in m
        assert "nonexistent" not in m

    def test_getitem(self):
        m = SimpleModel()
        mu = m["mu"]
        assert mu.model_varname == "mu"

    def test_getitem_missing_raises(self):
        m = SimpleModel()
        with pytest.raises(KeyError):
            m["nonexistent"]  # pylint: disable=pointless-statement


# ---------------------------------------------------------------------------
# __setattr__ protection
# ---------------------------------------------------------------------------
class TestModelImmutability:
    """Test that model components can't be reassigned after init."""

    def test_reassign_component_raises(self):
        m = SimpleModel()
        with pytest.raises(AttributeError):
            m.mu = Normal(mu=1.0, sigma=2.0)

    def test_new_component_after_init_allowed(self):
        """Adding a new model component after init is allowed (only reassignment is blocked)."""
        m = SimpleModel()
        # __setattr__ only blocks reassignment of existing components
        # pylint: disable=attribute-defined-outside-init
        m.new_param = Normal(mu=0.0, sigma=1.0)  # Should not raise

    def test_non_component_attribute_ok(self):
        """Non-component attributes can be set freely."""
        m = SimpleModel()
        # pylint: disable=attribute-defined-outside-init
        m.some_flag = True  # Should not raise
        assert m.some_flag is True


# ---------------------------------------------------------------------------
# draw()
# ---------------------------------------------------------------------------
class TestModelDraw:
    """Test model-level draw functionality."""

    def test_xarray_with_unnamed_array_constant(self):
        # The unnamed sequence array has a dimension (size 6) that no named
        # component has; it is not part of the xarray and needs no name
        ordinals = np.random.default_rng(0).integers(0, 4, (2, 6))

        class ConvModel(Model):
            def __init__(self):
                super().__init__()
                self.w = Normal(mu=0.0, sigma=1.0, shape=(3, 4))
                self.y = Normal(
                    mu=ops.convolve_sequence(weights=self.w, ordinals=ordinals),
                    sigma=1.0,
                    shape=(2, 4),
                )

        m = ConvModel()

        assert m.get_dimname_map() == {(0, 4): "a", (1, 3): "b", (1, 2): "c"}
        assert dict(m.draw(5, as_xarray=True).sizes) == {"n": 5, "a": 4, "b": 3, "c": 2}
        result = m.map(data={"y": np.zeros((2, 4))}, epochs=5, seed=0, device="cpu")
        posterior = result.get_inference_obj(n=5).inference_obj.posterior
        assert posterior["w"].dims == ("chain", "draw", "b", "a")

    def test_draw_returns_dict(self):
        m = SimpleModel()
        result = m.draw(5)
        assert isinstance(result, dict)

    def test_unnamed_xarray_rejected(self):
        with pytest.raises(ValueError, match="named"):
            SimpleModel().draw(5, named_only=False, as_xarray=True)

    def test_draw_named_only_default(self):
        m = SimpleModel()
        result = m.draw(5, named_only=True)
        # Should contain named components
        assert any(isinstance(k, str) for k in result.keys())

    def test_draw_shape_correct(self):
        m = SimpleModel()
        result = m.draw(10)
        # y has shape (5,), so draws should be (10, 5)
        assert result["y"].shape == (10, 5)

    def test_draw_scalar_param(self):
        m = SimpleModel()
        result = m.draw(10)
        assert result["mu"].shape == (10,)

    def test_draw_reproducible(self):
        m = SimpleModel()
        d1 = m.draw(5, seed=42)
        d2 = m.draw(5, seed=42)
        np.testing.assert_array_equal(d1["mu"], d2["mu"])
        np.testing.assert_array_equal(d1["y"], d2["y"])

    def test_draw_as_xarray(self):
        xr = pytest.importorskip("xarray")
        m = SimpleModel()
        result = m.draw(5, as_xarray=True)
        assert isinstance(result, xr.Dataset)


# ---------------------------------------------------------------------------
# default_data
# ---------------------------------------------------------------------------
class TestDefaultData:
    """Test default_data getter and setter."""

    def test_has_default_data_false_initially(self):
        m = SimpleModel()
        assert m.has_default_data is False

    def test_get_default_data_without_setting_raises(self):
        m = SimpleModel()
        with pytest.raises(ValueError):
            _ = m.default_data

    def test_set_default_data(self):
        m = SimpleModel()
        data = {"y": np.zeros(5)}
        m.default_data = data
        assert m.has_default_data is True
        np.testing.assert_array_equal(m.default_data["y"], np.zeros(5))

    def test_set_default_data_missing_key_raises(self):
        m = SimpleModel()
        with pytest.raises(ValueError, match="missing"):
            m.default_data = {}  # Missing 'y'

    def test_set_default_data_extra_key_raises(self):
        m = SimpleModel()
        with pytest.raises(ValueError, match="extra"):
            m.default_data = {"y": np.zeros(5), "extra": np.zeros(3)}


# ---------------------------------------------------------------------------
# to_pytorch()
# ---------------------------------------------------------------------------
class TestToPyTorch:
    """Test conversion to PyTorchModel."""

    def test_to_pytorch_returns_module(self):

        m = SimpleModel()
        pt = m.to_pytorch(seed=0)
        assert isinstance(pt, torch.nn.Module)

    def test_to_pytorch_has_params(self):
        m = SimpleModel()
        pt = m.to_pytorch(seed=0)
        params = list(pt.parameters())
        assert len(params) > 0


# ---------------------------------------------------------------------------
# map()
# ---------------------------------------------------------------------------
class TestMAP:
    """Test MAP fitting."""

    def test_map_runs(self):
        m = SimpleModel()
        data = {"y": np.random.randn(5)}
        result = m.map(data=data, epochs=50, seed=0)
        assert result is not None

    def test_map_with_default_data(self):
        m = SimpleModel()
        m.default_data = {"y": np.random.randn(5)}
        result = m.map(epochs=50, seed=0)
        assert result is not None

    def test_map_no_data_no_default_raises(self):
        m = SimpleModel()
        with pytest.raises(ValueError):
            m.map(epochs=50)

    def test_map_matches_scipy_optimum(self):
        # The objective is the log posterior without Jacobian terms
        y = np.random.default_rng(0).normal(1.5, 0.5, 20)

        def neg_log_post(theta):
            mu, sigma = theta
            if sigma <= 0:
                return np.inf
            return -(
                stats.norm.logpdf(y, mu, sigma).sum()
                + stats.norm.logpdf(mu, 0, 1)
                + stats.halfnorm.logpdf(sigma, scale=1)
            )

        expected = optimize.minimize(
            neg_log_post,
            [1.0, 1.0],
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 10000},
        )
        result = TwoParamModel().map(
            data={"y": y}, epochs=5000, early_stop=50, lr=0.05, seed=0, device="cpu"
        )
        np.testing.assert_allclose(
            [result.mu.map, result.sigma.map], expected.x, rtol=1e-4
        )
        np.testing.assert_allclose(
            result.losses["-log pdf/pmf"].min(), expected.fun, rtol=1e-5
        )

    @pytest.mark.parametrize("log_simplex", [False, True])
    def test_simplex_map_matches_closed_form(self, log_simplex):
        # Multinomial counts with a Dirichlet prior have a MAP at
        # (c + alpha - 1) / sum(c + alpha - 1). The ExpDirichlet coordinate
        # density subtracts 1 only for its dependent (last) category.
        counts = np.array([[5, 32, 3, 10], [0, 7, 9, 4]])
        alpha = np.array([2.0, 1.5, 1.0, 3.0])
        n = counts.sum(-1, keepdims=True)

        class SimplexModel(Model):
            def __init__(self):
                super().__init__()
                if log_simplex:
                    self.theta = ExpDirichlet(alpha=alpha, shape=(2, 4))
                    self.counts = MultinomialLogTheta(
                        log_theta=self.theta, N=n, shape=(2, 4)
                    )
                else:
                    self.theta = Dirichlet(alpha=alpha, shape=(2, 4))
                    self.counts = Multinomial(theta=self.theta, N=n, shape=(2, 4))

        shifted = counts + alpha - 1.0
        if log_simplex:
            shifted = counts + alpha
            shifted[:, -1] -= 1.0
        expected = shifted / shifted.sum(-1, keepdims=True)

        result = SimplexModel().map(
            data={"counts": counts},
            epochs=5000,
            early_stop=50,
            lr=0.05,
            seed=0,
            device="cpu",
        )
        got = np.exp(result.theta.map) if log_simplex else result.theta.map
        np.testing.assert_allclose(got, expected, atol=1e-5)

    def test_inference_obj_with_dask_and_no_filename(self):
        y = np.random.default_rng(0).normal(1.5, 0.5, 20)
        result = TwoParamModel().map(data={"y": y}, epochs=20, seed=0, device="cpu")
        inference = result.get_inference_obj(n=10, seed=0, use_dask=True)
        assert inference.inference_obj.posterior_predictive.y.shape == (1, 10, 20)
        np.testing.assert_allclose(inference.inference_obj.observed_data.y, y)


# ---------------------------------------------------------------------------
# simulate_map()
# ---------------------------------------------------------------------------
class TestSimulateMAP:
    """Test simulation-based MAP estimation."""

    def test_simulate_map_returns_data_and_result(self):
        m = SimpleModel()
        sim_data, result = m.simulate_map(epochs=50, seed=0)
        assert isinstance(sim_data, dict)
        assert "y" in sim_data
        assert result is not None


# ---------------------------------------------------------------------------
# mcmc() validation
# ---------------------------------------------------------------------------
class TestMCMCValidation:
    """Test mcmc validation without actually running Stan."""

    def test_delay_run_without_output_dir_raises(self):
        m = SimpleModel()
        data = {"y": np.random.randn(5)}
        with pytest.raises(ValueError, match="output"):
            m.mcmc(data=data, delay_run=True)

    def test_delayed_run_saves_model_class(self, monkeypatch, tmp_path):
        """Classes that cannot be imported by name, such as those defined in
        notebooks, are saved with the run."""
        monkeypatch.setattr(CmdStanModel, "__init__", lambda self, **kwargs: None)

        class LocalModel(Model):
            def __init__(self):
                super().__init__(default_data={"y": np.zeros(3)})
                self.mu = Normal(mu=0.0, sigma=1.0)
                self.y = Normal(mu=self.mu, sigma=1.0, shape=(3,))

        LocalModel().mcmc(output_dir=str(tmp_path), delay_run=True)
        with open(tmp_path / "model-delay.pkl", "rb") as f:
            saved = pickle.load(f)
        model = saved["stan_model"].model
        assert set(model.named_model_components_dict) == {"mu", "y"}

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, "model-simulated"),
            ({"model_name": "model"}, "model-simulated"),
            ({"model_name": "custom"}, "custom"),
        ],
    )
    def test_simulate_mcmc_model_name(self, monkeypatch, kwargs, expected):
        received = {}
        monkeypatch.setattr(Model, "mcmc", lambda self, **kw: received.update(kw))
        SimpleModel().simulate_mcmc(**kwargs)
        assert received["model_name"] == expected


# ---------------------------------------------------------------------------
# Derived quantities
# ---------------------------------------------------------------------------
def test_named_component_must_feed_observable():
    """Named components that do not feed an observable are rejected."""

    class DerivedModel(Model):
        def __init__(self):
            super().__init__()
            self.a = HalfNormal(sigma=1.0, shape=(3,))
            self.b = HalfNormal(sigma=1.0, shape=(3,))
            self.ratio = self.a / self.b
            self.y = Normal(mu=self.a + self.b, sigma=1.0)

    with pytest.raises(ValueError, match="ratio"):
        DerivedModel()


# ---------------------------------------------------------------------------
# Prior predictive checks
# ---------------------------------------------------------------------------
def test_prior_predictive_updates_array_constants():
    """Sliders for elements of array constants update those elements."""

    class ArrayModel(Model):
        def __init__(self):
            super().__init__()
            self.y = Normal(mu=np.array([0.0, 1.0, 2.0]), sigma=1.0)

    model = ArrayModel()
    check = object.__new__(PriorPredictiveCheck)
    check.model = model
    check.float_sliders = {
        "y.mu[1]": SimpleNamespace(value=5.0),
        "y.sigma": SimpleNamespace(value=2.0),
    }
    check._update_model()  # pylint: disable=protected-access
    np.testing.assert_array_equal(model["y.mu"].value, [0.0, 5.0, 2.0])
    assert model["y.sigma"].value == 2.0
