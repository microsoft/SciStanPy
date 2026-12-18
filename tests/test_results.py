# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for scistanpy.model.results module (MAP results and HMC diagnostics)."""

# pylint: disable=missing-function-docstring, missing-class-docstring

import math
import os

import arviz as az
import numpy as np
import panel as pn
import pytest
import xarray as xr

from scistanpy.model.components.parameters import HalfNormal, Normal
from scistanpy.model.model import Model
from scistanpy.model.results import base_classes
from scistanpy.model.results.hmc import SampleResults, get_n_samples, sampling_complete
from scistanpy.model.results.map import MAPInferenceRes
from scistanpy.plotting import plotting


@pytest.mark.parametrize("block_bytes", [1, 2**28])
def test_relative_quantiles_match_direct_comparison(monkeypatch, block_bytes):
    """Quantiles counted over blocks of features equal the direct computation."""
    monkeypatch.setattr(plotting, "_QUANTILE_BLOCK_BYTES", block_bytes)
    rng = np.random.default_rng(0)
    reference = rng.normal(size=(200, 3, 4))
    observed = rng.normal(size=(7, 3, 4))
    observed[0, 0, 0] = np.nan
    np.testing.assert_array_equal(
        plotting.calculate_relative_quantiles(reference, observed),
        (reference[None] <= observed[:, None]).mean(axis=1),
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


# ---------------------------------------------------------------------------
# MAP results
# ---------------------------------------------------------------------------
class TestMAPResults:
    """Test MAP result object."""

    def test_map_has_loss_trajectory(self):
        m = SimpleModel()
        data = {"y": np.random.randn(5)}
        result = m.map(data=data, epochs=50, seed=0)
        assert hasattr(result, "losses")
        assert len(result.losses) > 0

    def test_map_has_parameter_attributes(self):
        m = SimpleModel()
        data = {"y": np.random.randn(5)}
        result = m.map(data=data, epochs=50, seed=0)
        assert hasattr(result, "mu")

    def test_map_param_has_map_estimate(self):
        m = SimpleModel()
        data = {"y": np.random.randn(5)}
        result = m.map(data=data, epochs=50, seed=0)
        param = result.mu  # pylint: disable=no-member
        assert param.map is not None

    def test_map_param_draw(self):
        m = SimpleModel()
        data = {"y": np.random.randn(5)}
        result = m.map(data=data, epochs=50, seed=0)
        param = result.mu  # pylint: disable=no-member
        draws = param.draw(10)
        assert draws.shape[0] == 10

    def test_map_draw_all(self):
        m = SimpleModel()
        data = {"y": np.random.randn(5)}
        result = m.map(data=data, epochs=50, seed=0)
        all_draws = result.draw(10)
        assert isinstance(all_draws, dict)
        assert "mu" in all_draws

    def test_deprecated_mle_alias(self):
        m = SimpleModel()
        data = {"y": np.random.randn(5)}
        with pytest.warns(DeprecationWarning, match="Model.map"):
            result = m.mle(data=data, epochs=5, seed=0)
        assert hasattr(result, "mu")
        with pytest.warns(DeprecationWarning, match="Model.simulate_map"):
            sim_data, _ = m.simulate_mle(epochs=5, seed=0)
        assert "y" in sim_data


# ---------------------------------------------------------------------------
# MAP with simulate
# ---------------------------------------------------------------------------
class TestMAPSimulate:
    """Test MAP via simulation."""

    def test_simulate_map_converges_on_simple_model(self):
        """Simulated data from the model should allow recovery."""
        m = SimpleModel()
        sim_data, result = m.simulate_map(epochs=500, seed=42)
        # sim_data contains only observables, not latent parameters
        assert "y" in sim_data
        estimated_mu = result.mu.map.item()  # pylint: disable=no-member
        # Should be a reasonable value (finite)
        assert np.isfinite(estimated_mu)

    def test_simulate_map_returns_sim_data_with_obs(self):
        m = SimpleModel()
        sim_data, _ = m.simulate_map(epochs=50, seed=0)
        assert "y" in sim_data


# ---------------------------------------------------------------------------
# MAP inference object
# ---------------------------------------------------------------------------
class TestMAPInference:
    """Test MAP inference object construction."""

    def test_get_inference_obj(self):
        m = SimpleModel()
        data = {"y": np.random.randn(5)}
        result = m.map(data=data, epochs=100, seed=0)
        inf_obj = result.get_inference_obj(n=50, seed=0)
        assert inf_obj is not None
        assert inf_obj.inference_obj is not None

    def test_inference_obj_has_posterior(self):
        m = SimpleModel()
        data = {"y": np.random.randn(5)}
        result = m.map(data=data, epochs=100, seed=0)
        inf_obj = result.get_inference_obj(n=50, seed=0)
        assert hasattr(inf_obj.inference_obj, "posterior")
        assert "map" in inf_obj.inference_obj.groups()

    def test_legacy_mle_group_requires_opt_in(self, tmp_path):
        m = SimpleModel()
        result = m.map(data={"y": np.random.randn(5)}, epochs=5, seed=0)
        idata = result.get_inference_obj(n=5, seed=0).inference_obj
        idata.add_groups(mle=idata.map)
        del idata.map
        path = str(tmp_path / "legacy.nc")
        idata.to_netcdf(path, engine="h5netcdf")

        with pytest.raises(ValueError, match="legacy_mle_group"):
            MAPInferenceRes.from_disk(path)
        loaded = MAPInferenceRes.from_disk(path, legacy_mle_group=True)
        groups = loaded.inference_obj.groups()
        assert "map" in groups and "mle" not in groups
        np.testing.assert_allclose(loaded.inference_obj.map.mu, result.mu.map)

    @pytest.mark.parametrize("n_observables", [1, 2])
    def test_run_ppc_dashboard(self, n_observables):
        """The dashboard has a variable selector only for several observables."""

        class PPCModel(Model):
            def __init__(self):
                super().__init__()
                self.mu = Normal(mu=0.0, sigma=1.0)
                self.y = Normal(mu=self.mu, sigma=1.0, shape=(5,))
                if n_observables == 2:
                    self.z = Normal(mu=self.mu, sigma=2.0, shape=(3,))

        data = {"y": np.random.randn(5), "z": np.random.randn(3)}
        if n_observables == 1:
            del data["z"]
        result = PPCModel().map(data=data, epochs=5, seed=0)
        dashboard = result.get_inference_obj(n=20, seed=0).run_ppc()
        assert isinstance(dashboard, pn.Column)
        assert isinstance(dashboard[0], pn.WidgetBox) == (n_observables > 1)


# ---------------------------------------------------------------------------
# HMC diagnostics
# ---------------------------------------------------------------------------
def _synthetic_sample_results(n_chains=4, n_draws=500, seed=0):
    """SampleResults with iid energies in all chains but the last, which is a
    random walk (E-BFMI near zero)."""
    rng = np.random.default_rng(seed)
    energy = rng.normal(size=(n_chains, n_draws))
    energy[-1] = np.cumsum(energy[-1]) + 1e4
    energy = energy.astype(np.float32)
    divergent = np.zeros((n_chains, n_draws), dtype=int)
    divergent[0, :3] = 1
    idata = az.from_dict(
        posterior={"mu": rng.normal(size=(n_chains, n_draws))},
        posterior_predictive={"y": rng.normal(size=(n_chains, n_draws, 5))},
        sample_stats={
            "energy__": energy,
            "treedepth__": np.full((n_chains, n_draws), 3),
            "divergent__": divergent,
        },
    )
    idata.attrs["max_depth"] = np.int64(10)
    return SampleResults(inference_obj=idata), energy


class TestHMCDiagnostics:

    def test_ebfmi_matches_arviz(self):
        res, energy = _synthetic_sample_results()
        res.evaluate_chain_stats()
        np.testing.assert_allclose(
            res.inference_obj.chain_diagnostic_stats.ebfmi.values,
            az.bfmi(energy.astype(np.float64)),
            rtol=1e-5,
        )

    def test_chain_tests_flag_only_low_ebfmi_chain(self):
        res, _ = _synthetic_sample_results()
        chain_tests = res.evaluate_chain_stats(ebfmi_thresh=0.2)
        assert chain_tests.low_ebfmi.dims == ("chain",)
        assert chain_tests.low_ebfmi.values.tolist() == [False, False, False, True]

    def test_sample_stats_drop_legacy_ebfmi(self):
        res, _ = _synthetic_sample_results()
        res.inference_obj.add_groups(
            sample_diagnostic_tests=xr.Dataset(
                {"low_ebfmi": res.inference_obj.sample_stats.energy__ < 0.2}
            )
        )
        res.evaluate_sample_stats()
        assert set(res.inference_obj.sample_diagnostic_tests.data_vars) == {
            "max_tree_depth_reached",
            "diverged",
        }

    def test_diagnose_reports_chain_failures(self):
        res, _ = _synthetic_sample_results()
        sample_failures, chain_failures, variable_failures = res.diagnose(silent=True)
        assert set(sample_failures) == {"max_tree_depth_reached", "diverged"}
        assert len(sample_failures["diverged"][0]) == 3
        assert chain_failures["low_ebfmi"][0].tolist() == [3]
        assert set(variable_failures) == {"r_hat", "ess_bulk", "ess_tail"}

    def test_diagnostics_are_not_rounded(self):
        """Thresholds apply to exact values, not values rounded for display."""
        res, _ = _synthetic_sample_results()
        r_hat = res.calculate_diagnostics().mu.sel(metric="r_hat")
        np.testing.assert_allclose(r_hat, az.rhat(res.inference_obj.posterior).mu)


# ---------------------------------------------------------------------------
# Warmup handling for CmdStan CSV output
# ---------------------------------------------------------------------------
class VectorModel(Model):
    def __init__(self):
        super().__init__()
        self.mu = Normal(mu=0.0, sigma=1.0, shape=(5,))
        self.y = Normal(mu=self.mu, sigma=1.0, shape=(5,))


_STAN_COLUMNS = (
    "lp__,accept_stat__,stepsize__,treedepth__,n_leapfrog__,divergent__,energy__,"
    + ",".join(f"mu.{i}" for i in range(1, 6))
    + ","
    + ",".join(f"y_ppc.{i}" for i in range(1, 6))
)


def _write_stan_csv(
    path, *, num_warmup, num_samples, thin, save_warmup, n_rows=None, seed=0
):
    """Write a CmdStan-format sampler CSV. Row `i` has `mu.1 == i` so that draws
    can be traced through conversion. If `n_rows` is given, the file is truncated
    to that many data rows, mimicking an in-progress run."""
    rng = np.random.default_rng(seed)
    n_warmup_rows = math.ceil(num_warmup / thin) if save_warmup else 0
    n_total = n_warmup_rows + math.ceil(num_samples / thin)
    n_rows = n_total if n_rows is None else n_rows

    def row(i):
        vals = [-5.0, 0.9, 0.5, 2, 3, 0, 6.0 + rng.normal(), float(i)]
        vals += rng.normal(size=9).tolist()
        return ",".join(map(str, vals))

    header = f"""# stan_version_major = 2
# stan_version_minor = 36
# stan_version_patch = 0
# model = model_model
# start_datetime = 2026-01-01 00:00:00 UTC
# method = sample (Default)
#   sample
#     num_samples = {num_samples}
#     num_warmup = {num_warmup}
#     save_warmup = {"true" if save_warmup else "false"}
#     thin = {thin}
#     adapt
#       engaged = true (Default)
#     algorithm = hmc (Default)
#       hmc
#         engine = nuts (Default)
#           nuts
#             max_depth = 10 (Default)
#         metric = diag_e (Default)
#         metric_file =  (Default)
#         stepsize = 1 (Default)
#         stepsize_jitter = 0 (Default)
#     num_chains = 1
# id = 1 (Default)
# data
#   file = data.json
# init = 2 (Default)
# random
#   seed = 1
# output
#   file = {path}
#   diagnostic_file =  (Default)
#   refresh = 100 (Default)
#   sig_figs = -1 (Default)
# num_threads = 1 (Default)
# stanc_version = stanc3 v2.36.0
"""
    lines = [header + _STAN_COLUMNS]
    for i in range(n_rows):
        if i == n_warmup_rows:
            lines.append(
                "# Adaptation terminated\n# Step size = 0.5\n"
                "# Diagonal elements of inverse mass matrix:\n# 1, 1, 1, 1, 1"
            )
        lines.append(row(i))
    if n_rows == n_total:
        lines.append(
            "# \n#  Elapsed Time: 0 seconds (Warm-up)\n#                0 seconds "
            "(Sampling)\n#                0 seconds (Total)\n# "
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _write_run(outdir, n_chains=2, **kwargs):
    for chain in range(1, n_chains + 1):
        _write_stan_csv(
            os.path.join(outdir, f"model-20260101000000_{chain}.csv"),
            seed=chain,
            **kwargs,
        )
    return os.path.join(outdir, "model-*.csv")


class TestWarmupHandling:

    @pytest.mark.parametrize(
        "n_rows, expected",
        [(None, 20), (10, 0), (26, 0), (30, 4)],
        ids=["complete", "mid-warmup", "end-of-warmup", "mid-sampling"],
    )
    def test_get_n_samples_excludes_warmup(self, tmp_path, n_rows, expected):
        path = str(tmp_path / "model_1.csv")
        _write_stan_csv(
            path, num_warmup=51, num_samples=40, thin=2, save_warmup=True, n_rows=n_rows
        )
        assert get_n_samples(path) == expected

    def test_get_n_samples_without_saved_warmup(self, tmp_path):
        path = str(tmp_path / "model_1.csv")
        _write_stan_csv(path, num_warmup=51, num_samples=40, thin=2, save_warmup=False)
        assert get_n_samples(path) == 20

    def test_sampling_complete_with_saved_warmup(self, tmp_path):
        _write_run(tmp_path, num_warmup=51, num_samples=40, thin=2, save_warmup=True)
        assert sampling_complete(str(tmp_path), expected_samples=20, expected_chains=2)

    def test_sampling_complete_missing_outdir(self, tmp_path):
        missing = str(tmp_path / "missing")
        with pytest.raises(ValueError, match="does not exist"):
            sampling_complete(missing, expected_samples=20, expected_chains=2)
        assert (
            sampling_complete(
                missing, expected_samples=20, expected_chains=2, allow_missing=True
            )
            is None
        )

    def test_conversion_independent_of_write_buffer(self, tmp_path, monkeypatch):
        """Writing draws one at a time gives the same file as writing in blocks."""
        csvs = _write_run(
            tmp_path, num_warmup=51, num_samples=40, thin=2, save_warmup=True
        )
        blocked = SampleResults(
            model=VectorModel(), results=csvs, output_filename=str(tmp_path / "a.nc")
        ).inference_obj
        monkeypatch.setattr(base_classes, "DEFAULT_WRITE_BUFFER_MIB", 0)
        single = SampleResults(
            model=VectorModel(), results=csvs, output_filename=str(tmp_path / "b.nc")
        ).inference_obj

        assert set(blocked.groups()) == set(single.groups())
        for group in blocked.groups():
            xr.testing.assert_identical(
                getattr(blocked, group).compute(), getattr(single, group).compute()
            )

    def test_conversion_splits_warmup(self, tmp_path):
        csvs = _write_run(
            tmp_path, num_warmup=51, num_samples=40, thin=2, save_warmup=True
        )
        idata = SampleResults(model=VectorModel(), results=csvs).inference_obj

        for group in ("posterior", "posterior_predictive", "sample_stats"):
            assert getattr(idata, group).sizes["draw"] == 20
            assert getattr(idata, f"warmup_{group}").sizes["draw"] == 26

        # Row indices were written into mu[0]; warmup rows come first
        np.testing.assert_array_equal(
            idata.warmup_posterior.mu.values[:, :, 0], np.tile(np.arange(26), (2, 1))
        )
        np.testing.assert_array_equal(
            idata.posterior.mu.values[:, :, 0], np.tile(np.arange(26, 46), (2, 1))
        )
        assert idata.attrs["thin"] == 2
        assert idata.attrs["num_warmup"] == 51

    def test_conversion_without_saved_warmup(self, tmp_path):
        csvs = _write_run(
            tmp_path, num_warmup=51, num_samples=40, thin=2, save_warmup=False
        )
        idata = SampleResults(model=VectorModel(), results=csvs).inference_obj
        assert idata.posterior.sizes["draw"] == 20
        assert not any(g.startswith("warmup_") for g in idata.groups())

    @pytest.mark.parametrize("use_dask", [False, True])
    def test_warmup_survives_save_and_load(self, tmp_path, use_dask):
        csvs = _write_run(
            tmp_path, num_warmup=51, num_samples=40, thin=2, save_warmup=True
        )
        res = SampleResults(model=VectorModel(), results=csvs)
        _, chain_failures, _ = res.diagnose(silent=True)
        assert set(chain_failures) == {"low_ebfmi"}

        saved = str(tmp_path / "saved.nc")
        res.save_netcdf(saved)
        loaded = SampleResults.from_disk(saved, skip_fit=True, use_dask=use_dask)
        idata = loaded.inference_obj

        assert idata.posterior.sizes["draw"] == 20
        assert idata.warmup_posterior.sizes["draw"] == 26
        assert idata.warmup_sample_stats.sizes["draw"] == 26
        assert idata.attrs["thin"] == 2
        xr.testing.assert_equal(
            idata.warmup_posterior.mu.compute(),
            res.inference_obj.warmup_posterior.mu.compute(),
        )
        loaded.diagnose(silent=True)
