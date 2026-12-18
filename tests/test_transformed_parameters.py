# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for scistanpy.model.components.transformations.transformed_parameters module."""

# pylint: disable=missing-function-docstring, invalid-name

import numpy as np
import pytest
import torch
from indexing_cases import SHAPES as INDEX_SHAPES
from indexing_cases import describe, numpy_result, sample_patterns, unsupported_reason
from scipy.special import log_expit, logsumexp  # pylint: disable=no-name-in-module

from scistanpy import operations as ops
from scistanpy.model.components.constants import Constant
from scistanpy.model.components.parameters import Dirichlet, Exponential, Normal
from scistanpy.model.components.transformations.transformed_parameters import (
    AbsParameter,
    AddParameter,
    BinaryExponentialGrowth,
    DivideParameter,
    ExponentialGrowth,
    ExpParameter,
    Log1pExpParameter,
    LogParameter,
    LogSigmoidGrowth,
    LogSigmoidParameter,
    LogSumExpParameter,
    MultiplyParameter,
    NegateParameter,
    NormalizeLogParameter,
    NormalizeParameter,
    PowerParameter,
    SigmoidGrowth,
    SigmoidGrowthInitParametrization,
    SigmoidParameter,
    SubtractParameter,
    SumParameter,
)
from scistanpy.model.model import Model
from scistanpy.model.stan.stan_model import StanProgram
from scistanpy.utils import stable_sigmoid


# ---------------------------------------------------------------------------
# Binary operations (run_np_torch_op)
# ---------------------------------------------------------------------------
class TestBinaryOperations:
    """Test binary transformed parameter operations."""

    def test_add_numpy(self):
        a = np.array([1.0, 2.0])
        b = np.array([3.0, 4.0])
        op = AddParameter(Constant(np.zeros(2)), Constant(np.zeros(2)))
        result = op.run_np_torch_op(dist1=a, dist2=b)
        np.testing.assert_array_equal(result, a + b)

    def test_add_torch(self):
        a = torch.tensor([1.0, 2.0])
        b = torch.tensor([3.0, 4.0])
        op = AddParameter(Constant(np.zeros(2)), Constant(np.zeros(2)))
        result = op.run_np_torch_op(dist1=a, dist2=b)
        assert torch.allclose(result, a + b)

    def test_subtract_numpy(self):
        a = np.array([5.0, 6.0])
        b = np.array([1.0, 2.0])
        op = SubtractParameter(Constant(np.zeros(2)), Constant(np.zeros(2)))
        result = op.run_np_torch_op(dist1=a, dist2=b)
        np.testing.assert_array_equal(result, a - b)

    def test_multiply_numpy(self):
        a = np.array([2.0, 3.0])
        b = np.array([4.0, 5.0])
        op = MultiplyParameter(Constant(np.zeros(2)), Constant(np.zeros(2)))
        result = op.run_np_torch_op(dist1=a, dist2=b)
        np.testing.assert_array_equal(result, a * b)

    def test_divide_numpy(self):
        a = np.array([10.0, 20.0])
        b = np.array([2.0, 4.0])
        op = DivideParameter(Constant(np.zeros(2)), Constant(np.zeros(2)))
        result = op.run_np_torch_op(dist1=a, dist2=b)
        np.testing.assert_array_equal(result, a / b)

    def test_power_numpy(self):
        a = np.array([2.0, 3.0])
        b = np.array([3.0, 2.0])
        op = PowerParameter(Constant(np.zeros(2)), Constant(np.zeros(2)))
        result = op.run_np_torch_op(dist1=a, dist2=b)
        np.testing.assert_array_equal(result, a**b)


# ---------------------------------------------------------------------------
# Unary operations
# ---------------------------------------------------------------------------
class TestUnaryOperations:
    """Test unary transformed parameter operations."""

    def test_negate_numpy(self):
        a = np.array([1.0, -2.0])
        op = NegateParameter(Constant(np.zeros(2)))
        result = op.run_np_torch_op(dist1=a)
        np.testing.assert_array_equal(result, -a)

    def test_abs_numpy(self):
        a = np.array([-3.0, 2.0, -1.0])
        op = AbsParameter(Constant(np.zeros(3)))
        result = op.run_np_torch_op(dist1=a)
        np.testing.assert_array_equal(result, np.abs(a))

    def test_abs_lower_bound(self):
        op = AbsParameter(Constant(np.zeros(2)))
        assert op.LOWER_BOUND == 0.0

    def test_log_numpy(self):
        a = np.array([1.0, 2.0, np.e])
        op = LogParameter(Constant(np.ones(3)))
        result = op.run_np_torch_op(dist1=a)
        np.testing.assert_allclose(result, np.log(a))

    def test_exp_numpy(self):
        a = np.array([0.0, 1.0, 2.0])
        op = ExpParameter(Constant(np.zeros(3)))
        result = op.run_np_torch_op(dist1=a)
        np.testing.assert_allclose(result, np.exp(a))

    def test_exp_lower_bound(self):
        op = ExpParameter(Constant(np.zeros(2)))
        assert op.LOWER_BOUND == 0.0

    def test_log1p_exp_numpy(self):
        a = np.array([0.0, 1.0, -1.0])
        op = Log1pExpParameter(Constant(np.zeros(3)))
        result = op.run_np_torch_op(dist1=a)
        expected = np.logaddexp(0, a)
        np.testing.assert_allclose(result, expected)

    def test_sigmoid_numpy(self):
        a = np.array([0.0, 5.0, -5.0])
        op = SigmoidParameter(Constant(np.zeros(3)))
        result = op.run_np_torch_op(dist1=a)
        assert np.all(result >= 0) and np.all(result <= 1)
        np.testing.assert_allclose(result[0], 0.5, atol=1e-10)

    def test_sigmoid_bounds(self):
        op = SigmoidParameter(Constant(np.zeros(2)))
        assert op.LOWER_BOUND == 0.0
        assert op.UPPER_BOUND == 1.0

    def test_log_sigmoid_numpy(self):
        a = np.array([0.0, 5.0, -5.0])
        op = LogSigmoidParameter(Constant(np.zeros(3)))
        result = op.run_np_torch_op(dist1=a)
        assert np.all(result <= 0)  # log of [0,1] is <= 0

    def test_log_sigmoid_upper_bound(self):
        op = LogSigmoidParameter(Constant(np.zeros(2)))
        assert op.UPPER_BOUND == 0.0

    def test_log1p_exp_torch(self):
        a = torch.tensor([0.0, 1.0, -1.0])
        op = Log1pExpParameter(Constant(np.zeros(3)))
        result = op.run_np_torch_op(dist1=a)
        expected = torch.nn.functional.softplus(a)  # pylint: disable=not-callable
        assert torch.allclose(result, expected)


# ---------------------------------------------------------------------------
# Normalize operations
# ---------------------------------------------------------------------------
class TestNormalize:
    """Test normalize and normalize-log operations."""

    def test_normalize_sums_to_one(self):
        a = np.array([2.0, 3.0, 5.0])
        op = NormalizeParameter(Constant(np.ones(3)))
        result = op.run_np_torch_op(dist1=a)
        np.testing.assert_allclose(result.sum(), 1.0)
        np.testing.assert_allclose(result, a / a.sum())

    def test_normalize_bounds(self):
        op = NormalizeParameter(Constant(np.ones(3)))
        assert op.LOWER_BOUND == 0.0
        assert op.UPPER_BOUND == 1.0

    def test_normalize_log(self):
        """NormalizeLog: x - logsumexp(x), output in log-simplex."""
        a = np.array([1.0, 2.0, 3.0])
        op = NormalizeLogParameter(Constant(np.ones(3)))
        result = op.run_np_torch_op(dist1=a)
        # exp of result should sum to 1
        np.testing.assert_allclose(np.exp(result).sum(), 1.0, atol=1e-10)
        assert np.all(result <= 0)

    def test_normalize_log_upper_bound(self):
        op = NormalizeLogParameter(Constant(np.ones(3)))
        assert op.UPPER_BOUND == 0.0


# ---------------------------------------------------------------------------
# Reduction operations
# ---------------------------------------------------------------------------
class TestReductions:
    """Test reduction operations (Sum, LogSumExp)."""

    def test_sum_reduces_last_dim(self):
        a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        op = SumParameter(Constant(np.ones((2, 3))))
        result = op.run_np_torch_op(dist1=a)
        np.testing.assert_array_equal(result, np.array([6.0, 15.0]))

    def test_sum_shape_reduction(self):
        parent = Constant(np.ones((5, 3)))
        op = SumParameter(parent)
        assert op.shape == (5,)

    def test_logsumexp_reduces_last_dim(self):

        a = np.array([[1.0, 2.0, 3.0]])
        op = LogSumExpParameter(Constant(np.ones((1, 3))))
        result = op.run_np_torch_op(dist1=a)
        expected = logsumexp(a, axis=-1)
        np.testing.assert_allclose(result, expected)

    def test_logsumexp_shape(self):
        parent = Constant(np.ones((4, 5)))
        op = LogSumExpParameter(parent)
        assert op.shape == (4,)

    def test_sum_torch(self):
        a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        op = SumParameter(Constant(np.ones((2, 2))))
        result = op.run_np_torch_op(dist1=a)
        expected = torch.tensor([3.0, 7.0])
        assert torch.allclose(result, expected)


# ---------------------------------------------------------------------------
# Growth models
# ---------------------------------------------------------------------------
class TestGrowthModels:
    """Test growth model transformations."""

    def test_exponential_growth_formula(self):
        """A * exp(r * t) formula."""
        A = Constant(2.0)
        r = Normal(mu=0.0, sigma=1.0)
        t = Constant(np.array([0.0, 1.0, 2.0]))
        eg = ExponentialGrowth(A=A, r=r, t=t)
        # Draw r manually
        r_val = np.array(0.5)
        A_val = np.array(2.0)
        t_val = np.array([0.0, 1.0, 2.0])
        result = eg.run_np_torch_op(A=A_val, r=r_val, t=t_val)
        expected = A_val * np.exp(r_val * t_val)
        np.testing.assert_allclose(result, expected)

    def test_binary_exponential_growth_formula(self):
        """A * exp(r) formula (no time)."""
        A = Constant(3.0)
        r = Normal(mu=0.0, sigma=1.0)
        beg = BinaryExponentialGrowth(A=A, r=r)
        result = beg.run_np_torch_op(A=np.array(3.0), r=np.array(1.0))
        expected = 3.0 * np.exp(1.0)
        np.testing.assert_allclose(result, expected)

    def test_sigmoid_growth_formula(self):
        """A * sigmoid(r * (t - c)) formula."""

        A = Constant(10.0)
        r = Normal(mu=0.0, sigma=1.0)
        c = Normal(mu=0.0, sigma=1.0)
        t = Constant(np.array([0.0, 1.0, 2.0]))
        sg = SigmoidGrowth(A=A, r=r, c=c, t=t)
        A_v, r_v, c_v = np.array(10.0), np.array(0.5), np.array(1.0)
        t_v = np.array([0.0, 1.0, 2.0])
        result = sg.run_np_torch_op(A=A_v, r=r_v, c=c_v, t=t_v)
        expected = A_v * stable_sigmoid(r_v * (t_v - c_v))
        np.testing.assert_allclose(result, expected)

    def test_log_sigmoid_growth_formula(self):
        """log(A) + log_sigmoid(r * (t - c)) formula."""

        log_A = Constant(np.log(10.0))
        r = Normal(mu=0.0, sigma=1.0)
        c = Normal(mu=0.0, sigma=1.0)
        t = Constant(np.array([0.0, 1.0, 2.0]))
        lsg = LogSigmoidGrowth(log_A=log_A, r=r, c=c, t=t)
        log_A_v = np.log(10.0)
        r_v, c_v = np.array(0.5), np.array(1.0)
        t_v = np.array([0.0, 1.0, 2.0])
        result = lsg.run_np_torch_op(log_A=log_A_v, r=r_v, c=c_v, t=t_v)
        expected = log_A_v + log_expit(r_v * (t_v - c_v))
        np.testing.assert_allclose(result, expected)

    @pytest.mark.parametrize(
        "build",
        [
            lambda A: ExponentialGrowth(t=np.arange(3.0), A=A, r=0.5),
            lambda A: BinaryExponentialGrowth(A=A, r=0.5),
            lambda A: SigmoidGrowth(t=np.arange(3.0), A=A, r=0.5, c=1.0),
            lambda A: SigmoidGrowthInitParametrization(
                t=np.arange(3.0), x0=A, r=0.5, c=1.0
            ),
        ],
    )
    @pytest.mark.parametrize(
        "amplitude, nonnegative",
        [
            (lambda: Exponential(beta=1.0), True),
            (lambda: Dirichlet(alpha=1.0, shape=(3,)), True),
            (lambda: 2.0, True),
            (lambda: Normal(mu=0.0, sigma=1.0), False),
            (lambda: -2.0, False),
        ],
    )
    def test_lower_bound_follows_amplitude(self, build, amplitude, nonnegative):
        growth = build(amplitude())
        assert growth.LOWER_BOUND == (0.0 if nonnegative else None)
        assert ("lower=0.0" in growth.stan_bounds) is nonnegative

    def test_signed_amplitude_can_be_drawn(self):
        A = Normal(mu=0.0, sigma=1.0, shape=(4,))
        draws, all_draws = ExponentialGrowth(
            t=np.arange(3.0)[:, None], A=A, r=0.5
        ).draw(10, seed=0)
        assert (draws < 0).any()
        np.testing.assert_allclose(
            draws, all_draws[A][:, None] * np.exp(0.5 * np.arange(3.0)[:, None])
        )

    def test_unknown_argument_rejected(self):
        with pytest.raises(TypeError, match="unexpected argument.*: t"):
            ops.binary_exponential_growth(t=1.0, A=Exponential(beta=1.0), r=0.5)


# ---------------------------------------------------------------------------
# Operator-created transformations via Parameter overloading
# ---------------------------------------------------------------------------
class TestOperatorCreatedTransformations:
    """Test that operator overloading creates correct transformation types."""

    def test_add_creates_add_parameter(self):
        a = Normal(mu=0.0, sigma=1.0)
        b = Normal(mu=0.0, sigma=1.0)
        result = a + b
        assert isinstance(result, AddParameter)

    def test_add_constant_numeric(self):
        a = Normal(mu=0.0, sigma=1.0)
        result = a + 1.0
        assert isinstance(result, AddParameter)

    def test_sub_creates_subtract(self):
        a = Normal(mu=0.0, sigma=1.0)
        result = a - 1.0
        assert isinstance(result, SubtractParameter)

    def test_mul_creates_multiply(self):
        a = Normal(mu=0.0, sigma=1.0)
        result = a * 2.0
        assert isinstance(result, MultiplyParameter)

    def test_div_creates_divide(self):
        a = Normal(mu=0.0, sigma=1.0)
        result = a / 2.0
        assert isinstance(result, DivideParameter)

    def test_pow_creates_power(self):
        a = Normal(mu=0.0, sigma=1.0)
        result = a**2
        assert isinstance(result, PowerParameter)

    def test_neg_creates_negate(self):
        a = Normal(mu=0.0, sigma=1.0)
        result = -a
        assert isinstance(result, NegateParameter)


# ---------------------------------------------------------------------------
# Stan operation strings
# ---------------------------------------------------------------------------
class TestStanOperations:
    """Test Stan code generation for transformations."""

    def test_add_stan_op(self):
        op = AddParameter(Constant(np.zeros(2)), Constant(np.zeros(2)))
        result = op.write_stan_operation(dist1="a", dist2="b")
        assert "+" in result

    def test_subtract_stan_op(self):
        op = SubtractParameter(Constant(np.zeros(2)), Constant(np.zeros(2)))
        result = op.write_stan_operation(dist1="a", dist2="b")
        assert "-" in result

    def test_multiply_stan_op(self):
        op = MultiplyParameter(Constant(np.zeros(2)), Constant(np.zeros(2)))
        result = op.write_stan_operation(dist1="a", dist2="b")
        assert ".*" in result

    def test_divide_stan_op(self):
        op = DivideParameter(Constant(np.zeros(2)), Constant(np.zeros(2)))
        result = op.write_stan_operation(dist1="a", dist2="b")
        assert "./" in result

    def test_power_stan_op(self):
        op = PowerParameter(Constant(np.zeros(2)), Constant(np.zeros(2)))
        result = op.write_stan_operation(dist1="a", dist2="b")
        assert ".^" in result or "^" in result

    def test_exp_stan_op(self):
        op = ExpParameter(Constant(np.zeros(2)))
        result = op.write_stan_operation(dist1="x")
        assert "exp" in result

    def test_log_stan_op(self):
        op = LogParameter(Constant(np.ones(2)))
        result = op.write_stan_operation(dist1="x")
        assert "log" in result

    def test_sigmoid_stan_op(self):
        op = SigmoidParameter(Constant(np.zeros(2)))
        result = op.write_stan_operation(dist1="x")
        assert "inv_logit" in result

    def test_log_sigmoid_stan_op(self):
        op = LogSigmoidParameter(Constant(np.zeros(2)))
        result = op.write_stan_operation(dist1="x")
        assert "log_inv_logit" in result

    def test_normalize_stan_op(self):
        op = NormalizeParameter(Constant(np.ones(3)))
        result = op.write_stan_operation(dist1="x")
        assert "sum" in result

    def test_normalize_log_stan_op(self):
        op = NormalizeLogParameter(Constant(np.ones(3)))
        result = op.write_stan_operation(dist1="x")
        assert "log_sum_exp" in result


# ---------------------------------------------------------------------------
# Torch parametrization pass-through
# ---------------------------------------------------------------------------
class TestTorchParametrization:
    """Test torch_parametrization property on transformed params."""

    def test_add_torch_parametrization(self):
        a = Normal(mu=0.0, sigma=1.0)
        b = Normal(mu=0.0, sigma=1.0)
        tp = a + b
        a.init_pytorch(seed=0)
        b.init_pytorch(seed=1)
        result = tp.torch_parametrization
        expected = a.torch_parametrization + b.torch_parametrization
        assert torch.allclose(result, expected)

    def test_neg_torch_parametrization(self):
        a = Normal(mu=0.0, sigma=1.0)
        tp = -a
        a.init_pytorch(seed=0)
        result = tp.torch_parametrization
        expected = -a.torch_parametrization
        assert torch.allclose(result, expected)

    def test_exp_torch_parametrization(self):
        a = Normal(mu=0.0, sigma=1.0)
        tp = ExpParameter(a)
        a.init_pytorch(seed=0)
        result = tp.torch_parametrization
        expected = torch.exp(a.torch_parametrization)
        assert torch.allclose(result, expected)


# ---------------------------------------------------------------------------
# Draws with scalar parents
# ---------------------------------------------------------------------------
class TestScalarDraws:
    """Operations on scalar parameters can be drawn (NumPy scalars are accepted)."""

    @pytest.mark.parametrize(
        "op, reference",
        [
            (ops.exp, np.exp),
            (ops.abs_, np.abs),
            (ops.sigmoid, lambda x: 1 / (1 + np.exp(-x))),
            (ops.log_sigmoid, log_expit),
            (ops.log1p_exp, lambda x: np.logaddexp(0, x)),
        ],
    )
    def test_unary(self, op, reference):
        x = Normal(mu=0.0, sigma=1.0)
        draws, all_draws = op(x).draw(5, seed=0)
        np.testing.assert_allclose(draws, reference(all_draws[x]))

    def test_growth_with_scalar_parents(self):
        A = Exponential(beta=1.0)
        r = Normal(mu=0.0, sigma=1.0)
        c = Normal(mu=0.0, sigma=1.0)
        draws, all_draws = ops.sigmoid_growth(t=2.0, A=A, r=r, c=c).draw(3, seed=0)
        expected = all_draws[A] / (1 + np.exp(-all_draws[r] * (2.0 - all_draws[c])))
        np.testing.assert_allclose(draws, expected)

    def test_log_sigmoid_is_stable(self):
        x = np.array([-800.0, 0.0, 800.0])
        np.testing.assert_allclose(
            LogSigmoidParameter.run_np_torch_op(LogSigmoidParameter, x), log_expit(x)
        )

    def test_convolution_with_shared_weights(self):
        # Weights with fewer batch dimensions than the sequences
        ordinals = np.array([[0, 1, 2, 3, 1], [3, 2, 1, 0, 0]])
        weights = Normal(mu=0.0, sigma=1.0, shape=(3, 4))
        conv = ops.convolve_sequence(weights=weights, ordinals=ordinals)
        draws, all_draws = conv.draw(4, seed=0)
        assert draws.shape == (4, 2, 3)
        w = all_draws[weights]
        expected = np.array(
            [
                [
                    [w[s, np.arange(3), seq[i : i + 3]].sum() for i in range(3)]
                    for seq in ordinals
                ]
                for s in range(4)
            ]
        )
        np.testing.assert_allclose(draws, expected)


# ---------------------------------------------------------------------------
# Reductions in Stan code
# ---------------------------------------------------------------------------
class TestReductionCodegen:
    """Reductions are always assigned to their own variable."""

    def test_force_name(self):
        assert ops.sum_(Normal(mu=0.0, sigma=1.0, shape=(3, 4))).force_name

    def test_scalar_reduction_is_assigned_directly(self):
        assert ops.sum_(Normal(mu=0.0, sigma=1.0, shape=(4,))).assign_depth == 0

    def test_reduction_depth(self):
        assert ops.sum_(Normal(mu=0.0, sigma=1.0, shape=(2, 3, 4))).assign_depth == 2


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------
class TestIndexParameter:
    """Indexing follows NumPy semantics in every backend."""

    SHAPE = (3, 4, 5)
    VALUE = np.arange(60.0).reshape(SHAPE)

    @pytest.mark.parametrize(
        "index",
        [
            (1,),
            (slice(None), 2),
            (Ellipsis, 0),
            (np.array([2, 0]),),
            (slice(None), np.array([3, 1, 1])),
            (slice(1, 3), slice(1, 3)),
            (slice(1, 100),),  # Out-of-range stops are clamped as in Python
            (slice(0, 3),),  # Stop equal to the dimension size
            (-1, slice(-2, None)),
            (np.int64(2), 1),
            (None, slice(None)),
            (np.array([0, 2]), 1),  # Adjacent advanced indices
            (1, np.array([0, 3]), slice(None)),
            (slice(1, 2),),  # Length-one slice
            (np.array([1]),),  # Length-one array
            (slice(None, None, 2), slice(1, None, 3)),  # Stepped slices
            (slice(None, None, 2), np.array([2, 0])),  # Stepped slice with an array
        ],
    )
    def test_matches_numpy(self, index):
        x = Normal(mu=0.0, sigma=1.0, shape=self.SHAPE)
        indexed = x[index]
        expected = self.VALUE[index]
        assert indexed.shape == expected.shape
        np.testing.assert_array_equal(
            indexed.run_np_torch_op(dist=self.VALUE), expected
        )
        np.testing.assert_array_equal(
            indexed.run_np_torch_op(dist=torch.from_numpy(self.VALUE)).numpy(), expected
        )

    @pytest.mark.parametrize(
        "index, error",
        [
            ((np.array([0, 1]), np.array([1, 2])), NotImplementedError),
            ((np.array([0, 1]), slice(None), 1), NotImplementedError),
            ((np.array([0.5]),), TypeError),
            ((True,), TypeError),
            ((slice(2, 2),), ValueError),
            ((3,), ValueError),
            ((0, 0, 0, 0), IndexError),
            ((slice(None, None, -1),), NotImplementedError),
        ],
    )
    def test_invalid(self, index, error):
        x = Normal(mu=0.0, sigma=1.0, shape=self.SHAPE)
        with pytest.raises(error):
            x[index]  # pylint: disable=pointless-statement

    @pytest.mark.parametrize("shape", INDEX_SHAPES, ids=str)
    def test_all_patterns(self, shape):
        """Every enumerated pattern (see ``indexing_cases``) matches NumPy in both
        backends, or is rejected because NumPy rejects it or it is a documented
        unsupported pattern."""
        value = np.arange(float(np.prod(shape))).reshape(shape)
        tensor = torch.from_numpy(value)
        x = Normal(mu=0.0, sigma=1.0, shape=shape)
        failures = []
        for index in sample_patterns(shape):
            expected = numpy_result(value, index)
            reason = (
                None if expected is None else unsupported_reason(index, shape, expected)
            )
            try:
                indexed = x[index]
            except (IndexError, ValueError, NotImplementedError):
                if expected is not None and reason is None:
                    failures.append(f"{describe(index)} rejected")
                continue
            if expected is None or reason is not None:
                failures.append(f"{describe(index)} accepted ({reason})")
            elif not (
                indexed.shape == expected.shape
                and np.array_equal(indexed.run_np_torch_op(dist=value), expected)
                and np.array_equal(
                    indexed.run_np_torch_op(dist=tensor).numpy(), expected
                )
            ):
                failures.append(f"{describe(index)} differs from NumPy")
        assert not failures, failures[:20]

    @staticmethod
    def _assignment(index, shape=(3, 4)):
        x = Normal(mu=0.0, sigma=1.0, shape=shape)
        x.model_varname = "x"
        indexed = x[index]
        indexed.model_varname = "y"
        return indexed.get_transformation_assignment(("i", "j", "k"))

    @pytest.mark.parametrize(
        "index, shape, expected",
        [
            ((1,), (3, 4), "y = x[2]"),
            ((slice(None), 2), (3, 4), "y = to_vector(x[:, 3])"),
            ((slice(1, 4),), (5,), "y = x[2:4]"),
            ((slice(None), 0), (3, 1), "y = x"),  # Singleton dimensions are not in Stan
            ((1, 2), (3, 4), "y = x[2, 3]"),
        ],
    )
    def test_stan_assignment(self, index, shape, expected):
        assert self._assignment(index, shape) == expected

    def test_stan_assignment_with_rows(self):
        code = self._assignment((Ellipsis, 0), (2, 3, 4))
        assert code.startswith("for (i in 1:2) {")
        assert "y[i] = to_vector(x[i, :, 1]);" in code

    def test_unnamed_parent_uses_stan_name(self):
        class M(Model):
            def __init__(self):
                super().__init__()
                self.x = Normal(mu=0.0, sigma=1.0, shape=(4,))
                self.y = Normal(mu=(self.x * 2.0)[1:3], sigma=1.0)

        code = StanProgram(M()).code
        assert "y__mu = y__mu__dist[2:3];" in code
        assert "y.mu" not in code
