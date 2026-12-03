import numpy as np
import pytest

from common.objectives import Objective
from ..objectives import NonconvexCubicObjective, QuantumProcessTomographyObjective
from ..oracles import MixedInexactOracle, MixedInexactObjectiveWrapper
from ..stopping_rules import InexactDualGapStoppingRule

_POINTS = 40


def _points(rng: np.random.Generator, dim: int) -> np.ndarray:
    x = rng.standard_normal(size=(_POINTS, dim))
    return x * rng.uniform(0, 1, size=(_POINTS, 1)) / np.linalg.norm(
        x, axis=1, keepdims=True
    )


@pytest.mark.parametrize(
    "alpha,delta", [(0.0, 0.0), (0.05, 0.0), (0.0, 1e-2), (0.05, 1e-3), (0.4, 0.1)]
)
def test_mixed_inexact_oracle(
    objective: Objective, rng: np.random.Generator, alpha: float, delta: float
):
    """It should satisfy ||ĝ(x) - ∇f(x)|| <= α ||∇f(x)|| + δ."""
    oracle = MixedInexactOracle(
        obj=objective, alpha=alpha, delta=delta, rng=np.random.default_rng(1)
    )
    assert oracle.parameters == {"alpha": alpha, "delta": delta}
    for x in _points(rng, 10):
        g = objective.grad(x)
        error = np.linalg.norm(oracle(x) - g)
        assert error <= alpha * np.linalg.norm(g) + delta + 1e-12


def test_mixed_inexact_oracle_computable_bound(
    objective: Objective, rng: np.random.Generator
):
    """It should satisfy ||ĝ(x) - ∇f(x)|| <= (α ||ĝ(x)|| + δ) / (1 - α)."""
    alpha, delta = 0.25, 1e-2
    oracle = MixedInexactOracle(obj=objective, alpha=alpha, delta=delta, rng=rng)
    for x in _points(rng, 10):
        g_hat = oracle(x)
        error = np.linalg.norm(g_hat - objective.grad(x))
        assert error <= (alpha * np.linalg.norm(g_hat) + delta) / (1.0 - alpha) + 1e-12


@pytest.mark.parametrize("alpha,delta", [(-0.1, 0.0), (1.0, 0.0), (0.1, -1.0)])
def test_mixed_inexact_oracle_invalid_parameters(
    objective: Objective, alpha: float, delta: float
):
    with pytest.raises(AssertionError):
        MixedInexactOracle(obj=objective, alpha=alpha, delta=delta)


def test_mixed_inexact_objective_wrapper(
    objective: Objective, rng: np.random.Generator
):
    oracle = MixedInexactOracle(
        obj=objective, alpha=0.1, delta=1e-2, rng=np.random.default_rng(3)
    )
    wrapper = MixedInexactObjectiveWrapper(objective, oracle)
    x = rng.standard_normal(10)

    assert wrapper(x) == pytest.approx(objective(x))
    np.testing.assert_allclose(wrapper.exact_grad(x), objective.grad(x))
    assert wrapper.oracle_params == {"alpha": 0.1, "delta": 1e-2}


def test_nonconvex_cubic_objective():
    """Gradient of NonconvexCubicObjective should match finite differences."""
    obj = NonconvexCubicObjective(dim=6, L0=1.2, L1=1.8, neg_curv=0.8, seed=7)
    x = np.array([0.2, -0.3, 0.1, 0.4, -0.2, 0.15])
    h = 1e-6
    num_grad = np.array(
        [(float(obj(x + h * e)) - float(obj(x - h * e))) / (2.0 * h) for e in np.eye(6)]
    )
    np.testing.assert_allclose(obj.grad(x), num_grad, rtol=1e-5, atol=1e-7)
    assert obj.L0 >= np.max(np.abs(obj.diag_Q))


def test_qpt_objective_gradient():
    """Gradient of QuantumProcessTomographyObjective should match finite differences."""
    obj = QuantumProcessTomographyObjective(n_qubits=1, lam=0.05, noise_std=0.01, seed=5)
    rng = np.random.default_rng(12)
    x = rng.standard_normal(obj.dim)
    h = 1e-6
    num_grad = np.array(
        [(float(obj(x + h * e)) - float(obj(x - h * e))) / (2.0 * h) for e in np.eye(obj.dim)]
    )
    np.testing.assert_allclose(obj.grad(x), num_grad, rtol=1e-5, atol=1e-7)


def test_inexact_dual_gap_stopping_rule():
    rule = InexactDualGapStoppingRule(tol=0.05, alpha=0.1, delta=0.01)
    g_hat = np.array([1.0, 0.0])
    d = np.array([-0.5, 0.0])
    info = rule.compute_inexact_gap(g_hat, d)
    eps_k = (0.1 * 1.0 + 0.01) / 0.9
    assert info["hat_G"] == pytest.approx(0.5)
    assert info["noise_bound"] == pytest.approx(eps_k)
    assert info["tilde_G"] == pytest.approx(0.5 - 0.5 * eps_k)
    assert not rule.check(g_hat, d)
