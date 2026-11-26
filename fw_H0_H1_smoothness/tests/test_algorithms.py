import numpy as np
import pytest

from common.objectives import Objective
from common.oracles.lmo import LMO
from ..algorithms import (
    GapDenominatorH0H1FW,
    GapClippedH0H1FW,
    L0L1FW,
    ClassicalH0H1FW,
    AdaptiveH0H1FW,
)
from ..objectives import QuarticH0H1Problem, QuasarH0H1Problem
from ..stopping_rules import DualGapStoppingRule, GapClippedStoppingRule


_TOL = 1e-3
_MAX_ITER = 200


@pytest.fixture()
def gap_rule() -> DualGapStoppingRule:
    return DualGapStoppingRule(tol=_TOL, f_low=None)


@pytest.fixture()
def gap_denom_fw(
    objective: Objective,
    lmo: LMO,
    smoothness: tuple[float, float],
    gap_rule: DualGapStoppingRule,
) -> GapDenominatorH0H1FW:
    H0, H1 = smoothness
    return GapDenominatorH0H1FW(
        obj=objective,
        lmo=lmo,
        H0=H0,
        H1=H1,
        stopping_rule=gap_rule,
        max_iter=_MAX_ITER,
    )


def _values(objective: Objective, history: list[np.ndarray]) -> np.ndarray:
    return np.array([float(objective(x)) for x in history])


def test_gap_denom_fw_stops_on_rule(
    gap_denom_fw: GapDenominatorH0H1FW,
    objective: Objective,
    x0: np.ndarray,
    f_star: float,
):
    """It should stop once G(x^k) = |<grad, d^k>| <= tol without any f* estimate."""
    result = gap_denom_fw.run(x0)

    assert result
    k = gap_denom_fw.stopped_at
    assert k is not None
    assert len(gap_denom_fw.history) == k + 1
    assert len(gap_denom_fw.gap_history) == k + 1
    assert len(gap_denom_fw.step_history) == k
    assert gap_denom_fw.gap_history[-1]["G"] <= _TOL
    assert all(g["G"] > _TOL for g in gap_denom_fw.gap_history[:-1])
    np.testing.assert_allclose(result.x_opt, gap_denom_fw.history[-1])
    assert float(objective(result.x_opt)) - f_star <= _TOL + 1e-9
    assert gap_denom_fw.metrics["iterations"] == k
    assert gap_denom_fw.T1 + gap_denom_fw.T2 + gap_denom_fw.T3 == k


def test_gap_denom_fw_monotonic_descent(
    gap_denom_fw: GapDenominatorH0H1FW,
    objective: Objective,
    x0: np.ndarray,
):
    """It should monotonically decrease the objective with steps in [0, 1]."""
    gap_denom_fw.run(x0)

    values = _values(objective, gap_denom_fw.history)
    assert np.all(np.diff(values) <= 1e-12)
    assert all(0.0 <= h <= 1.0 for h in gap_denom_fw.step_history)


def test_gap_denom_fw_continues_after_rule(
    objective: Objective,
    lmo: LMO,
    smoothness: tuple[float, float],
    gap_rule: DualGapStoppingRule,
    x0: np.ndarray,
    f_star: float,
):
    """It should keep iterating when stop_on_rule is False."""
    H0, H1 = smoothness
    algorithm = GapDenominatorH0H1FW(
        obj=objective,
        lmo=lmo,
        H0=H0,
        H1=H1,
        stopping_rule=gap_rule,
        max_iter=_MAX_ITER,
        stop_on_rule=False,
    )

    algorithm.run(x0)

    assert len(algorithm.history) == _MAX_ITER + 1
    assert algorithm.stopped_at is not None
    assert algorithm.stopped_at < _MAX_ITER
    assert float(objective(algorithm.history[-1])) - f_star < 1e-6


def test_gap_denom_fw_with_lower_bound(
    objective: Objective,
    lmo: LMO,
    smoothness: tuple[float, float],
    x0: np.ndarray,
    f_star: float,
):
    """It should support lower bound f_low <= f* both in numerator and denominator."""
    H0, H1 = smoothness
    rule = GapClippedStoppingRule(tol=_TOL, f_low=0.0)
    alg_clipped = GapClippedH0H1FW(
        obj=objective,
        lmo=lmo,
        H0=H0,
        H1=H1,
        stopping_rule=rule,
        max_iter=_MAX_ITER,
        use_phi_in_denom=False,
    )
    res1 = alg_clipped.run(x0)
    assert alg_clipped.stopped_at is not None
    assert float(objective(res1.x_opt)) - f_star <= _TOL + 1e-9

    alg_phi_denom = GapDenominatorH0H1FW(
        obj=objective,
        lmo=lmo,
        H0=H0,
        H1=H1,
        stopping_rule=rule,
        max_iter=_MAX_ITER,
        use_phi_in_denom=True,
    )
    res2 = alg_phi_denom.run(x0)
    assert alg_phi_denom.stopped_at is not None
    assert float(objective(res2.x_opt)) - f_star <= _TOL + 1e-9


def test_l0l1_fw_baseline(
    objective: Objective,
    lmo: LMO,
    smoothness: tuple[float, float],
    gap_rule: DualGapStoppingRule,
    x0: np.ndarray,
    f_star: float,
):
    """It should run the (L0, L1)-FW baseline with ||grad|| in the denominator."""
    L0, L1 = smoothness
    algorithm = L0L1FW(
        obj=objective,
        lmo=lmo,
        L0=L0,
        L1=L1,
        stopping_rule=gap_rule,
        max_iter=_MAX_ITER,
    )

    result = algorithm.run(x0)

    assert algorithm.stopped_at is not None
    assert float(objective(result.x_opt)) - f_star <= _TOL + 1e-9
    assert algorithm.T1 + algorithm.T2 + algorithm.T3 == algorithm.stopped_at


def test_classical_fw_with_and_without_rule(
    objective: Objective,
    lmo: LMO,
    gap_rule: DualGapStoppingRule,
    x0: np.ndarray,
):
    """It should run classical FW and optionally record when the rule fires."""
    alg_with = ClassicalH0H1FW(
        obj=objective, lmo=lmo, max_iter=30, stopping_rule=gap_rule
    )
    alg_with.run(x0)
    assert len(alg_with.history) == 31
    assert alg_with.stopped_at is not None
    assert alg_with.metrics["iterations"] == 30

    alg_without = ClassicalH0H1FW(obj=objective, lmo=lmo, max_iter=10)
    alg_without.run(x0)
    assert alg_without.stopped_at is None
    assert len(alg_without.gap_history) == 10


def test_adaptive_fw_convergence(
    objective: Objective,
    lmo: LMO,
    gap_rule: DualGapStoppingRule,
    x0: np.ndarray,
):
    """It should adapt H0, H1 via backtracking and decrease f."""
    algorithm = AdaptiveH0H1FW(
        obj=objective,
        lmo=lmo,
        H0=1e-6,
        H1=1e-6,
        stopping_rule=gap_rule,
        max_iter=100,
    )

    result = algorithm.run(x0)

    assert result
    values = _values(objective, algorithm.history)
    assert np.all(np.diff(values) <= 1e-12)
    assert values[-1] < values[0]
    assert algorithm.stopped_at is not None
    assert algorithm.metrics["iterations"] == algorithm.stopped_at


def test_quartic_h0_h1_objective():
    """It should evaluate value, gradient, and optimal point of QuarticH0H1Problem."""
    prob = QuarticH0H1Problem(dim=8, H0=0.5, H1=3.0, shift_scale=1.0, seed=7)
    x_opt = prob.x_optimal
    assert prob(x_opt) == pytest.approx(0.0)
    np.testing.assert_allclose(prob.grad(x_opt), np.zeros(8), atol=1e-12)
    x = np.zeros(8)
    assert prob(x) > 0.0
    assert np.linalg.norm(prob.grad(x)) > 0.0


def test_quasar_h0_h1_objective_and_fw(lmo: LMO):
    """It should optimize the non-convex quasar-convex objective with gamma in (0, 1]."""
    prob = QuasarH0H1Problem(
        dim=10, H0=0.2, H1=4.0, alpha=0.04, omega=3.0, shift_scale=0.5, seed=11
    )
    x_opt = prob.x_optimal
    assert prob(x_opt) == pytest.approx(0.0)
    np.testing.assert_allclose(prob.grad(x_opt), np.zeros(10), atol=1e-12)

    rule = DualGapStoppingRule(tol=1e-3, f_low=None)
    alg = GapDenominatorH0H1FW(
        obj=prob,
        lmo=lmo,
        H0=prob.H0 + 4.0 * prob.alpha * (prob.omega ** 2),
        H1=prob.H1,
        stopping_rule=rule,
        gamma=0.5,
        max_iter=150,
    )
    res = alg.run(np.zeros(10))
    assert alg.stopped_at is not None
    assert float(prob(res.x_opt)) <= 1e-3 / 0.5

