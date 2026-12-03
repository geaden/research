import numpy as np
import pytest

from common.algorithmx.fw import BaseFrankWolfe
from common.objectives import Objective
from common.oracles.lmo import LMO
from ..algorithms import (
    ProposedMixedInexactFW,
    AdaptiveMixedInexactFW,
    ClassicalMixedInexactFW,
)
from ..objectives import NonconvexCubicObjective, QuantumProcessTomographyObjective
from ..oracles import MixedInexactOracle, MixedInexactObjectiveWrapper
from ..stopping_rules import InexactDualGapStoppingRule

_ALPHA = 0.02
_DELTA = 1e-3
_TOL = 1e-2
_MAX_ITER = 150


@pytest.fixture()
def inexact_objective(objective: Objective) -> MixedInexactObjectiveWrapper:
    oracle = MixedInexactOracle(
        obj=objective,
        alpha=_ALPHA,
        delta=_DELTA,
        rng=np.random.default_rng(2026),
    )
    return MixedInexactObjectiveWrapper(objective, oracle)


@pytest.fixture()
def stopping_rule() -> InexactDualGapStoppingRule:
    return InexactDualGapStoppingRule(tol=_TOL, alpha=_ALPHA, delta=_DELTA)


def test_inheritance(
    inexact_objective: MixedInexactObjectiveWrapper,
    lmo: LMO,
    smoothness: tuple[float, float],
    stopping_rule: InexactDualGapStoppingRule,
):
    """Both algorithms should inherit from BaseFrankWolfe."""
    L0, L1 = smoothness
    prop = ProposedMixedInexactFW(
        obj=inexact_objective, lmo=lmo, L0=L0, L1=L1, stopping_rule=stopping_rule
    )
    classical = ClassicalMixedInexactFW(
        obj=inexact_objective, lmo=lmo, alpha=_ALPHA, delta=_DELTA
    )
    assert isinstance(prop, BaseFrankWolfe)
    assert isinstance(classical, BaseFrankWolfe)


def test_proposed_monotonic_descent(
    inexact_objective: MixedInexactObjectiveWrapper,
    lmo: LMO,
    smoothness: tuple[float, float],
    stopping_rule: InexactDualGapStoppingRule,
    objective: Objective,
    x0: np.ndarray,
):
    """Proposed algorithm should monotonically decrease f(x_k) with steps in [0, 1]."""
    L0, L1 = smoothness
    alg = ProposedMixedInexactFW(
        obj=inexact_objective,
        lmo=lmo,
        L0=L0,
        L1=L1,
        stopping_rule=stopping_rule,
        max_iter=_MAX_ITER,
        stop_on_rule=False,
    )
    result = alg.run(x0)
    assert result is not None
    values = np.array([float(objective(x)) for x in alg.history])
    assert np.all(np.diff(values) <= 1e-12)
    assert all(0.0 <= h <= 1.0 for h in alg.step_history)


def test_proposed_stops_on_rule(
    inexact_objective: MixedInexactObjectiveWrapper,
    lmo: LMO,
    smoothness: tuple[float, float],
    stopping_rule: InexactDualGapStoppingRule,
    objective: Objective,
    x0: np.ndarray,
    f_star: float,
):
    """Proposed algorithm should stop when stop_on_rule=True and G̃(x_k) <= tol."""
    L0, L1 = smoothness
    alg = ProposedMixedInexactFW(
        obj=inexact_objective,
        lmo=lmo,
        L0=L0,
        L1=L1,
        stopping_rule=stopping_rule,
        max_iter=_MAX_ITER,
        stop_on_rule=True,
    )
    result = alg.run(x0)
    assert alg.stopped_at is not None
    assert len(alg.history) == alg.stopped_at + 1
    assert alg.gap_history[-1]["tilde_G"] <= _TOL
    eps_k = alg.gap_history[-1]["noise_bound"]
    assert float(objective(result.x_opt)) - f_star <= _TOL + 2.0 * eps_k * 2.0


def test_nonconvex_descent_and_gap(lmo: LMO):
    """Proposed algorithm should monotonically decrease a non-convex (L0, L1)-smooth function."""
    obj = NonconvexCubicObjective(dim=10, L0=0.8, L1=1.5, neg_curv=1.2, seed=42)
    oracle = MixedInexactOracle(
        obj=obj, alpha=0.01, delta=5e-4, rng=np.random.default_rng(7)
    )
    rule = InexactDualGapStoppingRule(tol=0.0, alpha=0.01, delta=5e-4)
    alg = ProposedMixedInexactFW(
        obj=MixedInexactObjectiveWrapper(obj, oracle),
        lmo=lmo,
        L0=obj.L0,
        L1=obj.L1,
        stopping_rule=rule,
        max_iter=100,
        stop_on_rule=False,
    )
    x0 = np.ones(10) / np.sqrt(10) * 0.8
    alg.run(x0)
    values = np.array([float(obj(x)) for x in alg.history])
    assert np.all(np.diff(values) <= 1e-12)
    assert values[-1] < values[0]


def test_qpt_adaptive_descent(
    inexact_objective: MixedInexactObjectiveWrapper,
    lmo: LMO,
    smoothness: tuple[float, float],
    stopping_rule: InexactDualGapStoppingRule,
    objective: Objective,
    x0: np.ndarray,
):
    """Adaptive algorithm should inherit BaseFrankWolfe and descend monotonically on QPT."""
    L0, L1 = smoothness
    adapt = AdaptiveMixedInexactFW(
        obj=inexact_objective,
        lmo=lmo,
        L0=L0,
        L1=L1,
        stopping_rule=stopping_rule,
        max_iter=60,
        stop_on_rule=False,
    )
    assert isinstance(adapt, BaseFrankWolfe)
    adapt.run(x0)
    vals_conv = np.array([float(objective(x)) for x in adapt.history])
    assert np.all(np.diff(vals_conv) <= 1e-12)

    qpt = QuantumProcessTomographyObjective(n_qubits=1, lam=0.05, noise_std=0.01, seed=7)
    qpt_lmo = LMO if False else type(lmo)(radius=1.5)
    qpt_l0, qpt_l1 = qpt.smoothness_upper_bound(1.5)
    qpt_oracle = MixedInexactOracle(
        obj=qpt, alpha=0.01, delta=5e-4, rng=np.random.default_rng(11)
    )
    qpt_rule = InexactDualGapStoppingRule(tol=0.0, alpha=0.01, delta=5e-4)
    qpt_alg = AdaptiveMixedInexactFW(
        obj=MixedInexactObjectiveWrapper(qpt, qpt_oracle),
        lmo=qpt_lmo,
        L0=qpt_l0,
        L1=qpt_l1,
        stopping_rule=qpt_rule,
        max_iter=50,
        stop_on_rule=False,
    )
    x0_qpt = np.ones(qpt.dim) / np.sqrt(qpt.dim)
    qpt_alg.run(x0_qpt)
    qpt_vals = np.array([float(qpt(x)) for x in qpt_alg.history])
    assert np.all(np.diff(qpt_vals) <= 1e-12)
    assert qpt_vals[-1] < qpt_vals[0]
