import numpy as np
import pytest

from ..experiments import (
    ExperimentConfig,
    _figure_name,
    _project_l2_ball,
    _smoothness_constants,
    setup_convex_problem,
    setup_nonconvex_problem,
    run_proposed,
    run_classical,
)
from ..oracles import MixedInexactOracle


def test_figure_name():
    assert _figure_name(1) == "exp1_convex.pgf"
    assert _figure_name(2) == "exp2_nonconvex.pgf"


def test_project_l2_ball():
    project = _project_l2_ball(2.0)
    np.testing.assert_allclose(project(np.array([0.5, 0.5])), [0.5, 0.5])
    np.testing.assert_allclose(project(np.array([3.0, 4.0])), [1.2, 1.6])


def test_smoothness_constants():
    A = np.array([[3.0, 4.0], [0.0, 1.0]])
    L0, L1, L = _smoothness_constants(A)
    assert L1 == pytest.approx(5.0)
    assert L == pytest.approx(np.linalg.norm(A, 2) ** 2 / 8)
    assert L0 == pytest.approx(L)


def test_convex_experiment_runs():
    config = ExperimentConfig(n=20, max_iter_convex=80)
    problem = setup_convex_problem(config)
    oracle = MixedInexactOracle(
        obj=problem.obj,
        alpha=config.alpha,
        delta=config.delta,
        rng=np.random.default_rng(config.seed),
    )
    c_prop = run_proposed(
        problem.obj,
        problem.lmo,
        problem.x0,
        problem.L0,
        problem.L1,
        oracle,
        config.max_iter_convex,
        "proposed",
        f_star=problem.f_star,
        adaptive=True,
    )
    c_class = run_classical(
        problem.obj,
        problem.lmo,
        problem.x0,
        oracle,
        config.max_iter_convex,
        "classical",
        f_star=problem.f_star,
    )
    assert len(c_prop.residuals) == config.max_iter_convex + 1
    assert len(c_class.residuals) == config.max_iter_convex + 1
    assert c_prop.residuals[-1] < c_class.residuals[-1]


def test_nonconvex_experiment_runs():
    config = ExperimentConfig(qpt_qubits=1, max_iter_nonconvex=60)
    problem = setup_nonconvex_problem(config)
    oracle = MixedInexactOracle(
        obj=problem.obj,
        alpha=config.alpha,
        delta=config.delta,
        rng=np.random.default_rng(config.seed),
    )
    c_prop = run_proposed(
        problem.obj,
        problem.lmo,
        problem.x0,
        problem.L0,
        problem.L1,
        oracle,
        config.max_iter_nonconvex,
        "proposed",
        adaptive=True,
    )
    c_class = run_classical(
        problem.obj,
        problem.lmo,
        problem.x0,
        oracle,
        config.max_iter_nonconvex,
        "classical",
    )
    assert len(c_prop.min_exact_gaps) == config.max_iter_nonconvex
    assert len(c_class.min_exact_gaps) == config.max_iter_nonconvex
    assert c_prop.min_exact_gaps[-1] < c_prop.min_exact_gaps[0]
