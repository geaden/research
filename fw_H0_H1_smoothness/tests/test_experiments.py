import numpy as np
import pytest

from ..experiments import (
    ExperimentConfig,
    _figure_name,
    _project_l2_ball,
    _smoothness_constants,
    setup_l2ball_problem,
    run_gap_denom,
    run_l0l1,
    run_classical,
)


def test_figure_name():
    """It should name figures as denisov{n}.pgf."""
    assert _figure_name(1) == "denisov1.pgf"
    assert _figure_name(2) == "denisov2.pgf"
    assert _figure_name(3) == "denisov3.pgf"


def test_project_l2_ball():
    """It should project onto the l2-ball."""
    project = _project_l2_ball(2.0)

    np.testing.assert_allclose(project(np.array([0.5, 0.5])), [0.5, 0.5])
    np.testing.assert_allclose(project(np.array([3.0, 4.0])), [1.2, 1.6])


def test_smoothness_constants():
    """It should compute H1 = L1 = max ||a_i|| and H0 = L0 = L = ||A||^2 / (4n)."""
    A = np.array([[3.0, 4.0], [0.0, 1.0]])

    H0, H1, L0, L1, L = _smoothness_constants(A)

    assert H1 == pytest.approx(5.0)
    assert L1 == pytest.approx(5.0)
    assert L == pytest.approx(np.linalg.norm(A, 2) ** 2 / 8)
    assert H0 == pytest.approx(L)
    assert L0 == pytest.approx(L)


def test_run_methods_on_l2ball():
    """It should run gap-denominator (H0, H1)-FW, (L0, L1)-FW, and classical FW on the l2-ball."""
    config = ExperimentConfig(n=20, max_iter=120)
    problem = setup_l2ball_problem(config)

    assert problem.D == pytest.approx(2.0)
    assert np.isfinite(problem.f_star)

    c_gap = run_gap_denom(problem, config.max_iter, "gap")
    c_l0l1 = run_l0l1(problem, config.max_iter, "l0l1")
    c_classical = run_classical(problem, config.max_iter, "classical")

    for curve in (c_gap, c_l0l1, c_classical):
        assert len(curve.residuals) == config.max_iter + 1
        assert min(curve.residuals) >= 0.0
    assert c_gap.residuals[-1] < c_classical.residuals[-1]


def test_run_methods_regularized_interior_optimum():
    """It should run all methods on l2-regularized logistic regression with interior optimum."""
    config = ExperimentConfig(n=20, max_iter=120, reg_mu=0.5)
    problem = setup_l2ball_problem(config, mu=config.reg_mu)

    c_gap = run_gap_denom(problem, config.max_iter, "gap")
    c_classical = run_classical(problem, config.max_iter, "classical")

    assert len(c_gap.residuals) == config.max_iter + 1
    assert c_gap.residuals[-1] < c_classical.residuals[-1]


