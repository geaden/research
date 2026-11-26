r"""Experiments for Frank-Wolfe under (H0, H1)-smoothness on strongly convex sets.

The feasible set is the Euclidean l2-ball (a strongly convex set).

Produced figures (PGF, ``images/`` directory), named ``denisov{n}.pgf``:
    * ``denisov1.pgf`` -- logistic regression on the l2-ball: comparison of the
      proposed (H0, H1)-FW with G_k = |\langle \nabla f(x^k), d^k \rangle| in
      the denominator, (L0, L1)-FW with ||\nabla f(x^k)|| in the denominator,
      and classical FW (step 2/(k+2)), plus step-size warm-up dynamics.
    * ``denisov2.pgf`` -- non-convex \gamma-quasar-convex optimization in
      Regime 1 and local curvature bounds along the trajectory.
    * ``denisov3.pgf`` -- duality gap G_k decay and step-size evolution on the
      non-convex quasar-convex problem.
"""

import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from common.math_utils import non_singular_matrix
from common.objectives import Objective, LogisticRegression
from common.oracles.lmo import LMO, L2BallLMO
from common.plot_utils import preamble, do_show_plot
from common.utils import log

try:
    from .algorithms import (
        GapDenominatorH0H1FW,
        L0L1FW,
        ClassicalH0H1FW,
    )
    from .objectives import QuasarH0H1Problem
except ImportError:
    from algorithms import (
        GapDenominatorH0H1FW,
        L0L1FW,
        ClassicalH0H1FW,
    )
    from objectives import QuasarH0H1Problem


_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
_LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
_FIGSIZE = (13.5, 3.6)
_DPI = 100
_FLOOR = 1e-10


@dataclass
class ExperimentConfig:
    """Configuration of the logistic regression experiments."""

    n: int = 250
    radius: float = 1.0
    max_iter: int = 300
    seed: int = 74


@dataclass
class LogRegProblem:
    """Logistic regression problem on the l2-ball."""

    obj: Objective
    lmo: LMO
    project: Callable[[np.ndarray], np.ndarray]
    x0: np.ndarray
    H0: float
    H1: float
    L0: float
    L1: float
    L: float
    D: float
    f_star: float = field(default=np.nan)


@dataclass
class Curve:
    """Trajectory of a single run."""

    label: str
    residuals: list[float]
    steps: list[float]
    gaps: list[float]
    grad_norms: list[float] = field(default_factory=list)
    T1: int = 0
    T2: int = 0
    T3: int = 0



def _logreg_data(config: ExperimentConfig) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(config.seed)
    A = non_singular_matrix(config.n, 0.75, 1.0, -1.0, 1.0, rng).astype(
        np.float64
    )
    y = rng.choice([-1, 1], size=(config.n,))
    return A, y


def _smoothness_constants(
    A: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Return (H0, H1, L0, L1, L) for logistic regression on the l2-ball."""
    n = A.shape[0]
    row_norms = np.linalg.norm(A, axis=1)
    H1 = float(row_norms.max())
    L1 = float(row_norms.max())
    L = float(np.linalg.norm(A, 2) ** 2 / (4 * n))
    H0 = L
    L0 = L
    return H0, H1, L0, L1, L


def _project_l2_ball(radius: float) -> Callable[[np.ndarray], np.ndarray]:
    def project(x: np.ndarray) -> np.ndarray:
        nrm = np.linalg.norm(x)
        return x if nrm <= radius else x * (radius / nrm)

    return project


def _reference_optimum(
    problem: LogRegProblem, iterations: int = 20_000
) -> float:
    """Compute f* by accelerated projected gradient (FISTA)."""
    x = problem.x0.copy()
    z = x.copy()
    t = 1.0
    step = 1.0 / problem.L
    for _ in range(iterations):
        x_next = problem.project(z - step * problem.obj.grad(z))
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = x_next + (t - 1.0) / t_next * (x_next - x)
        x, t = x_next, t_next
    return float(problem.obj(x))


def setup_l2ball_problem(config: ExperimentConfig) -> LogRegProblem:
    A, y = _logreg_data(config)
    H0, H1, L0, L1, L = _smoothness_constants(A)
    problem = LogRegProblem(
        obj=LogisticRegression(A, y),
        lmo=L2BallLMO(radius=config.radius),
        project=_project_l2_ball(config.radius),
        x0=np.zeros(config.n),
        H0=H0,
        H1=H1,
        L0=L0,
        L1=L1,
        L=L,
        D=2.0 * config.radius,
    )
    problem.f_star = _reference_optimum(problem)
    return problem


def _curve_from(label: str, algorithm, problem: LogRegProblem) -> Curve:
    residuals = [
        max(_FLOOR, float(problem.obj(x)) - problem.f_star)
        for x in algorithm.history
    ]
    gaps = [
        max(_FLOOR, float(info["G"]))
        for info in getattr(algorithm, "gap_history", [])
    ]
    grad_norms = [
        float(info["M"])
        for info in getattr(algorithm, "gap_history", [])
    ]
    return Curve(
        label=label,
        residuals=residuals,
        steps=list(getattr(algorithm, "step_history", [])),
        gaps=gaps,
        grad_norms=grad_norms,
        T1=getattr(algorithm, "T1", 0),
        T2=getattr(algorithm, "T2", 0),
        T3=getattr(algorithm, "T3", 0),
    )


def run_gap_denom(
    problem: LogRegProblem,
    max_iter: int,
    label: str,
    gamma: float = 1.0,
) -> Curve:
    """Run (H0, H1)-FW with G_k = |<grad, d^k>| in the denominator."""
    algorithm = GapDenominatorH0H1FW(
        obj=problem.obj,
        lmo=problem.lmo,
        H0=problem.H0,
        H1=problem.H1,
        stopping_rule=None,
        gamma=gamma,
        max_iter=max_iter,
    )
    algorithm.run(problem.x0)
    return _curve_from(label, algorithm, problem)


def run_l0l1(
    problem: LogRegProblem,
    max_iter: int,
    label: str,
) -> Curve:
    """Run (L0, L1)-FW with ||grad|| in the denominator."""
    algorithm = L0L1FW(
        obj=problem.obj,
        lmo=problem.lmo,
        L0=problem.L0,
        L1=problem.L1,
        stopping_rule=None,
        max_iter=max_iter,
    )
    algorithm.run(problem.x0)
    return _curve_from(label, algorithm, problem)


def run_classical(
    problem: LogRegProblem,
    max_iter: int,
    label: str,
) -> Curve:
    """Run classical Frank-Wolfe with step 2 / (k + 2)."""
    algorithm = ClassicalH0H1FW(
        obj=problem.obj,
        lmo=problem.lmo,
        max_iter=max_iter,
        stopping_rule=None,
    )
    algorithm.run(problem.x0)
    return _curve_from(label, algorithm, problem)


def _style(i: int) -> dict:
    return {
        "color": _COLORS[i % len(_COLORS)],
        "linestyle": _LINESTYLES[i % len(_LINESTYLES)],
        "linewidth": 1.8,
    }


def plot_residuals(ax: plt.Axes, curves: list[Curve], title: str) -> None:
    for i, curve in enumerate(curves):
        ax.plot(
            np.arange(len(curve.residuals)),
            curve.residuals,
            label=curve.label,
            **_style(i),
        )
    ax.set_yscale("log")
    ax.set_xlabel(r"Iteration $k$")
    ax.set_ylabel(r"$f(x^k) - f^*$")
    ax.set_title(title)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax.grid(True, alpha=0.3)




def _figure_name(n: int) -> str:
    return f"denisov{n}.pgf"


def _save(filename: str, interactive: bool, verbose: bool) -> None:
    module_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(module_dir, "images"), exist_ok=True)
    original_dir = os.getcwd()
    try:
        os.chdir(module_dir)
        plt.tight_layout()
        do_show_plot(
            filename=filename,
            show_plot=True,
            interactive=interactive,
            should_draw=not interactive,
        )
        log(f"Saved images/{filename}", verbose=verbose)
    finally:
        os.chdir(original_dir)
    plt.close("all")


def _log_curves(curves: list[Curve], verbose: bool) -> None:
    for curve in curves:
        log(
            f"  {curve.label}: T1={curve.T1}, T2={curve.T2}, T3={curve.T3}, "
            f"final residual {curve.residuals[-1]:.3e}",
            verbose=verbose,
        )


def experiment_methods_and_warmup(
    problem: LogRegProblem,
    config: ExperimentConfig,
    filename: str,
    interactive: bool,
    verbose: bool,
) -> list[Curve]:
    """Experiment 1: comparison of step strategies and warm-up of h_k."""
    log("Experiment 1: comparison of methods and warm-up on l2-ball", verbose=verbose)

    curves = [
        run_gap_denom(
            problem,
            config.max_iter,
            r"$(H_0,H_1)$-FW, $\widehat{H}_k=H_0+H_1 G_k$",
        ),
        run_l0l1(
            problem,
            config.max_iter,
            r"$(L_0,L_1)$-FW, $\widehat{L}_k=L_0+L_1\|\nabla f(x^k)\|$",
        ),
        run_classical(
            problem,
            config.max_iter,
            r"Classical FW, $h_k = \frac{2}{k+2}$",
        ),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=_FIGSIZE, dpi=_DPI)
    plot_residuals(ax1, curves, r"(a) Objective residual $f(x^k) - f^*$")

    # Plot step-size evolution (warm-up of h_k)
    k_max_show = min(120, config.max_iter)
    for idx in (0, 1):
        c = curves[idx]
        ax2.plot(
            np.arange(k_max_show),
            c.steps[:k_max_show],
            label=c.label,
            **_style(idx),
        )
    ax2.set_xlabel(r"Iteration $k$")
    ax2.set_ylabel(r"Step size $h_k$")
    ax2.set_title(r"(b) Step-size warm-up dynamics")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    _save(filename, interactive, verbose)
    _log_curves(curves, verbose)
    return curves


def experiment_quasar_and_regimes(
    problem: LogRegProblem,
    config: ExperimentConfig,
    filename: str,
    interactive: bool,
    verbose: bool,
) -> None:
    """Experiment 2: non-convex quasar-convex objective and local curvature bounds."""
    log("Experiment 2: non-convex quasar-convex objective and local curvature bounds", verbose=verbose)

    dim = 50
    q_obj = QuasarH0H1Problem(
        dim=dim, H0=0.05, H1=12.0, alpha=0.01, omega=3.0, shift_scale=1.0, seed=42
    )
    q_prob = LogRegProblem(
        obj=q_obj,
        lmo=L2BallLMO(radius=1.0),
        project=_project_l2_ball(1.0),
        x0=np.zeros(dim),
        H0=q_obj.H0 + 2.0 * q_obj.alpha * (q_obj.omega ** 2),
        H1=q_obj.H1,
        L0=q_obj.H0 + 2.0 * q_obj.alpha * (q_obj.omega ** 2),
        L1=q_obj.H1,
        L=q_obj.H0 + q_obj.H1,
        D=2.0,
        f_star=float(q_obj(q_obj.x_optimal)),
    )

    quasar_curves = [
        run_gap_denom(
            q_prob,
            200,
            r"$(H_0,H_1)$-FW ($\gamma=1$)",
            gamma=1.0,
        ),
        run_gap_denom(
            q_prob,
            200,
            r"$(H_0,H_1)$-FW ($\gamma=0.5$)",
            gamma=0.5,
        ),
        run_l0l1(
            q_prob,
            200,
            r"$(L_0,L_1)$-FW",
        ),
        run_classical(
            q_prob,
            200,
            r"Classical FW, $h_k = \frac{2}{k+2}$",
        ),
    ]

    c_logreg = run_gap_denom(problem, config.max_iter, "")
    k_show = min(60, len(c_logreg.gaps))
    iters = np.arange(k_show)
    H_gap = [problem.H0 + problem.H1 * c_logreg.gaps[k] for k in range(k_show)]
    H_res = [
        problem.H0 + problem.H1 * c_logreg.residuals[k] for k in range(k_show)
    ]
    L_grad = [
        problem.L0 + problem.L1 * c_logreg.grad_norms[k] for k in range(k_show)
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=_FIGSIZE, dpi=_DPI)
    plot_residuals(
        ax1,
        quasar_curves,
        r"(a) Non-convex $\gamma$-quasar-convex objective",
    )

    ax2.plot(
        iters,
        H_gap,
        label=r"$\widehat{H}_k = H_0 + H_1 G_k$",
        **_style(0),
    )
    ax2.plot(
        iters,
        H_res,
        label=r"$H_0 + H_1 (f(x^k) - f^*)$",
        **_style(1),
    )
    ax2.plot(
        iters,
        L_grad,
        label=r"$\widehat{L}_k = L_0 + L_1 \|\nabla f(x^k)\|$",
        **_style(2),
    )
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Iteration $k$")
    ax2.set_ylabel(r"Curvature bound")
    ax2.set_title(r"(b) Local curvature estimates along trajectory")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    _save(filename, interactive, verbose)
    _log_curves(quasar_curves, verbose)




def experiment_gap_and_quasar_steps(
    problem: LogRegProblem,
    config: ExperimentConfig,
    filename: str,
    interactive: bool,
    verbose: bool,
) -> None:
    """Experiment 3: duality gap decay on logistic regression and residual bound."""
    log("Experiment 3: duality gap decay on logistic regression", verbose=verbose)

    curves = [
        run_gap_denom(
            problem,
            config.max_iter,
            r"$(H_0,H_1)$-FW, $\widehat{H}_k=H_0+H_1 G_k$",
        ),
        run_l0l1(
            problem,
            config.max_iter,
            r"$(L_0,L_1)$-FW, $\widehat{L}_k=L_0+L_1\|\nabla f(x^k)\|$",
        ),
        run_classical(
            problem,
            config.max_iter,
            r"Classical FW, $h_k = \frac{2}{k+2}$",
        ),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=_FIGSIZE, dpi=_DPI)
    for i, c in enumerate(curves):
        ax1.plot(
            np.arange(len(c.gaps)),
            c.gaps,
            label=c.label,
            **_style(i),
        )
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Iteration $k$")
    ax1.set_ylabel(r"Duality gap $G_k$")
    ax1.set_title(r"(a) Duality gap $G_k$ on logistic regression")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    ax2.plot(
        np.arange(len(curves[0].gaps)),
        curves[0].gaps,
        label=r"Duality gap $G_k$",
        **_style(0),
    )
    ax2.plot(
        np.arange(len(curves[0].residuals) - 1),
        curves[0].residuals[:-1],
        label=r"Residual $f(x^k) - f^*$",
        **_style(1),
    )
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Iteration $k$")
    ax2.set_ylabel(r"Value")
    ax2.set_title(r"(b) Upper bound $f(x^k) - f^* \le G_k$ along trajectory")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    _save(filename, interactive, verbose)


def run_experiments(verbose: bool = False, interactive: bool = False):
    """Run all experiments and generate PGF figures."""
    log("=" * 80, verbose=verbose)
    log("Frank-Wolfe under (H0, H1)-smoothness, logistic regression", verbose=verbose)
    log("=" * 80, verbose=verbose)

    if not interactive:
        preamble()
    else:
        try:
            matplotlib.use("TkAgg")
        except Exception:
            log("TkAgg backend not available", verbose=verbose)

    config = ExperimentConfig()
    l2ball = setup_l2ball_problem(config)
    log(
        f"l2-ball: H0={l2ball.H0:.3g}, H1={l2ball.H1:.3g}, L={l2ball.L:.3g}, "
        f"f(x0)={float(l2ball.obj(l2ball.x0)):.6f}, f*={l2ball.f_star:.6f}",
        verbose=verbose,
    )

    experiment_methods_and_warmup(
        l2ball, config, _figure_name(1), interactive, verbose
    )
    experiment_quasar_and_regimes(
        l2ball, config, _figure_name(2), interactive, verbose
    )
    experiment_gap_and_quasar_steps(
        l2ball, config, _figure_name(3), interactive, verbose
    )

    log("Done.", verbose=verbose)


