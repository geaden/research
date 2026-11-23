r"""Experiments for Frank-Wolfe under (H0, H1)-smoothness on logistic regression.

The feasible set is the Euclidean l2-ball (a strongly convex set).

Produced figures (PGF, ``images/`` directory), named ``denisov{n}.pgf``:
    * ``denisov1.pgf`` -- comparison of the proposed (H0, H1)-FW with
      |\langle \nabla f(x^k), d^k \rangle| = G(x^k) in the denominator,
      (H0, H1)-FW with lower bound f_low = 0, (L0, L1)-FW with ||\nabla f(x^k)||
      in the denominator, and classical FW (step 2/(k+2)), plus step-size
      warm-up dynamics.
    * ``denisov2.pgf`` -- comparison of curvature estimates along the trajectory
      and influence of lower bounds f_low <= f*.
    * ``denisov3.pgf`` -- empirical vs. theoretical iteration complexity and
      group decomposition N = T1 + T2 + T3 across target tolerances \Delta.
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
    from .stopping_rules import DualGapStoppingRule
except ImportError:
    from algorithms import (
        GapDenominatorH0H1FW,
        L0L1FW,
        ClassicalH0H1FW,
    )
    from stopping_rules import DualGapStoppingRule


_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
_LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
_FIGSIZE = (14, 5.5)
_DPI = 100
_FLOOR = 1e-10


@dataclass
class ExperimentConfig:
    """Configuration of the logistic regression experiments."""

    n: int = 250
    target_precision: float = 5e-3  # \Delta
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
    stopped_at: Optional[int]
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
    return Curve(
        label=label,
        residuals=residuals,
        steps=list(getattr(algorithm, "step_history", [])),
        gaps=gaps,
        stopped_at=algorithm.stopped_at,
        T1=getattr(algorithm, "T1", 0),
        T2=getattr(algorithm, "T2", 0),
        T3=getattr(algorithm, "T3", 0),
    )


def run_gap_denom(
    problem: LogRegProblem,
    f_low: Optional[float],
    target_precision: float,
    max_iter: int,
    label: str,
    use_phi_in_denom: bool = False,
) -> Curve:
    """Run (H0, H1)-FW with G(x^k) = |<grad, d^k>| in the denominator (or f_low)."""
    stopping_rule = DualGapStoppingRule(tol=target_precision, f_low=f_low)
    algorithm = GapDenominatorH0H1FW(
        obj=problem.obj,
        lmo=problem.lmo,
        H0=problem.H0,
        H1=problem.H1,
        stopping_rule=stopping_rule,
        max_iter=max_iter,
        stop_on_rule=False,
        use_phi_in_denom=use_phi_in_denom,
    )
    algorithm.run(problem.x0)
    return _curve_from(label, algorithm, problem)


def run_l0l1(
    problem: LogRegProblem,
    target_precision: float,
    max_iter: int,
    label: str,
) -> Curve:
    """Run (L0, L1)-FW with ||grad|| in the denominator."""
    stopping_rule = DualGapStoppingRule(tol=target_precision, f_low=None)
    algorithm = L0L1FW(
        obj=problem.obj,
        lmo=problem.lmo,
        L0=problem.L0,
        L1=problem.L1,
        stopping_rule=stopping_rule,
        max_iter=max_iter,
        stop_on_rule=False,
    )
    algorithm.run(problem.x0)
    return _curve_from(label, algorithm, problem)


def run_classical(
    problem: LogRegProblem,
    target_precision: float,
    max_iter: int,
    label: str,
) -> Curve:
    """Run classical Frank-Wolfe with step 2 / (k + 2)."""
    stopping_rule = DualGapStoppingRule(tol=target_precision, f_low=None)
    algorithm = ClassicalH0H1FW(
        obj=problem.obj,
        lmo=problem.lmo,
        max_iter=max_iter,
        stopping_rule=stopping_rule,
    )
    algorithm.run(problem.x0)
    return _curve_from(label, algorithm, problem)


def _style(i: int) -> dict:
    return {
        "color": _COLORS[i % len(_COLORS)],
        "linestyle": _LINESTYLES[i % len(_LINESTYLES)],
        "linewidth": 1.8,
    }


def _mark_stop(
    ax: plt.Axes, curve: Curve, values: list[float], i: int
) -> None:
    if curve.stopped_at is None:
        return
    k = curve.stopped_at
    color = _COLORS[i % len(_COLORS)]
    ax.axvline(k, color=color, linestyle=":", linewidth=1.4, alpha=0.9)
    ax.plot(k, values[min(k, len(values) - 1)], "*", color=color, markersize=12)


def _stop_label(curve: Curve) -> str:
    if curve.stopped_at is None:
        return curve.label + r" (правило не сработало)"
    return curve.label + rf" ($N={curve.stopped_at}$)"


def plot_residuals(ax: plt.Axes, curves: list[Curve], title: str) -> None:
    for i, curve in enumerate(curves):
        ax.plot(
            np.arange(len(curve.residuals)),
            curve.residuals,
            label=_stop_label(curve),
            **_style(i),
        )
        _mark_stop(ax, curve, curve.residuals, i)
    ax.set_yscale("log")
    ax.set_xlabel(r"Итерация $k$")
    ax.set_ylabel(r"$f(x^k) - f^*$")
    ax.set_title(title)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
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
        k = curve.stopped_at
        res = curve.residuals[k] if k is not None else float("nan")
        log(
            f"  {curve.label}: stop at {k} (T1={curve.T1}, T2={curve.T2}, T3={curve.T3}), "
            f"residual at stop {res:.3e}, final residual {curve.residuals[-1]:.3e}",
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
            None,
            config.target_precision,
            config.max_iter,
            r"$(H_0,H_1)$-FW, $\widehat{H}_k=H_0+H_1|\langle\nabla f(x^k),d^k\rangle|$",
        ),
        run_gap_denom(
            problem,
            0.0,
            config.target_precision,
            config.max_iter,
            r"$(H_0,H_1)$-FW, $\underline{f}=0$",
            use_phi_in_denom=False,
        ),
        run_gap_denom(
            problem,
            problem.f_star,
            config.target_precision,
            config.max_iter,
            r"$(H_0,H_1)$-FW, $\underline{f}=f^*$",
            use_phi_in_denom=True,
        ),
        run_l0l1(
            problem,
            config.target_precision,
            config.max_iter,
            r"$(L_0,L_1)$-FW, $\widehat{L}_k=L_0+L_1\|\nabla f(x^k)\|$",
        ),
        run_classical(
            problem,
            config.target_precision,
            config.max_iter,
            r"FW, шаг $\frac{2}{k+2}$",
        ),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=_FIGSIZE, dpi=_DPI)
    plot_residuals(ax1, curves, r"(а) Невязка по функции $f(x^k) - f^*$")

    # Plot step-size evolution (warm-up of h_k)
    k_max_show = min(150, config.max_iter)
    for idx in (0, 1, 2, 3):
        c = curves[idx]
        ax2.plot(
            np.arange(k_max_show),
            c.steps[:k_max_show],
            label=c.label,
            **_style(idx),
        )
    ax2.set_xlabel(r"Итерация $k$")
    ax2.set_ylabel(r"Величина шага $h_k$")
    ax2.set_title(r"(б) Динамика шага $h_k$ (эффект разогрева)")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    _save(filename, interactive, verbose)
    _log_curves(curves, verbose)
    return curves


def experiment_lower_bound_influence(
    problem: LogRegProblem,
    config: ExperimentConfig,
    filename: str,
    interactive: bool,
    verbose: bool,
) -> None:
    """Experiment 2: influence of the lower estimate f_low <= f*."""
    log("Experiment 2: influence of lower bound f_low <= f*", verbose=verbose)

    f_low_values = [None, 0.0, 0.35, problem.f_star]
    curves = []
    for f_low in f_low_values:
        if f_low is None:
            lbl = r"Без оценки $f^*$ ($\widehat{H}_k=H_0+H_1 G(x^k)$)"
        elif np.isclose(f_low, problem.f_star):
            lbl = r"$\underline{f}=f^*$"
        else:
            lbl = rf"$\underline{{f}}={f_low:g}$"
        curves.append(
            run_gap_denom(
                problem,
                f_low,
                config.target_precision,
                config.max_iter,
                lbl,
                use_phi_in_denom=False,
            )
        )

    f_low_grid = np.linspace(0.0, problem.f_star, 17)
    delta_minus_grid = problem.f_star - f_low_grid
    stop_iters = []
    residual_at_stop = []
    for f_low in f_low_grid:
        c = run_gap_denom(
            problem,
            f_low,
            config.target_precision,
            config.max_iter,
            "",
            use_phi_in_denom=False,
        )
        k = c.stopped_at if c.stopped_at is not None else config.max_iter
        stop_iters.append(k)
        residual_at_stop.append(c.residuals[k])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=_FIGSIZE, dpi=_DPI)
    plot_residuals(ax1, curves, r"(а) Невязка при различных оценках кривизны")

    ax2.semilogy(
        delta_minus_grid,
        residual_at_stop,
        "o-",
        color=_COLORS[0],
        label=r"$f(x^N) - f^*$ в момент остановки",
    )
    ax2.axhline(
        config.target_precision,
        linestyle="--",
        color=_COLORS[1],
        label=r"Порог $\Delta$",
    )
    ax2.set_xlabel(r"Погрешность занижения $\underline{\delta} = f^* - \underline{f}$")
    ax2.set_ylabel(r"$f(x^N) - f^*$")
    ax2.grid(True, alpha=0.3)

    ax2r = ax2.twinx()
    ax2r.plot(
        delta_minus_grid,
        stop_iters,
        "s:",
        color=_COLORS[2],
        label=r"Число итераций $N$",
    )
    ax2r.set_ylabel(r"$N$")

    lines = ax2.get_lines() + ax2r.get_lines()
    ax2.legend(
        lines,
        [ln.get_label() for ln in lines],
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        fontsize=9,
    )
    ax2.set_title(r"(б) Число итераций $N$ и точность от $\underline{\delta}$")

    _save(filename, interactive, verbose)
    _log_curves(curves, verbose)


def experiment_tolerance_scaling(
    problem: LogRegProblem,
    config: ExperimentConfig,
    filename: str,
    interactive: bool,
    verbose: bool,
) -> None:
    """Experiment 3: iteration complexity and T1/T2/T3 breakdown vs tolerance Delta."""
    log("Experiment 3: complexity scaling with tolerance Delta", verbose=verbose)

    deltas = np.logspace(-4, -1.5, 12)
    iters_gap = []
    iters_flow0 = []
    iters_fstar = []
    iters_l0l1 = []
    res_gap = []

    for delta in deltas:
        c_gap = run_gap_denom(problem, None, float(delta), 800, "")
        c_f0 = run_gap_denom(
            problem, 0.0, float(delta), 800, "", use_phi_in_denom=False
        )
        c_fs = run_gap_denom(
            problem,
            problem.f_star,
            float(delta),
            800,
            "",
            use_phi_in_denom=True,
        )
        c_l = run_l0l1(problem, float(delta), 800, "")

        k_gap = c_gap.stopped_at if c_gap.stopped_at is not None else 800
        iters_gap.append(k_gap)
        res_gap.append(c_gap.residuals[min(k_gap, len(c_gap.residuals) - 1)])
        iters_flow0.append(c_f0.stopped_at if c_f0.stopped_at is not None else 800)
        iters_fstar.append(c_fs.stopped_at if c_fs.stopped_at is not None else 800)
        iters_l0l1.append(c_l.stopped_at if c_l.stopped_at is not None else 800)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=_FIGSIZE, dpi=_DPI)
    ax1.semilogx(
        deltas,
        iters_gap,
        "o-",
        color=_COLORS[0],
        label=r"$\widehat{H}_k=H_0+H_1|\langle\nabla f(x^k),d^k\rangle|$",
    )
    ax1.semilogx(
        deltas,
        iters_flow0,
        "s--",
        color=_COLORS[1],
        label=r"$\widehat{H}_k=H_0+H_1 f(x^k)$ ($\underline{f}=0$)",
    )
    ax1.semilogx(
        deltas,
        iters_fstar,
        "^ -.".replace(" ", ""),
        color=_COLORS[2],
        label=r"$\widehat{H}_k=H_0+H_1(f(x^k)-f^*)$",
    )
    ax1.semilogx(
        deltas,
        iters_l0l1,
        "d:",
        color=_COLORS[3],
        label=r"$(L_0,L_1)$-FW ($\|\nabla f(x^k)\|$)",
    )
    ax1.invert_xaxis()
    ax1.set_xlabel(r"Требуемая точность $\Delta$")
    ax1.set_ylabel(r"Число итераций до остановки $N$")
    ax1.set_title(r"(а) Зависимость числа итераций $N$ от $\Delta$")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    ax2.loglog(
        deltas,
        res_gap,
        "o-",
        color=_COLORS[0],
        label=r"Фактическая невязка $f(x^N) - f^*$",
    )
    ax2.loglog(
        deltas,
        deltas,
        "--",
        color=_COLORS[1],
        label=r"Теоретическая оценка $\Delta$",
    )
    ax2.invert_xaxis()
    ax2.set_xlabel(r"Порог остановки $\Delta$")
    ax2.set_ylabel(r"$f(x^N) - f^*$")
    ax2.set_title(r"(б) Точность решения в момент остановки $G(x^N)\le\Delta$")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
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
    experiment_lower_bound_influence(
        l2ball, config, _figure_name(2), interactive, verbose
    )
    experiment_tolerance_scaling(
        l2ball, config, _figure_name(3), interactive, verbose
    )

    log("Done.", verbose=verbose)
