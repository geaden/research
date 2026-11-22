"""Experiments for Frank-Wolfe with mixed gradient inexactness and
(L0, L1)-smoothness in convex and non-convex settings.

Produced figures (PGF, ``images/`` directory):
    * ``exp1_convex.pgf`` -- convex case: logistic regression on the unit l2-ball
      comparing Algorithm 1 (step h_k) with classical Frank-Wolfe (step 2/(k+2))
      under mixed gradient inexactness, alongside the influence of the absolute
      error parameter delta.
    * ``exp2_nonconvex.pgf`` -- non-convex case: indefinite quadratic-cubic
      (L0, L1)-smooth objective on the unit l2-ball comparing Algorithm 1 (step h_k)
      with classical Frank-Wolfe (step 2/(k+2)) in terms of the minimum duality
      gap min_{0 <= j <= k} G(x^j) and objective value f(x^k).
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
    from .objectives import NonconvexCubicObjective
    from .oracles import MixedInexactOracle, MixedInexactObjectiveWrapper
    from .algorithms import ProposedMixedInexactFW, ClassicalMixedInexactFW
    from .stopping_rules import InexactDualGapStoppingRule
except ImportError:
    from objectives import NonconvexCubicObjective
    from oracles import MixedInexactOracle, MixedInexactObjectiveWrapper
    from algorithms import ProposedMixedInexactFW, ClassicalMixedInexactFW
    from stopping_rules import InexactDualGapStoppingRule


_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
_LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
_FIGSIZE = (14, 5.5)
_DPI = 100
_FLOOR = 1e-10


@dataclass
class ExperimentConfig:
    """Configuration of the experiments."""

    n: int = 100  # convex problem dimension (= number of samples)
    alpha: float = 5e-3  # relative inexactness
    delta: float = 5e-4  # absolute inexactness
    radius: float = 1.0  # radius of the l2-ball (D = 2 * radius)
    max_iter_convex: int = 300
    max_iter_nonconvex: int = 400
    nonconvex_dim: int = 50
    nonconvex_L0: float = 0.8
    nonconvex_L1: float = 1.5
    nonconvex_neg_curv: float = 1.5
    seed: int = 42


@dataclass
class ConvexProblem:
    """Convex logistic regression problem on the l2-ball."""

    obj: Objective
    lmo: LMO
    project: Callable[[np.ndarray], np.ndarray]
    x0: np.ndarray
    L0: float
    L1: float
    L: float
    D: float
    f_star: float = field(default=np.nan)


@dataclass
class NonconvexProblem:
    """Non-convex (L0, L1)-smooth problem on the l2-ball."""

    obj: NonconvexCubicObjective
    lmo: LMO
    x0: np.ndarray
    L0: float
    L1: float
    D: float


@dataclass
class Curve:
    """Trajectory of a single algorithm run."""

    label: str
    f_vals: list[float]
    residuals: list[float]
    exact_gaps: list[float]
    min_exact_gaps: list[float]
    tilde_gaps: list[float]
    steps: list[float]
    eps_max: float = 0.0
    stopped_at: Optional[int] = None


def _logreg_data(config: ExperimentConfig) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(config.seed)
    A_raw = non_singular_matrix(
        config.n, 0.75, 1.0, -1.0, 1.0, rng
    ).astype(np.float64)
    w_true = rng.normal(size=config.n)
    y = np.where(A_raw @ w_true >= 0.0, 1.0, -1.0)
    ones = np.ones(config.n)
    u = ones - (np.dot(ones, y) / config.n) * y
    scale = 2.0 if config.n >= 50 else 1.0
    A = scale * (A_raw + 0.25 * np.outer(u, ones))
    return A, y


def _smoothness_constants(A: np.ndarray) -> tuple[float, float, float]:
    """Return (L0, L1, L) for the logistic regression objective."""
    m = A.shape[0]
    row_norms = np.linalg.norm(A, axis=1)
    L1 = float(row_norms.max())
    L = float(np.linalg.norm(A, 2) ** 2 / (4 * m))
    L0 = 1e-2 * L
    return L0, L1, L


def _project_l2_ball(radius: float) -> Callable[[np.ndarray], np.ndarray]:
    def project(x: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(x))
        return x if nrm <= radius else x * (radius / nrm)

    return project


def _reference_optimum(problem: ConvexProblem, iterations: int = 30_000) -> float:
    """Compute reference optimal value f* via FISTA with exact gradients."""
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


def setup_convex_problem(config: ExperimentConfig) -> ConvexProblem:
    """Build the convex logistic regression problem on the unit l2-ball."""
    A, y = _logreg_data(config)
    L0, L1, L = _smoothness_constants(A)
    dim = A.shape[1]
    problem = ConvexProblem(
        obj=LogisticRegression(A, y),
        lmo=L2BallLMO(radius=config.radius),
        project=_project_l2_ball(config.radius),
        x0=np.zeros(dim),
        L0=L0,
        L1=L1,
        L=L,
        D=2.0 * config.radius,
    )
    problem.f_star = _reference_optimum(problem)
    return problem


def setup_nonconvex_problem(config: ExperimentConfig) -> NonconvexProblem:
    """Build the non-convex (L0, L1)-smooth problem on the unit l2-ball."""
    obj = NonconvexCubicObjective(
        dim=config.nonconvex_dim,
        L0=config.nonconvex_L0,
        L1=config.nonconvex_L1,
        neg_curv=config.nonconvex_neg_curv,
        shift_scale=0.25,
        seed=config.seed,
    )
    rng = np.random.default_rng(config.seed + 10)
    x0_raw = rng.standard_normal(config.nonconvex_dim)
    x0 = 0.8 * config.radius * x0_raw / np.linalg.norm(x0_raw)
    return NonconvexProblem(
        obj=obj,
        lmo=L2BallLMO(radius=config.radius),
        x0=x0,
        L0=obj.L0,
        L1=obj.L1,
        D=2.0 * config.radius,
    )


def _exact_gap(obj: Objective, lmo: LMO, x: np.ndarray) -> float:
    grad = obj.grad(x)
    s = lmo(grad)
    return float(np.dot(grad, x - s))


def _build_curve(
    label: str,
    algorithm,
    obj: Objective,
    lmo: LMO,
    f_star: float = 0.0,
) -> Curve:
    f_vals = [float(obj(x)) for x in algorithm.history]
    residuals = [max(_FLOOR, fv - f_star) for fv in f_vals]
    exact_gaps = [max(_FLOOR, _exact_gap(obj, lmo, x)) for x in algorithm.history[:-1]]
    min_exact_gaps: list[float] = []
    for g in exact_gaps:
        if not min_exact_gaps:
            min_exact_gaps.append(g)
        else:
            min_exact_gaps.append(min(min_exact_gaps[-1], g))
    tilde_gaps = [info["tilde_G"] for info in algorithm.gap_history]
    eps_max = max(
        (info["noise_bound"] for info in algorithm.gap_history), default=0.0
    )
    return Curve(
        label=label,
        f_vals=f_vals,
        residuals=residuals,
        exact_gaps=exact_gaps,
        min_exact_gaps=min_exact_gaps,
        tilde_gaps=tilde_gaps,
        steps=list(algorithm.step_history),
        eps_max=eps_max,
        stopped_at=algorithm.stopped_at,
    )


def run_proposed(
    obj: Objective,
    lmo: LMO,
    x0: np.ndarray,
    L0: float,
    L1: float,
    oracle: MixedInexactOracle,
    max_iter: int,
    label: str,
    f_star: float = 0.0,
) -> Curve:
    """Run Algorithm 1 (proposed adaptive step size h_k)."""
    params = oracle.parameters
    stopping_rule = InexactDualGapStoppingRule(
        tol=0.0, alpha=params["alpha"], delta=params["delta"]
    )
    algorithm = ProposedMixedInexactFW(
        obj=MixedInexactObjectiveWrapper(obj, oracle),
        lmo=lmo,
        L0=L0,
        L1=L1,
        stopping_rule=stopping_rule,
        max_iter=max_iter,
        stop_on_rule=False,
    )
    algorithm.run(x0)
    return _build_curve(label, algorithm, obj, lmo, f_star=f_star)


def run_classical(
    obj: Objective,
    lmo: LMO,
    x0: np.ndarray,
    oracle: MixedInexactOracle,
    max_iter: int,
    label: str,
    f_star: float = 0.0,
) -> Curve:
    """Run classical Frank-Wolfe with step size h_k = 2 / (k + 2)."""
    params = oracle.parameters
    stopping_rule = InexactDualGapStoppingRule(
        tol=0.0, alpha=params["alpha"], delta=params["delta"]
    )
    algorithm = ClassicalMixedInexactFW(
        obj=MixedInexactObjectiveWrapper(obj, oracle),
        lmo=lmo,
        alpha=params["alpha"],
        delta=params["delta"],
        max_iter=max_iter,
        stopping_rule=stopping_rule,
    )
    algorithm.run(x0)
    return _build_curve(label, algorithm, obj, lmo, f_star=f_star)


def _style(i: int) -> dict:
    return {
        "color": _COLORS[i % len(_COLORS)],
        "linestyle": _LINESTYLES[i % len(_LINESTYLES)],
        "linewidth": 1.8,
    }


def _figure_name(n: int) -> str:
    names = {1: "exp1_convex.pgf", 2: "exp2_nonconvex.pgf"}
    return names.get(n, f"exp{n}.pgf")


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


def experiment_convex(
    problem: ConvexProblem,
    config: ExperimentConfig,
    filename: str,
    interactive: bool,
    verbose: bool,
) -> tuple[list[Curve], list[Curve]]:
    """Experiment 1: Convex case -- proposed vs classical FW and influence of delta."""
    log("Experiment 1: convex logistic regression on the l2-ball", verbose=verbose)

    oracle_prop = MixedInexactOracle(
        obj=problem.obj,
        alpha=config.alpha,
        delta=config.delta,
        rng=np.random.default_rng(config.seed),
    )
    oracle_class = MixedInexactOracle(
        obj=problem.obj,
        alpha=config.alpha,
        delta=config.delta,
        rng=np.random.default_rng(config.seed + 1),
    )

    curve_prop = run_proposed(
        problem.obj,
        problem.lmo,
        problem.x0,
        problem.L0,
        problem.L1,
        oracle_prop,
        config.max_iter_convex,
        r"Алгоритм~1, шаг $h_k$",
        f_star=problem.f_star,
    )
    curve_class = run_classical(
        problem.obj,
        problem.lmo,
        problem.x0,
        oracle_class,
        config.max_iter_convex,
        r"FW, шаг $\frac{2}{k+2}$",
        f_star=problem.f_star,
    )
    pair_curves = [curve_prop, curve_class]

    deltas = [0.0, 2e-3, 1.5e-2, 4e-2]
    delta_curves = []
    for delta in deltas:
        oracle_d = MixedInexactOracle(
            obj=problem.obj,
            alpha=config.alpha,
            delta=delta,
            rng=np.random.default_rng(config.seed),
        )
        delta_curves.append(
            run_proposed(
                problem.obj,
                problem.lmo,
                problem.x0,
                problem.L0,
                problem.L1,
                oracle_d,
                config.max_iter_convex,
                rf"$\delta={delta:g}$",
                f_star=problem.f_star,
            )
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=_FIGSIZE, dpi=_DPI)

    for i, curve in enumerate(pair_curves):
        ax1.plot(
            np.arange(len(curve.residuals)),
            curve.residuals,
            label=curve.label,
            **_style(i),
        )
    threshold_1 = 2.0 * curve_prop.eps_max * problem.D
    ax1.axhline(
        threshold_1,
        color=_COLORS[2],
        linestyle=":",
        linewidth=1.5,
        label=rf"Порог $2\varepsilon D \approx {threshold_1:.2e}$",
    )
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Итерация $k$")
    ax1.set_ylabel(r"$f(x_k) - f^*$")
    ax1.set_title(r"(а) Сравнение с шагом $\frac{2}{k+2}$")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    ax1.grid(True, alpha=0.3)

    for i, curve in enumerate(delta_curves):
        ax2.plot(
            np.arange(len(curve.residuals)),
            curve.residuals,
            label=curve.label,
            **_style(i),
        )
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Итерация $k$")
    ax2.set_ylabel(r"$f(x_k) - f^*$")
    ax2.set_title(r"(б) Влияние параметра $\delta$ смешанной неточности")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    ax2.grid(True, alpha=0.3)

    _save(filename, interactive, verbose)
    for c in pair_curves + delta_curves:
        log(
            f"  [Convex] {c.label}: final residual {c.residuals[-1]:.3e}, "
            f"2*eps_max*D = {2.0 * c.eps_max * problem.D:.3e}",
            verbose=verbose,
        )
    return pair_curves, delta_curves


def experiment_nonconvex(
    problem: NonconvexProblem,
    config: ExperimentConfig,
    filename: str,
    interactive: bool,
    verbose: bool,
) -> list[Curve]:
    """Experiment 2: Non-convex case -- proposed vs classical FW."""
    log("Experiment 2: non-convex (L0, L1)-smooth objective on the l2-ball", verbose=verbose)

    oracle_prop = MixedInexactOracle(
        obj=problem.obj,
        alpha=config.alpha,
        delta=config.delta,
        rng=np.random.default_rng(config.seed + 2),
    )
    oracle_class = MixedInexactOracle(
        obj=problem.obj,
        alpha=config.alpha,
        delta=config.delta,
        rng=np.random.default_rng(config.seed + 3),
    )

    curve_prop = run_proposed(
        problem.obj,
        problem.lmo,
        problem.x0,
        problem.L0,
        problem.L1,
        oracle_prop,
        config.max_iter_nonconvex,
        r"Алгоритм~1, шаг $h_k$",
    )
    curve_class = run_classical(
        problem.obj,
        problem.lmo,
        problem.x0,
        oracle_class,
        config.max_iter_nonconvex,
        r"FW, шаг $\frac{2}{k+2}$",
    )
    curves = [curve_prop, curve_class]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=_FIGSIZE, dpi=_DPI)

    iters_gap = np.arange(1, len(curve_prop.min_exact_gaps) + 1)
    for i, curve in enumerate(curves):
        ax1.loglog(
            iters_gap,
            curve.min_exact_gaps,
            label=curve.label,
            **_style(i),
        )
    ref_curve = curve_prop.min_exact_gaps[0] / np.sqrt(iters_gap)
    ax1.loglog(
        iters_gap,
        ref_curve,
        color=_COLORS[2],
        linestyle=":",
        linewidth=1.5,
        label=r"Оценка $O(1/\sqrt{k})$",
    )
    ax1.set_xlabel(r"Итерация $k$")
    ax1.set_ylabel(r"$\min_{0 \le j < k} G(x_j)$")
    ax1.set_title(r"(а) Минимальный зазор двойственности")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    ax1.grid(True, alpha=0.3)

    for i, curve in enumerate(curves):
        ax2.plot(
            np.arange(len(curve.f_vals)),
            curve.f_vals,
            label=curve.label,
            **_style(i),
        )
    ax2.set_xlabel(r"Итерация $k$")
    ax2.set_ylabel(r"$f(x_k)$")
    ax2.set_title(r"(б) Значение целевой функции")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    ax2.grid(True, alpha=0.3)

    _save(filename, interactive, verbose)
    for c in curves:
        log(
            f"  [Nonconvex] {c.label}: min gap {c.min_exact_gaps[-1]:.3e}, "
            f"final f(x_k) = {c.f_vals[-1]:.6f}",
            verbose=verbose,
        )
    return curves


def run_experiments(verbose: bool = False, interactive: bool = False):
    """Run all experiments and generate PGF figures."""
    log("=" * 80, verbose=verbose)
    log("Frank-Wolfe with mixed gradient inexactness, (L0, L1)-smooth optimization", verbose=verbose)
    log("=" * 80, verbose=verbose)

    if not interactive:
        preamble()
    else:
        try:
            matplotlib.use("TkAgg")
        except Exception:
            log("TkAgg backend not available", verbose=verbose)

    config = ExperimentConfig()

    convex_problem = setup_convex_problem(config)
    log(
        f"Convex l2-ball: L0={convex_problem.L0:.3g}, L1={convex_problem.L1:.3g}, "
        f"L={convex_problem.L:.3g}, f(x0)={float(convex_problem.obj(convex_problem.x0)):.6f}, "
        f"f*={convex_problem.f_star:.6f}",
        verbose=verbose,
    )

    nonconvex_problem = setup_nonconvex_problem(config)
    log(
        f"Non-convex l2-ball: L0={nonconvex_problem.L0:.3g}, L1={nonconvex_problem.L1:.3g}, "
        f"f(x0)={float(nonconvex_problem.obj(nonconvex_problem.x0)):.6f}",
        verbose=verbose,
    )

    experiment_convex(
        convex_problem, config, _figure_name(1), interactive, verbose
    )
    experiment_nonconvex(
        nonconvex_problem, config, _figure_name(2), interactive, verbose
    )

    log("Done.", verbose=verbose)
