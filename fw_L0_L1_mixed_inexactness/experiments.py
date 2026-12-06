"""Experiments for Frank-Wolfe with mixed gradient inexactness and
(L0, L1)-smoothness on logistic regression.

Produced figure (PGF, ``images/`` directory):
    * ``exp1_convex.pgf`` -- logistic regression on the unit l2-ball comparing
      Algorithm 1 (fixed certified constants (L0, L1)) with classical Frank-Wolfe
      (step 2/(k+2)) under mixed gradient inexactness, alongside the influence of
      the absolute error parameter delta.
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
    from .oracles import MixedInexactOracle, MixedInexactObjectiveWrapper
    from .algorithms import (
        ProposedMixedInexactFW,
        ClassicalMixedInexactFW,
    )
    from .stopping_rules import InexactDualGapStoppingRule
except ImportError:
    from oracles import MixedInexactOracle, MixedInexactObjectiveWrapper
    from algorithms import (
        ProposedMixedInexactFW,
        ClassicalMixedInexactFW,
    )
    from stopping_rules import InexactDualGapStoppingRule


_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
_LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
_FIGSIZE = (9.2, 3.6)
_DPI = 100
_FLOOR = 1e-10


@dataclass
class ExperimentConfig:
    """Configuration of the logistic regression experiments."""

    n: int = 100  # problem dimension (= number of samples)
    alpha: float = 5e-3  # relative inexactness
    delta: float = 5e-4  # absolute inexactness
    radius: float = 1.0  # radius of the l2-ball (D = 2 * radius)
    max_iter: int = 300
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
    f_star_gap: float = field(default=np.nan)


@dataclass
class Curve:
    """Trajectory of a single algorithm run."""

    label: str
    f_vals: list[float]
    residuals: list[float]
    exact_gaps: list[float]
    tilde_gaps: list[float]
    steps: list[float]
    eps_max: float = 0.0
    M_max: float = 0.0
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
    """Return certified valid pair (L0, L1, L) for logistic regression.

    Since ||nabla^2 f(x)||_2 <= L := ||A||_2^2 / (4 m) globally, setting L0 = L
    and L1 = max_i ||a_i||_2 guarantees ||nabla^2 f(x)||_2 <= L0 + L1 ||nabla f(x)||_2
    at every point x in R^n.
    """
    m = A.shape[0]
    row_norms = np.linalg.norm(A, axis=1)
    L1 = float(row_norms.max())
    L = float(np.linalg.norm(A, 2) ** 2 / (4 * m))
    L0 = L
    return L0, L1, L


def _project_l2_ball(radius: float) -> Callable[[np.ndarray], np.ndarray]:
    def project(x: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(x))
        return x if nrm <= radius else x * (radius / nrm)

    return project


def _exact_gap(obj: Objective, lmo: LMO, x: np.ndarray) -> float:
    grad = obj.grad(x)
    s = lmo(grad)
    return float(np.dot(grad, x - s))


def _reference_optimum(
    problem: ConvexProblem, iterations: int = 30_000
) -> tuple[float, float]:
    """Compute reference optimal value f* via FISTA and its exact FW gap certificate."""
    x = problem.x0.copy()
    z = x.copy()
    t = 1.0
    step = 1.0 / problem.L
    for _ in range(iterations):
        x_next = problem.project(z - step * problem.obj.grad(z))
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = x_next + (t - 1.0) / t_next * (x_next - x)
        x, t = x_next, t_next
    f_val = float(problem.obj(x))
    gap_cert = _exact_gap(problem.obj, problem.lmo, x)
    return f_val, gap_cert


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
    problem.f_star, problem.f_star_gap = _reference_optimum(problem)
    return problem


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
    tilde_gaps = [info["tilde_G"] for info in algorithm.gap_history]
    eps_max = max(
        (info["noise_bound"] for info in algorithm.gap_history), default=0.0
    )
    m_max = max((info["M"] for info in algorithm.gap_history), default=0.0)
    return Curve(
        label=label,
        f_vals=f_vals,
        residuals=residuals,
        exact_gaps=exact_gaps,
        tilde_gaps=tilde_gaps,
        steps=list(algorithm.step_history),
        eps_max=eps_max,
        M_max=m_max,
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
    """Run Algorithm 1 with fixed certified constants (L0, L1)."""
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


def _figure_name(n: int = 1) -> str:
    return "exp1_convex.pgf" if n == 1 else f"exp{n}.pgf"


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
    """Experiment 1: Logistic regression -- Algorithm 1 vs classical FW and delta."""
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
        config.max_iter,
        r"Алгоритм~1",
        f_star=problem.f_star,
    )
    curve_class = run_classical(
        problem.obj,
        problem.lmo,
        problem.x0,
        oracle_class,
        config.max_iter,
        r"FW, шаг $\frac{2}{k+2}$",
        f_star=problem.f_star,
    )
    pair_curves = [curve_prop, curve_class]

    deltas = [0.0, 2e-3, 1.5e-2, 4e-2]
    delta_curves = []
    for idx_d, delta in enumerate(deltas):
        oracle_d = MixedInexactOracle(
            obj=problem.obj,
            alpha=config.alpha,
            delta=delta,
            rng=np.random.default_rng(config.seed + 200 + idx_d),
        )
        delta_curves.append(
            run_proposed(
                problem.obj,
                problem.lmo,
                problem.x0,
                problem.L0,
                problem.L1,
                oracle_d,
                config.max_iter,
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
    exp_t = int(np.floor(np.log10(threshold_1)))
    mant_t = threshold_1 / (10.0 ** exp_t)
    ax1.axhline(
        threshold_1,
        color=_COLORS[2],
        linestyle=":",
        linewidth=1.5,
        label=rf"Оценка $2\varepsilon_{{N}} D \approx {mant_t:.2f}\cdot 10^{{{exp_t}}}$",
    )
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Итерация $k$")
    ax1.set_ylabel(r"$f(x_k) - f^*$")
    ax1.set_title(r"(а) Сравнение правил выбора шага")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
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
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    _save(filename, interactive, verbose)
    for c in pair_curves + delta_curves:
        log(
            f"  [Convex] {c.label}: final residual {c.residuals[-1]:.3e}, "
            f"M_max = {c.M_max:.4f}, 2*eps_max*D = {2.0 * c.eps_max * problem.D:.3e}",
            verbose=verbose,
        )
    return pair_curves, delta_curves


def run_experiments(verbose: bool = False, interactive: bool = False):
    """Run logistic regression experiments and generate PGF figure."""
    log("=" * 80, verbose=verbose)
    log("Frank-Wolfe with mixed gradient inexactness, logistic regression", verbose=verbose)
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
        f"Convex l2-ball: L0={convex_problem.L0:.6f}, L1={convex_problem.L1:.6f}, "
        f"L={convex_problem.L:.6f}, f(x0)={float(convex_problem.obj(convex_problem.x0)):.6f}, "
        f"f*={convex_problem.f_star:.8f}, gap(x*)={convex_problem.f_star_gap:.3e}",
        verbose=verbose,
    )

    experiment_convex(
        convex_problem, config, _figure_name(1), interactive, verbose
    )

    log("Done.", verbose=verbose)
