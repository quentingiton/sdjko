"""Every figure of the experiments, drawn from the points ``sdjko.py``
writes.

    python sdjko.py e1       # compute the points
    python sdjko_figures.py

Each experiment's figures are drawn from whatever points of it are on disk, so a
run that is not finished gives figures with fewer curves.  There are no
captions; what a figure shows is in its function's docstring.  Each figure is
written as PDF.

    E1          e1_contraction, e1_plateau, e1_radius
    E1 (supp.)  e1_flow_vs_bound, e1_flow_tracking, e1_supp_<cloud>,
                e1_supp_by_step_<cloud>
    E2          e2_separation, e2_cell_shapes
    E3          e3_plateau_vs_dim, e3_cell_shapes
    E4          e4_cells

The points of the default (fast) code give the figures in --out; those of the
faithful code (``sdjko.py e1 --faithful``) give that experiment's figures
again in <out>/faithful.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy.special import ndtr
from scipy.stats import norm

import sdjko as R

plt.switch_backend("Agg")

# =============================================================================
# Style, and saving
# =============================================================================

plt.rcParams.update({
    "figure.dpi": 120, "font.size": 9, "axes.grid": False, "legend.frameon": False,
    "figure.constrained_layout.use": True,
})
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")


def colours(n):
    """n colours along the plasma map (the same map in every figure)."""
    return plt.cm.plasma(np.linspace(0.05, 0.9, n))


TAU_COLOUR = dict(zip(R.SMALL_TAUS, colours(3)))
TAU_MARKER = dict(zip(R.SMALL_TAUS, ("o", "s", "^")))
CLOUD_COLOUR = plt.cm.plasma(0.15)


def tau_n_styles(res):
    """The taus and Ns in res, and one colour and one marker per N."""
    taus = sorted({t for t, _ in res})
    sizes = sorted({n for _, n in res})
    return taus, sizes, dict(zip(sizes, colours(len(sizes)))), dict(zip(sizes, MARKERS))


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / name}.pdf")


def seed_zero(points):
    """E1 ran seed 0 at every N and seeds 1, 2 at N = 128 too; the per-N
    curves use seed 0, the seed spread is drawn on e1_plateau."""
    return [p for p in points if p["args"].get("seed_index", 0) == 0]


def by_key(points, *names):
    """{(args[name], ...): result} over the points."""
    return {tuple(p["args"][k] for k in names): p["result"] for p in points}


def separation_runs(points):
    """E2's separation per (d, N, tau): one list of steps per seed."""
    acc = defaultdict(list)
    for p in points:
        a = p["args"]
        acc[a["d"], a["n"], a["tau"]].append([r["scaled_min_dist"] for r in p["result"]])
    return acc


def panel_grid(n_panels, ncols, width=3.3, height=2.9):
    nrows = math.ceil(n_panels / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows),
                             squeeze=False)
    for ax in axes.ravel()[n_panels:]:
        ax.set_visible(False)
    return fig, axes.ravel()


# =============================================================================
# E1: d = 1, contraction and plateau
# =============================================================================

def e1_figures(points, out):
    """e1_contraction: W2(rho_n, gamma) against t = n tau, a panel per tau, a curve per
    N; dashed, the d = 1 rate (1+tau)^-n from the smallest N's start.
    e1_plateau: the plateau (median of the last 10 steps) against N, raw and
    divided by the proven rate N^{-1/2} (ln N)^{1/2}.
    Grey bars on e1_plateau: the range over the seeds at the N run with several.
    e1_radius: the cloud's radius max|x| against t = n tau; dashed, the confinement
    bound R_star + (R0 - R_star)(1+tau)^-n.  Seed 0 everywhere else."""
    res = by_key(seed_zero(points), "tau", "n")
    spread = defaultdict(list)                       # (tau, N) -> plateau per seed
    for p in points:
        spread[p["args"]["tau"], p["args"]["n"]].append(p["result"]["plateau"])
    taus, sizes, colour, marker = tau_n_styles(res)

    # ---- contraction, against the time t = n tau, one legend below the panels
    fig, axes = panel_grid(len(taus), len(taus), 2.6, 2.9)
    for ax, tau in zip(axes, taus):
        ns = sorted(n for t, n in res if t == tau)
        for n in ns:
            w2 = res[tau, n]["w2"]
            ax.semilogy(np.arange(len(w2)) * tau, w2, "-", marker=marker[n], ms=3.5,
                        markevery=max(1, len(w2) // 7), color=colour[n],
                        label=rf"$N={n}$")
        steps = np.arange(len(res[tau, ns[0]]["w2"]))
        rate = res[tau, ns[0]]["w2"][0] * (1 + tau) ** -steps
        floor = min(min(res[tau, n]["w2"]) for n in ns)
        keep = rate >= floor / 3          # the reference line must not set the axis
        ax.semilogy(steps[keep] * tau, rate[keep], "k--", lw=1, label=r"$(1+\tau)^{-n}$")
        ax.set_title(rf"$\tau={tau}$")
        ax.set_xlabel(r"$t=n\tau$")
    axes[0].set_ylabel(r"$W_2(\hat\rho_n,\gamma)$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=len(sizes) + 1, fontsize=7.5)
    save(fig, out, "e1_contraction")

    # ---- plateau against N
    fig, (ax_c, ax_r) = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for tau in taus:
        ns = np.array(sorted(n for t, n in res if t == tau), float)
        if ns.size < 2:
            continue
        eps = np.array([res[tau, int(n)]["plateau"] for n in ns])
        slope = np.polyfit(np.log(ns), np.log(eps), 1)[0]
        style = dict(color=TAU_COLOUR[tau], marker=TAU_MARKER[tau], ms=4)
        ax_c.semilogx(ns, eps * np.sqrt(ns) / np.sqrt(np.log(ns)), "-", **style)
        ax_r.loglog(ns, eps, "-", **style, label=rf"$\tau={tau}$, slope ${slope:.2f}$")
        ax_r.loglog(ns, eps[0] * (ns / ns[0]) ** -0.5, ":", color=TAU_COLOUR[tau], lw=0.9)
        for n in ns:
            v = spread[tau, int(n)]
            if len(v) > 1:
                ax_r.vlines(n, min(v), max(v), color=TAU_COLOUR[tau], lw=2.5, alpha=0.5)
    ax_c.set_ylabel(r"$\varepsilon_N\,N^{1/2}/(\ln N)^{1/2}$")
    ax_r.set_ylabel(r"plateau $\varepsilon_N$")
    ax_r.plot([], [], "k:", lw=0.9, label="slope $-1/2$")
    ax_r.plot([], [], color="0.5", lw=2.5, alpha=0.5, label="range over the seeds")
    for ax in (ax_c, ax_r):
        ax.set_xlabel("$N$")
        ax.set_xticks(sizes, [str(n) for n in sizes])   # plain N, no 3x10^2 labels
        ax.set_xticks([], minor=True)
    fig.legend(*ax_r.get_legend_handles_labels(), loc="outside lower center", ncol=3,
               fontsize=7.5)
    save(fig, out, "e1_plateau")

    # ---- radius
    fig, axes = panel_grid(len(taus), len(taus), 2.6, 2.9)
    for ax, tau in zip(axes, taus):
        for n in sorted(n for t, n in res if t == tau):
            clouds = res[tau, n]["clouds"]
            radius = [float(np.max(np.abs(c))) for c in clouds]
            r_star, r0, _ = R.radii(np.asarray(clouds[0])[:, None], tau)
            steps = np.arange(len(radius))
            ax.plot(steps * tau, radius, "-", marker=marker[n], ms=3.5,
                    markevery=max(1, len(radius) // 7), color=colour[n], label=rf"$N={n}$")
            ax.plot(steps * tau, r_star + (r0 - r_star) * (1 + tau) ** -steps, "--",
                    color=colour[n], lw=0.8)
        ax.plot([], [], "--", color="0.4", lw=0.8,
                label=r"$R_* + (R_0 - R_*)(1+\tau)^{-n}$")
        ax.set_title(rf"$\tau={tau}$")
        ax.set_xlabel(r"$t=n\tau$")
    axes[0].set_ylabel(r"$\max_i |x_i|$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=len(sizes) + 1, fontsize=7.5)
    save(fig, out, "e1_radius")

    flow_vs_bound_figure(res, out)
    flow_tracking_figures(res, out)


# ---- E1 supplementary: tracking the exact flow --------------------
# E1's rho_0 is the mixture of N(-2, 0.2^2) and N(2, 0.2^2).  Its exact flow
# (Ornstein-Uhlenbeck) stays a mixture: centres +-2 e^{-t}, variance
# 1 + (0.2^2 - 1) e^{-2t}.  So the distance from the cloud rho_n to the exact
# flow at time n tau is computed exactly, in d = 1, by matching quantiles.

def ou_mixture(t):
    m = 2.0 * math.exp(-t)
    s = math.sqrt(1.0 + (0.2 ** 2 - 1.0) * math.exp(-2.0 * t))
    return np.array([-m, m]), s, np.array([0.5, 0.5])


def mixture_quantiles(u, mu, s, w):
    """Inverse of the mixture's CDF at the levels u, by bisection."""
    lo = np.full(u.shape, mu.min() - 40 * s)
    hi = np.full(u.shape, mu.max() + 40 * s)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        below = (w * ndtr((mid[:, None] - mu) / s)).sum(1) < u
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def w2_to_flow(x, t):
    """Exact W2 between the N equally weighted points x and the flow at time t:
    W2^2 = sum_i int over the i-th slab of (x_(i) - y)^2 f(y) dy, the slabs cut
    at the flow's quantiles i/N; each slab integral is closed form."""
    x = np.sort(np.asarray(x, float).ravel())
    n = x.size
    mu, s, w = ou_mixture(t)
    cuts = np.concatenate(([-np.inf], mixture_quantiles(np.arange(1, n) / n, mu, s, w),
                           [np.inf]))
    total = 0.0
    for k in range(2):
        a, b = (cuts[:-1] - mu[k]) / s, (cuts[1:] - mu[k]) / s
        mass = ndtr(b) - ndtr(a)
        a0, b0 = np.where(np.isfinite(a), a, 0), np.where(np.isfinite(b), b, 0)
        pa = np.where(np.isfinite(a), norm.pdf(a0), 0)    # phi(+-inf) = 0
        pb = np.where(np.isfinite(b), norm.pdf(b0), 0)
        apa, bpb = a0 * pa, b0 * pb                       # a phi(a) -> 0 at +-inf
        dx = x - mu[k]
        total += w[k] * np.sum(dx ** 2 * mass - 2 * dx * s * (pa - pb)
                               + s ** 2 * (mass + apa - bpb))
    return math.sqrt(max(total, 0.0))


def w2_flow_to_gamma(t):
    """Exact W2 between the flow at time t and gamma, both continuous and 1-d:
    W2^2 = int (F^{-1}(u) - Phi^{-1}(u))^2 du, written in z = Phi^{-1}(u)."""
    z = np.linspace(-9.5, 9.5, 48_001)
    mu, s, w = ou_mixture(t)
    q = mixture_quantiles(ndtr(z), mu, s, w)
    return math.sqrt(float(np.trapezoid((q - z) ** 2 * norm.pdf(z), z)))


def contraction_window(w2):
    """The steps n >= 1 still contracting: W2 above 3 times the plateau."""
    level = 3.0 * R.plateau(w2[1:])
    return [n for n in range(1, len(w2)) if w2[n] > level]


def per_step_factor(ns, values):
    """exp(slope) of log(values) against n."""
    return math.exp(float(np.polyfit(ns, np.log(values), 1)[0]))


def flow_vs_bound_figure(res, out):
    """e1_flow_vs_bound.  Top, a panel per tau: W2(rho_n, gamma) against t = n tau, a
    curve per N; dotted, the exact flow from the same rho_0; dashed, (1+tau)^-n.
    Bottom left: the per-step factor over the contraction phase (W2 above 3
    times the plateau), at the largest N with at least 3 such steps, and the
    exact flow's over the same steps, against (1+tau)^-1 and the general-d
    (1+2 tau)^(-1/2); an open circle marks a factor fitted on only 3 steps.
    Bottom right: the plateau against N with its log-log fit, per tau,
    against N^(-1/2) and N^(-1)."""
    taus, sizes, colour, marker = tau_n_styles(res)

    fig = plt.figure(figsize=(10.4, 7.0))
    grid = fig.add_gridspec(2, 2 * len(taus))
    top = [fig.add_subplot(grid[0, 2 * i:2 * i + 2]) for i in range(len(taus))]
    ax_q = fig.add_subplot(grid[1, :max(1, len(taus) - 1)])
    ax_p = fig.add_subplot(grid[1, max(1, len(taus) - 1):])

    measured, exact = {}, {}
    weak = []
    for ax, tau in zip(top, taus):
        ns = sorted(n for t, n in res if t == tau)
        for n in ns:
            w2 = res[tau, n]["w2"]
            ax.semilogy(np.arange(len(w2)) * tau, w2, "-", marker=marker[n], ms=3, lw=1.1,
                        markevery=max(1, len(w2) // 7), color=colour[n], label=rf"$N={n}$")
        w2 = res[tau, ns[-1]]["w2"]
        steps = np.arange(len(w2))
        ax.semilogy(steps * tau, [w2_flow_to_gamma(k * tau) for k in steps], ":", lw=1.8,
                    color="crimson", label="exact flow")
        ax.semilogy(steps * tau, w2[0] * (1 + tau) ** -steps, "k--", lw=1.4,
                    label=r"$(1+\tau)^{-n}$")
        low = min(min(res[tau, n]["w2"]) for n in ns)
        ax.set_ylim(low / 3.0, max(res[tau, n]["w2"][0] for n in ns) * 2.0)
        ax.set_title(rf"$\tau={tau}$")
        ax.set_xlabel(r"$t=n\tau$")

        for n in reversed(ns):               # the longest contraction phase first
            w2 = res[tau, n]["w2"]
            window = contraction_window(w2)
            if len(window) >= 3:
                measured[tau] = per_step_factor(window, [w2[k] for k in window])
                exact[tau] = per_step_factor(window,
                                             [w2_flow_to_gamma(k * tau) for k in window])
                if len(window) == 3:
                    weak.append(tau)
                break
    top[0].set_ylabel(r"$W_2(\hat\rho_n,\gamma)$")
    # the top row's legend goes above the figure; the bottom panels keep their own
    fig.legend(*top[0].get_legend_handles_labels(), loc="outside upper center",
               ncol=len(sizes) + 2, fontsize=7.5)

    xs = {tau: i for i, tau in enumerate(taus)}
    ax_q.plot(list(xs.values()), [(1 + 2 * t) ** -0.5 for t in taus], "--", color="0.45",
              marker="^", label=r"general $d$: $(1+2\tau)^{-1/2}$")
    ax_q.plot(list(xs.values()), [1 / (1 + t) for t in taus], "k--", marker="s",
              label=r"sharp $d=1$: $(1+\tau)^{-1}$")
    fitted = sorted(measured)
    if fitted:
        ax_q.plot([xs[t] for t in fitted], [measured[t] for t in fitted], "-",
                  color=CLOUD_COLOUR, marker="o", label="measured")
        ax_q.plot([xs[t] for t in fitted], [exact[t] for t in fitted], ":", color="crimson",
                  marker="D", label="exact flow")
    if weak:
        ax_q.plot([xs[t] for t in weak], [measured[t] for t in weak], ls="none", marker="o",
                  ms=11, mfc="none", mec=CLOUD_COLOUR, label="fitted on 3 steps")
    ax_q.set_xticks(list(xs.values()), [rf"$\tau={t}$" for t in taus])
    ax_q.set_ylim(0.0, 1.0)
    ax_q.set_ylabel("per-step factor")
    ax_q.legend(fontsize=6.5, loc="lower left")

    reference = None
    for tau in taus:
        ns = np.array(sorted(n for t, n in res if t == tau), float)
        if ns.size < 3:
            continue
        eps = np.array([R.plateau(res[tau, int(n)]["w2"][1:]) for n in ns])
        slope, intercept = np.polyfit(np.log(ns), np.log(eps), 1)
        ax_p.loglog(ns, eps, ls="none", marker=TAU_MARKER[tau], ms=6, color=TAU_COLOUR[tau],
                    label=rf"$\tau={tau}$")
        ax_p.loglog(ns, np.exp(intercept) * ns ** slope, "-", lw=1.2, color=TAU_COLOUR[tau],
                    label=f"fit, slope {slope:.3f}")
        if reference is None:
            reference = (ns, np.exp(intercept) * ns[0] ** slope)
    if reference is not None:
        ns, start = reference
        ax_p.loglog(ns, start * (ns / ns[0]) ** -0.5, "k--", label=r"$N^{-1/2}$ (proven)")
        ax_p.loglog(ns, start * (ns / ns[0]) ** -1.0, ":", color="0.5",
                    label=r"$N^{-1}$ (Zador)")
        ax_p.legend(fontsize=6.5, loc="lower left")
    ax_p.set_xlabel("$N$")
    ax_p.set_xticks(sizes, [str(n) for n in sizes])    # plain N, no 3x10^2 labels
    ax_p.set_xticks([], minor=True)
    ax_p.set_ylabel(r"plateau $\varepsilon_N$")
    save(fig, out, "e1_flow_vs_bound")


def flow_tracking_figures(res, out):
    """e1_flow_tracking: W2(rho_n, exact flow at n tau) against t = n tau, a panel
    per tau, a curve per N.  No bound is drawn: the code's fixed K is below the
    paper's threshold on K, so the flow tracking theorem does not apply."""
    taus, sizes, colour, marker = tau_n_styles(res)

    fig, axes = panel_grid(len(taus), len(taus), 2.6, 2.9)
    for ax, tau in zip(axes, taus):
        ns = sorted(n for t, n in res if t == tau)
        for n in ns:
            clouds = res[tau, n]["clouds"]
            steps = np.arange(1, len(clouds))
            dist = [w2_to_flow(clouds[k], k * tau) for k in steps]
            ax.semilogy(steps * tau, dist, "-", marker=marker[n], ms=3.5,
                        markevery=max(1, len(steps) // 7), color=colour[n],
                        label=rf"$N={n}$")
        ax.set_title(rf"$\tau={tau}$")
        ax.set_xlabel(r"$t=n\tau$")
    axes[0].set_ylabel(r"$W_2(\hat\rho_n,\varrho_{n\tau})$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=len(sizes), fontsize=7.5)
    save(fig, out, "e1_flow_tracking")


def cloud_panels(clouds, cells, iid, out, name):
    """A row per tau: clouds[tau][n] for each (n, title, circles) in cells[tau]
    (None: no panel), then the iid gamma sample.  circles: dashed circles of
    radius 1 and 2."""
    taus = sorted(cells)
    shown = [clouds[tau][cell[0]] for tau in taus for cell in cells[tau] if cell]
    lim = 1.04 * max([np.abs(x).max() for x in shown] + [np.abs(iid).max()])
    ncol = len(cells[taus[0]]) + 1
    fig, axes = plt.subplots(len(taus), ncol, figsize=(1.55 * ncol, 1.62 * len(taus)),
                             squeeze=False)

    def panel(ax, x, title, colour=CLOUD_COLOUR, contours=False):
        if contours:
            th = np.linspace(0, 2 * np.pi, 256)
            for r in (1.0, 2.0):
                ax.plot(r * np.cos(th), r * np.sin(th), lw=0.55, color="0.6", ls=(0, (3, 3)))
        ax.scatter(x[:, 0], x[:, 1], s=1.1, lw=0, color=colour)
        ax.set_title(title, fontsize=7.5, pad=2.5)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xticks=[], yticks=[])
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(False)

    for row, tau in enumerate(taus):
        for col, cell in enumerate(cells[tau]):
            if cell is None:
                axes[row, col].set_visible(False)
                continue
            n, title, circles = cell
            panel(axes[row, col], clouds[tau][n], title, contours=circles)
        panel(axes[row, -1], iid, r"iid $\gamma$" if row == 0 else "", colour="0.45")
        axes[row, 0].set_ylabel(rf"$\tau={tau}$")
    save(fig, out, name)


def e1_supp_figures(points, out, t_columns=(0, 0.25, 0.5, 1, 2, 3),
                    n_columns=(0, 1, 2, 5, 10, 30)):
    """The cloud from each d = 2 initial measure, a row per tau, and a last
    column with an iid gamma sample of the same size, for comparison; dashed
    circles of radius 1 and 2 on the first column only.
    e1_supp_<cloud>: a column per time t = n tau (the panel's n in its title).
    e1_supp_by_step_<cloud>: a column per JKO step n (rows then at different
    times n tau)."""
    res = by_key(points, "rho0", "tau")
    for rho0 in sorted({r for r, _ in res}):
        taus = sorted(t for r, t in res if r == rho0)
        clouds = {tau: [np.asarray(c) for c in res[rho0, tau]["clouds"]] for tau in taus}
        n_points = clouds[taus[0]][0].shape[0]
        iid = np.random.default_rng(R.REF_SEED).standard_normal((n_points, 2))

        by_time, by_step = {}, {}
        for row, tau in enumerate(taus):
            steps = [min(round(t / tau), len(clouds[tau]) - 1) for t in t_columns]
            by_time[tau] = [(n, f"$t={t:g}$, $n={n}$" if row == 0 else f"$n={n}$", t == 0)
                            for t, n in zip(t_columns, steps)]
            by_step[tau] = [(n, f"$n={n}$" if row == 0 else "", n == 0)
                            if n < len(clouds[tau]) else None for n in n_columns]
        cloud_panels(clouds, by_time, iid, out, f"e1_supp_{rho0}")
        cloud_panels(clouds, by_step, iid, out, f"e1_supp_by_step_{rho0}")


# =============================================================================
# E2: separation of the points, and cell shapes
# =============================================================================

def add_shape_ratios(ratios, key, row):
    """Add a row's finite cell shape ratios to ratios[key, where, n].

    where is "inner" for the inner 90% of the sites by radius, "outer" for the
    outer 10%.
    """
    if "shape_ratios" not in row:
        return
    ratio = np.array(row["shape_ratios"], float)
    radius = np.array(row["site_radius"], float)
    outer = radius >= np.quantile(radius, 0.9)
    ok = np.isfinite(ratio)
    ratios[key, "inner", row["n"]] += list(ratio[~outer & ok])
    ratios[key, "outer", row["n"]] += list(ratio[outer & ok])


def shape_bins(ratios):
    """40 log-spaced bins, from 1 to the largest ratio (at least 2)."""
    every = np.concatenate([v for v in ratios.values() if v])
    return np.geomspace(1.0, max(every.max(), 2.0), 40)

def e2_figures(points, out):
    """e2_separation: N^{1/d} times the smallest distance between two points,
    median over seeds (band: range over seeds), against t = n tau; a row per d,
    a column per tau, a curve per N.  No theory line: at d >= 2 the packing is
    an assumption, not a proven bound.
    e2_cell_shapes: d = 2, all seeds and N: the shape ratio of each cell
    (largest/smallest singular value of its covariance, 1 = round) at n = 1,
    the step nearest t = 1 and the last (R.shape_steps); a column per tau, a
    row for the inner 90% of the sites and one for the outer 10%."""
    acc = separation_runs(points)
    dims = sorted({k[0] for k in acc})
    sizes = sorted({k[1] for k in acc})
    taus = sorted({k[2] for k in acc})
    colour = dict(zip(sizes, colours(len(sizes))))
    marker = dict(zip(sizes, MARKERS))

    if acc:
        fig, axes = plt.subplots(len(dims), len(taus), squeeze=False, sharex=True,
                                 sharey="row",
                                 figsize=(2.4 * len(taus) + 0.6, 1.9 * len(dims) + 0.5))
        for i, d in enumerate(dims):
            for j, tau in enumerate(taus):
                ax = axes[i, j]
                for n in sizes:
                    if (d, n, tau) not in acc:
                        continue
                    sep = np.array(acc[d, n, tau])
                    t = np.arange(sep.shape[1]) * tau
                    ax.fill_between(t, sep.min(0), sep.max(0), color=colour[n], alpha=0.18,
                                    lw=0)
                    ax.semilogy(t, np.median(sep, axis=0), "-", marker=marker[n], ms=3.5,
                                markevery=max(1, len(t) // 6), color=colour[n],
                                label=rf"$N={n}$")
                if i == 0:
                    ax.set_title(rf"$\tau={tau:g}$")
                if j == 0:
                    ax.set_ylabel(rf"$d={d}$")
                if i == len(dims) - 1:
                    ax.set_xlabel(r"$t=n\tau$")
        fig.supylabel(r"$N^{1/d}\,\min_{i\neq j}\|x_i-x_j\|$", fontsize=9)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
                   ncol=len(sizes), fontsize=7.5)
        save(fig, out, "e2_separation")

    ratios = defaultdict(list)          # (tau, where, step) -> cells
    for p in points:
        if p["args"]["d"] == 2:
            for row in p["result"]:
                add_shape_ratios(ratios, p["args"]["tau"], row)
    if ratios:
        bins = shape_bins(ratios)
        shape_taus = sorted({k[0] for k in ratios})
        fig, axes = plt.subplots(2, len(shape_taus), squeeze=False, sharex=True,
                                 sharey="row", figsize=(2.6 * len(shape_taus), 4.6))
        for j, tau in enumerate(shape_taus):
            steps = sorted({k[2] for k in ratios if k[0] == tau})
            for i, where in enumerate(("inner", "outer")):
                ax = axes[i, j]
                for step, c in zip(steps, colours(len(steps))):
                    # the same labels in every column: the first step, then times
                    label = "first step" if step == 1 else rf"$t={step * tau:.0f}$"
                    if ratios[tau, where, step]:
                        ax.hist(ratios[tau, where, step], bins=bins, histtype="step",
                                lw=1.3, color=c, label=label)
                ax.set_xscale("log")
                ax.axvline(1.0, color="0.4", lw=0.8, ls=":")
                if i == 0:
                    ax.set_title(rf"$\tau={tau:g}$")
            axes[1, j].set_xlabel("cell shape ratio")
        axes[0, 0].set_ylabel("cells\n(inner 90% of the points)")
        axes[1, 0].set_ylabel("cells\n(outer 10% of the points)")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
                   ncol=3, fontsize=7.5)
        save(fig, out, "e2_cell_shapes")


# =============================================================================
# E3: how the plateau scales with dimension
# =============================================================================

def e3_figures(points, out):
    """e3_plateau_vs_dim: the plateau (median of the last 10 distances), mean
    over seeds, against N, one curve per d.  An open marker is a point where no
    step of the plateau window certified for any seed (its cells are
    unbalanced, so its plateau is too high), and is left out of the fit.  Solid thin line: the fit
    c N^{-lambda} (least squares on the plateau itself); dotted, slope -1/(2d)
    (the proven rate's exponent); dashed, slope -1/d (Zador's rate)."""
    from scipy.optimize import curve_fit
    plateaus, certified = defaultdict(list), defaultdict(list)
    for p in points:
        a = p["args"]
        plateaus[a["d"], a["n"]].append(p["result"]["plateau"])
        tail = [r["certified"] for r in p["result"]["rows"][-10:]]
        certified[a["d"], a["n"]].append(np.mean(tail))
    dims = sorted({d for d, _ in plateaus})
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    for colour, mk, d in zip(colours(len(dims)), MARKERS, dims):
        ns = np.array(sorted(n for dd, n in plateaus if dd == d), float)
        mean = np.array([np.mean(plateaus[d, int(n)]) for n in ns])
        limited = np.array([max(certified[d, int(n)]) == 0 for n in ns])
        ax.loglog(ns, mean, "-", color=colour, lw=1.2)
        ax.loglog(ns[~limited], mean[~limited], ls="none", marker=mk, color=colour, ms=4.5)
        ax.loglog(ns[limited], mean[limited], ls="none", marker=mk, ms=7,
                  markerfacecolor="none", markeredgecolor=colour)
        fit_n, fit_m = ns[~limited], mean[~limited]
        label = f"$d={d}$"
        if fit_n.size >= 3:
            (c, lam), _ = curve_fit(lambda x, c, lam: c * x ** -lam, fit_n, fit_m,
                                    p0=(fit_m[0] * fit_n[0] ** 0.1, 0.1))
            grid = np.geomspace(fit_n.min(), fit_n.max(), 200)
            ax.loglog(grid, c * grid ** -lam, "-", color=colour, lw=0.8, alpha=0.9)
            label += rf", $\lambda={lam:.3f}$"
        ax.loglog(ns, mean[0] * (ns / ns[0]) ** (-1 / (2 * d)), ":", color=colour, lw=0.8)
        ax.loglog(ns, mean[0] * (ns / ns[0]) ** (-1 / d), "--", color=colour, lw=0.8,
                  alpha=0.6)
        ax.plot([], [], color=colour, marker=mk, label=label)
    ax.plot([], [], color="0.35", ls=":", label="slope $-1/(2d)$")
    ax.plot([], [], color="0.35", ls="--", label="slope $-1/d$ (Zador)")
    ax.plot([], [], color="0.35", ls="none", marker="o", markerfacecolor="none",
            label="never certified (not fitted)")
    ax.set_xlabel("$N$")
    ax.set_ylabel(r"plateau $W_2(\hat\rho_n,\gamma)$")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2,
               fontsize=7.5)
    save(fig, out, "e3_plateau_vs_dim")
    e3_cell_shapes(points, out)


def e3_cell_shapes(points, out):
    """e3_cell_shapes: every cell's shape ratio (as in e2_cell_shapes), all
    seeds and N pooled, a row per d >= 2, a column for the inner 90% of the
    sites and one for the outer 10%, a curve per step in R.shape_steps."""
    ratios = defaultdict(list)          # (d, where, step) -> cells
    for p in points:
        for row in p["result"]["rows"]:
            add_shape_ratios(ratios, p["args"]["d"], row)
    if not ratios:
        return
    dims = sorted({k[0] for k in ratios})
    steps = sorted({k[2] for k in ratios})
    bins = shape_bins(ratios)
    fig, axes = plt.subplots(len(dims), 2, squeeze=False, sharex=True,
                             figsize=(6.0, 2.0 * len(dims) + 0.6))
    for i, d in enumerate(dims):
        for j, where in enumerate(("inner", "outer")):
            ax = axes[i, j]
            for step, c in zip(steps, colours(len(steps))):
                # the first step, then the time t = n tau of the step
                label = "first step" if step == 1 else rf"$t={step * R.E3_TAU:.0f}$"
                if ratios[d, where, step]:
                    ax.hist(ratios[d, where, step], bins=bins, histtype="step", lw=1.3,
                            color=c, label=label)
            ax.set_xscale("log")
            ax.axvline(1.0, color="0.4", lw=0.8, ls=":")
            if i == 0:
                ax.set_title(f"{where} {'90%' if where == 'inner' else '10%'} "
                             "of the points", fontsize=9)
        axes[i, 0].set_ylabel(f"$d={d}$\ncells")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncol=3, fontsize=7.5)
    for ax in axes[-1]:
        ax.set_xlabel("cell shape ratio")
    save(fig, out, "e3_cell_shapes")


# =============================================================================
# E4: one JKO step at large tau against optimal transport
# =============================================================================

def boundaries(labels, width=0):
    """Where neighbouring pixels belong to different cells, thickened."""
    from scipy.ndimage import binary_dilation
    edge = np.zeros(labels.shape, dtype=bool)
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    edge[1:, :] |= labels[1:, :] != labels[:-1, :]
    return binary_dilation(edge, iterations=width) if width > 0 else edge


def cells_on_grid(x, theta, tau, grid, chunk=50_000):
    return np.concatenate([R.assign(x, theta, grid[i:i + chunk], tau)[0]
                           for i in range(0, len(grid), chunk)])


def e4_figures(points, out, panel_taus=(1.0, 100.0, 1000.0), window=3.0, px=900):
    """e4_cells, a panel per tau: the cells of the optimal transport from gamma
    onto the starting cloud (wide, light grey) and the cells of one JKO step
    read with the potential tau theta (thin, dark); shaded red, where the two
    disagree; grey +, the cloud after one Lloyd step (the OT cells'
    gamma-barycentres); dark dots, the scheme's new cloud.  The legend is
    below the panels."""
    from matplotlib.patches import Patch
    res = {p["args"]["tau"]: p["result"] for p in points}
    lin = np.linspace(-window, window, px)
    gx, gy = np.meshgrid(lin, lin)
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    extent = (-window, window, -window, window)
    jko_colour, ot_colour, diff_colour = colours(1)[0], "0.72", "#e8a0a0"

    def layer(ax, mask, colour):
        ax.imshow(np.where(mask, 1.0, np.nan), extent=extent, origin="lower",
                  cmap=ListedColormap([colour]), interpolation="nearest")

    taus = [t for t in panel_taus if t in res]
    if taus:
        fig, axes = plt.subplots(1, len(taus), figsize=(2.7 * len(taus), 3.35),
                                 squeeze=False)
        for ax, tau in zip(axes[0], taus):
            r = {k: np.asarray(v) for k, v in res[tau].items()
                 if k in ("x0", "x1", "x_lloyd", "theta", "psi")}
            ot = cells_on_grid(r["x0"], r["psi"], 1.0, grid).reshape(gx.shape)
            jko = cells_on_grid(r["x0"], r["theta"], tau, grid).reshape(gx.shape)
            layer(ax, ot != jko, diff_colour)
            layer(ax, boundaries(ot, 3), ot_colour)
            layer(ax, boundaries(jko, 1), jko_colour)
            ax.scatter(*r["x_lloyd"].T, s=30, marker="+", lw=1.0, color="0.45", zorder=3)
            ax.scatter(*r["x1"].T, s=5, marker="o", lw=0, color=jko_colour, zorder=4)
            share = f"{100 * res[tau]['mismatch_mass']:.2g}%"
            ax.set_title(rf"$\tau={tau:g}$" + "\n" + share
                         + r" of $\gamma$ in different cells", fontsize=8)
            ax.set(xlim=(-window, window), ylim=(-window, window), aspect="equal",
                   xticks=[], yticks=[])
            ax.grid(False)
            for side in ax.spines.values():
                side.set_visible(True)
                side.set_color("0.6")
        handles = [ax.plot([], [], color=ot_colour, lw=3)[0],
                   ax.plot([], [], color=jko_colour, lw=1)[0],
                   Patch(color=diff_colour),
                   ax.plot([], [], ls="none", marker="+", ms=6, color="0.45")[0],
                   ax.plot([], [], ls="none", marker="o", ms=2.5, color=jko_colour)[0]]
        labels = ["optimal transport cells", "cells of the step", "different cells",
                  "one Lloyd step", "new cloud of the step"]
        fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=7.5,
                   frameon=False)
        save(fig, out, "e4_cells")


# =============================================================================
# Drawing everything that is on disk
# =============================================================================

FIGURES = {"e1": e1_figures, "e1_supp": e1_supp_figures, "e2": e2_figures, "e3": e3_figures, "e4": e4_figures}


def draw_all(points_dir="results", out="figures", only=None):
    out = Path(out)
    found = {name: R.load_points(name, points_dir) for name in FIGURES}
    for name, draw in FIGURES.items():
        if only and name not in only:
            continue
        if found[name]:
            print(f"{name}: {len(found[name])} points")
            draw(found[name], out)
        else:
            print(f"{name}: no points in {Path(points_dir) / name}, skipped")

    faithful = {name: R.load_points(f"{name}_faithful", points_dir)
                for name in FIGURES if not only or name in only}
    for name, pts in faithful.items():
        if pts:
            print(f"{name} (faithful): {len(pts)} points")
            FIGURES[name](pts, out / "faithful")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Draw the figures from the points sdjko.py wrote.")
    parser.add_argument("only", nargs="*", metavar="EXPERIMENT",
                        help=f"some of {', '.join(FIGURES)} (default: all on disk)")
    parser.add_argument("--points", default="results")
    parser.add_argument("--out", default="figures")
    cli = parser.parse_args()
    unknown = set(cli.only) - set(FIGURES)
    if unknown:
        parser.error(f"unknown experiment(s): {', '.join(sorted(unknown))}")
    draw_all(cli.points, cli.out, cli.only)
