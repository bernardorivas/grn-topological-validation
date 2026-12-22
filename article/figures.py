"""Regenerate the vector figures in the article from the saved fits and model equations."""

import argparse
import math
from hashlib import sha256

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.integrate import solve_ivp

from v3.emt.design import FOURTH, THIRD
from v3.matched import ar_roots, cy, iv
from v3.tables import ar_rectangle, load
from v3.trajectories import persistence

from . import OUTPUT, comparison

# SHA-256 digests of the five Matplotlib PDFs included in the article.
REFERENCE = {
    "errors": "38ea1bb2acabdaaa34c6dbc9d7771a5588ee91babb3ad752dcefec6ec3d1c557",
    "markers": "17c7a951d221de29f1883b0543dadd5e3a5b9045b81ac147c845cdc684a3dfff",
    "nullclines": "041e93579004292783191edd003ab725ccc12f3f94a84e9518d10c7c21c34fd5",
    "persistence": "b0e85dfcdb7c2532d273ba528733ef6067d2c7652626a985df0eddbce7c4e2b4",
    "readings": "e0aa39742c45075592871644799a4ffa1d02499d4d3bb0316db44fe649e574c9",
}

BLUE = "#15577A"
RED = "#A73D22"
DARK = "#192A37"
SLATE = "#536475"
SHADE = "#dfe8ed"
# Draw at approximately the final column width, allowing for reduction in TeX.
WIDTH = 6.08
STYLE = {
    "font.size": 10,
    "font.family": "STIXGeneral",
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "pdf.fonttype": 42,
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "axes.labelsize": 10,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.edgecolor": SLATE,
    "axes.labelcolor": DARK,
    "text.color": DARK,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
}


@plt.rc_context(rc=STYLE)
def extrapolation(data):
    """Continue the earlier AR example beyond the sampled interval (Figure 5)."""
    fig, axes = plt.subplots(
        2, 2, figsize=(WIDTH, 3.24), sharex=True, sharey="row", height_ratios=[1, 1.55]
    )
    fig.subplots_adjust(left=0.08, bottom=0.14, right=0.99, top=0.832, hspace=0.2, wspace=0.12)
    styles = [(DARK, (0, (2, 1.6))), (RED, "-"), (BLUE, (0, (6, 2.6)))]
    handles = [Line2D([], [], lw=1.35, color=c, ls=style) for c, style in styles]
    fig.legend(
        handles,
        ["Generator", "Least squares", "WENDy"],
        ncol=3,
        loc="upper center",
        handlelength=3.2,
        frameon=False,
        bbox_to_anchor=(0.52, 1.03),
    )
    for k, sigma in enumerate(("0.2", "0.1")):
        t, curves = persistence(data, sigma, 110, verbose=False)
        assert np.min(curves[:, :, 0]) > 4 and np.min(curves[[0, 2], :, 1]) > 3
        j = np.flatnonzero(curves[1, :, 1] < 3)[0]
        # Both endpoints of the first sampled crossing round to the plotted time.
        crossing = f"{t[j]:.1f}"
        assert f"{t[j - 1]:.1f}" == crossing == ("23.7", "92.7")[k]
        axes[0, k].set_title(rf"({'ab'[k]})  $\sigma={sigma}$", loc="left")
        for dim, ax in enumerate(axes[:, k]):
            ax.set_xlim(0, 110)
            ax.set_xticks([0, 20, 40, 60, 80, 100])
            ax.set_yticks([4, 5, 6] if dim == 0 else [1, 2, 3, 4, 5])
            ax.set_ylim((3.76, 6.54) if dim == 0 else (0.64, 5.94))
            ax.axvspan(0, 20, facecolor=SHADE, lw=0)
            ax.axhline((4, 3)[dim], lw=0.84, color="#82919c")
            for i in (2, 1, 0):
                color, style = styles[i]
                ax.plot(t, curves[i, :, dim], color=color, ls=style, lw=1.35)
            if k == 0:
                ax.set_ylabel(("$x$", "$y$")[dim], rotation=0, labelpad=8, fontsize=12)
        ax.set_xlabel("Time")
        ax.annotate(
            rf"$t\approx {crossing}$",
            xy=(t[j], 3),
            xytext=((50, 57)[k], 2.19),
            ha="center",
            va="center",
            fontsize=10,
            color=RED,
            arrowprops={"arrowstyle": "-", "shrinkB": 2, "color": RED, "lw": 0.84},
        )
    return fig


@plt.rc_context(rc=STYLE)
def errors(data):
    """Plot the 160 primary AR fits and the region radius (Figure 3)."""
    radius = comparison.radius("mixed-2")
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.38), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.118, bottom=0.122, right=0.984, top=0.851, wspace=0.13, hspace=0.35)
    outcomes = [
        ("o", BLUE, True, "Same graph, 4 sinks"),
        ("^", BLUE, True, "Same graph, 3 sinks"),
        ("o", RED, False, "Different graph, 4 sinks"),
        ("^", RED, False, "Different graph, 3 sinks"),
    ]
    handles = [
        Line2D([], [], ls="none", marker=m, ms=5, mec=c, mfc=c if g else "white", mew=0.95)
        for m, c, g, _ in outcomes
    ]
    fig.legend(
        handles,
        [e[-1] for e in outcomes],
        ncol=2,
        loc="upper center",
        frameon=False,
        columnspacing=2,
        handletextpad=0.17,
        bbox_to_anchor=(0.535, 1.012),
        fontsize=9,
    )
    for k, (ax, method) in enumerate(zip(axes.flat, comparison.METHODS)):
        rows = [r for r in data if r["key"] == "mixed-2" and r["method"] == method]
        assert len(rows) == 40 and {r["count"] for r in rows} <= {3, 4}
        assert all(0.0045 < r["E"] < 1.25 and 0.00028 < r["trajectory"] < 0.85 for r in rows)
        ax.set_title(f"({'abcd'[k]})  {method}", loc="left", pad=5)
        ax.set(xscale="log", yscale="log", xlim=(0.0045, 1.25), ylim=(0.00028, 0.85))
        ax.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
        ax.set_yticks([0.001, 0.01, 0.1], ["0.001", "0.01", "0.1"])
        ax.minorticks_off()
        ax.axvline(radius, color=SLATE, lw=0.88, ls=(0, (3, 2.3)))
        if k == 0:
            ax.text(radius * 0.83, 0.26, r"$\rho_{\mathcal{R}}$", ha="right", va="center", fontsize=11)
        if k % 2 == 0:
            ax.set_ylabel(r"$D_{\rm traj}$", labelpad=4, fontsize=11)
        for mark, color, graph, _ in outcomes:
            samples = [r for r in rows if r["graph"] == graph and r["sinks"] == (mark == "o")]
            ax.scatter(
                [r["E"] for r in samples],
                [r["trajectory"] for r in samples],
                facecolors=color if graph else "white",
                edgecolors=color,
                marker=mark,
                s=13 if mark == "o" else 31,
                alpha=0.85 if mark == "o" else 1,
                linewidths=0.84,
                zorder=2 if mark == "o" else 3,
            )
    fig.supxlabel("Parameter error $E$", x=0.55, y=0.005, fontsize=10)
    return fig


@plt.rc_context(rc=STYLE)
def nullclines(data):
    """Plot the earlier AR fit and verified corners in threshold space (Figure 7)."""
    ref, fit, counts = ar_rectangle(data)
    fig = plt.figure(figsize=(WIDTH, 2.23))
    x, y = np.meshgrid(np.linspace(1.55, 6.55, 1001), np.linspace(0.5, 4.85, 871))
    for i, (p, title) in enumerate(zip((ref, fit), ("(a)  Generator", "(b)  Least squares"))):
        ax = fig.add_axes([0.059 + 0.32 * i, 0.218, 0.29, 0.65])
        L, G, T = np.array([v.midpoint() for v in p]).reshape(3, 4)
        dx = L[0] + L[1] + G[0] / (1 + (T[0] / x) ** 17) + G[1] / (1 + (T[1] / y) ** 17) - x
        dy = (L[2] + G[2] / (1 + (x / T[2]) ** 17)) * (L[3] + G[3] / (1 + (T[3] / y) ** 17)) - y
        for f, color, style in [(dx, BLUE, "solid"), (dy, RED, (0, (3, 1.9)))]:
            ax.contour(x, y, f, levels=[0], colors=[color], linestyles=[style], linewidths=1.33)
        roots = cy.mixed_roots(p, refine=True)
        assert sorted(r[2] for r in roots) == sorted(ar_roots(p))
        for X, Y, kind in roots:
            assert 1.55 < X.midpoint() < 6.55 and 0.5 < Y.midpoint() < 4.85
            ax.plot(
                X.midpoint(),
                Y.midpoint(),
                marker="X" if kind == "saddle" else "o",
                ms=6.7 if kind == "saddle" else 5.8,
                mfc="white" if kind == "source" else DARK,
                mec=DARK if kind == "source" else "white",
                mew=0.86,
                zorder=3,
            )
        ax.set(
            xlim=(1.55, 6.55), ylim=(0.5, 4.85), xticks=[2, 3, 4, 5, 6], yticks=[1, 2, 3, 4], xlabel="$x$"
        )
        ax.tick_params(labelleft=(i == 0))
        if i == 0:
            ax.set_ylabel("$y$", rotation=0, labelpad=6)
        ax.set_title(title, loc="left", pad=7)

    ax = fig.add_axes([0.748, 0.218, 0.245, 0.65])
    ax.set_title("(c)  Thresholds", loc="left", pad=7)
    x0, x1 = fit[8].midpoint(), ref[8].midpoint()
    y0, y1 = ref[11].midpoint(), fit[11].midpoint()
    ax.set(xlim=(3.563, 4.044), ylim=(2.957, 3.438))
    ax.set_xticks([x0, x1], [r"$\widehat{T}_{xx}$", "4"])
    ax.set_yticks([y0, y1], ["3", r"$\widehat{T}_{yy}$"])
    ax.set_xlabel(r"$T_{xx}$", fontsize=10, labelpad=1)
    ax.set_ylabel(r"$T_{yy}$", rotation=0, fontsize=10)
    ax.yaxis.set_label_coords(-0.17, 0.5)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, lw=1.45, edgecolor=BLUE, facecolor="#e6eff4"))
    for (x, y), triple in counts.items():
        fitted = x == x0 and y == y1
        c = RED if fitted else DARK
        ax.plot(x, y, marker="s" if fitted else "o", ms=4, mfc=c, mec=c, mew=0.86)
        ax.annotate(
            str(triple),
            (x, y),
            ha="left" if x == x0 else "right",
            va="center",
            xytext=(3 if x == x0 else -3, -12 if y == y1 else 12),
            textcoords="offset points",
            color=c,
            fontsize=8,
        )
    return fig


@plt.rc_context(rc=STYLE)
def markers(data):
    """Compare fitted and generating cutoffs at each of the 48 LS fits (Figure 9)."""
    groups = comparison.markers(data)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.76))
    fig.subplots_adjust(left=0.09, bottom=0.2, right=0.99, top=0.77, wspace=0.36)
    for i, (ax, key, title) in enumerate(
        zip(
            axes,
            ("grounded", "contrast-1", "contrast-2"),
            ("(a)  Reference", "(b)  Contrast 1", "(c)  Contrast 2"),
        )
    ):
        rows = sorted(groups[key])
        x = np.arange(1, len(rows) + 1)
        fitted, original, differs = map(np.asarray, zip(*rows))
        ax.set_title(title, loc="left", pad=6)
        ax.set_yscale("log")
        ax.set_xlim(0.15, len(rows) + 0.85)
        if i == 1:
            ax.set_ylim(0.17, 55)
            ax.set_yticks([0.25, 1, 4, 16], ["0.25", "1", "4", "16"])
        else:
            ax.set_ylim(0.88, 1.90)
            ax.set_yticks([1, 1.2, 1.5, 1.8], ["1", "1.2", "1.5", "1.8"])
        ax.minorticks_off()
        assert len(rows) == 16 and all(
            ax.get_ylim()[0] < y < ax.get_ylim()[1] for y in [*original, *fitted]
        )
        ax.set_xticks([1, 4, 8, 12, 16])
        ax.axhline(1, lw=0.88, ls=(0, (3, 2)), color=SLATE)
        ax.plot(x, original, "_", color=DARK, ms=5.1, mew=1.45, label="Generating cutoff")
        ax.plot(x[~differs], fitted[~differs], "o", color=BLUE, ms=3.55, mew=0.86, label="Same triple")
        ax.plot(x[differs], fitted[differs], "^", color=RED, ms=4, mew=0.86, label="Different triple")
    axes[0].set_ylabel(r"Cutoff $/\,S_{\min}$", labelpad=2)
    fig.supxlabel("Rank by fitted ratio", x=0.54, y=-0.018, fontsize=9.5)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        names[::-1],
        loc="upper center",
        frameon=False,
        ncol=3,
        bbox_to_anchor=(0.50, 1.016),
        handletextpad=0.15,
        columnspacing=1.25,
        fontsize=8.4,
    )
    return fig


@plt.rc_context(rc=STYLE)
def readings():
    """Compare two initial states in the reference and contrast 2 systems (Figure 10)."""
    times = np.linspace(0, 96, 961)
    gamma = np.array([0.9, *[math.log(2) / t for t in (24, 25 / 60, 8, 2.5, 24)]])
    delta = np.array([1 if i in iv.ACTIVATE else -1 for i in range(13)])

    def rhs(t, z, u):
        h = 1 / (1 + (u[19:] / z[list(iv.SOURCE)]) ** (15 * delta))
        a = 1 + u[6:19] * h
        return gamma * (u[:6] * np.array([math.prod(a[q] for q in edges) for edges in iv.INCOMING]) - z)

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.61), sharey=True)
    fig.subplots_adjust(wspace=0.11, left=0.117, right=0.97, top=0.76, bottom=0.208)
    for k, (ax, start, lbl) in enumerate(
        zip(axes, [THIRD, FOURTH], [r"(a)  Initial state $q$", r"(b)  Initial state $p$"])
    ):
        ax.set_title(lbl, loc="left", pad=7)
        ax.axvspan(88, 96, facecolor="#d8e2e9", lw=0)
        for j, (_, _, p) in enumerate(iv.generators()):
            if j == 1:
                continue
            u = np.array([(x.lo + x.hi) / (2 * iv.SCALE) for x in p])

            sol = solve_ivp(
                rhs,
                [0, 96],
                list(map(float, start.split())),
                args=(u,),
                t_eval=times,
                method="DOP853",
                rtol=1e-11,
                atol=1e-13,
            )
            assert sol.success and np.all(sol.y > 0)
            v = sol.y[4, -1]
            expected = [0.173, 0.173] if k == 0 else [0.302, 0.977]
            assert abs(v - expected[j // 2]) < 0.0005
            ax.plot(
                times,
                sol.y[4],
                color=BLUE if j == 0 else RED,
                ls="-" if j == 0 else (0, (4.8, 2.8)),
                lw=1.8 if j == 0 else 1.48,
                label="Reference" if j == 0 else "Contrast 2",
            )
            if k or j == 2:
                label = f"{v:.3f}" if k else f"Both round to {v:.3f}"
                ax.text(
                    84,
                    v + (-0.13 if k and j == 2 else 0.13),
                    label,
                    va="center",
                    ha="right",
                    size=9,
                    color=(BLUE if j == 0 else RED) if k else DARK,
                    weight="normal",
                )
        ax.set(xlim=(0, 96), xticks=[0, 24, 48, 72, 96], xlabel="Time (h)")
        ax.set_ylim(0, 1.06)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    axes[0].set_ylabel("Scaled Zeb1")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Rectangle((0, 0), 1, 1, facecolor="#d8e2e9", lw=0))
    labels.append("Reading window, 88–96 h")
    fig.legend(
        handles,
        labels,
        loc="upper center",
        frameon=False,
        handlelength=3,
        ncol=3,
        fontsize=8.5,
        columnspacing=1.55,
        bbox_to_anchor=(0.535, 1.014),
    )
    return fig


def main(*, check_pdfs=False):
    """Recreate the five numerical PDFs, preserving the two sampling designs."""
    changed = []
    earlier = load()
    matched = comparison.load()
    dest = OUTPUT / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    for name, plot, args in (
        ("errors", errors, (matched,)),
        ("persistence", extrapolation, (earlier,)),
        ("nullclines", nullclines, (earlier,)),
        ("markers", markers, (matched,)),
        ("readings", readings, ()),
    ):
        fig = plot(*args)
        path = dest / (name + ".pdf")
        with plt.rc_context(rc=STYLE):
            fig.savefig(
                path, bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None, "ModDate": None}
            )
        plt.close(fig)
        print(path.name)
        if check_pdfs and sha256(path.read_bytes()).hexdigest() != REFERENCE[name]:
            changed.append(path.name)
    if changed:
        raise RuntimeError(
            f"Bytes differ from the article PDFs for {', '.join(changed)}. "
            "Check plotting and numerical library versions in article/FIGURES.md."
        )
    if check_pdfs:
        print("All five numerical PDFs match the article byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-pdfs",
        action="store_true",
        help="Compare the generated files with the article PDF digests.",
    )
    plt.switch_backend("Agg")
    main(check_pdfs=parser.parse_args().check_pdfs)
