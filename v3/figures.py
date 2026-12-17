"""Regenerate the vector figures in the article from the saved fits and model equations."""

import json
import math

import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.integrate import solve_ivp

from . import OUTPUT, RESULTS
from .tables import ar_rectangle, load, group
from .matched import METHODS, PARAMS, signature, iv, cy, ar_roots
from .emt.design import THIRD, FOURTH, marker_comparison
from .trajectories import persistence

DEST = OUTPUT / "figures"
BLUE = "#00669c"
RED = "#b34212"
DARK = "#222b34"
SLATE = "#536475"
SHADE = "#dfe8ed"
# Draw at approximately the final column width, allowing for reduction in TeX.
WIDTH = 6.08
plt.rcParams.update({"font.size":9, "font.family":"DejaVu Sans", "axes.titlesize":9.5, "axes.titleweight":"bold",
                     "pdf.fonttype":42, "mathtext.fontset":"stix", "axes.linewidth":1.18,
                     "xtick.major.width":1.18, "ytick.major.width":1.18,
                     "axes.labelsize":10, "axes.spines.right":False, "axes.spines.top":False,
                     "axes.edgecolor":SLATE, "axes.labelcolor":DARK, "text.color":DARK,
                     "xtick.color":SLATE, "ytick.color":SLATE,
                     "xtick.labelsize":8, "ytick.labelsize":8, "xtick.major.size":3, "ytick.major.size":3})


def save(fig, name):
    fig.savefig(DEST / (name+".pdf"), bbox_inches="tight", pad_inches=.03,
                metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def toggle():
    fig, axes = plt.subplots(1,2,figsize=(WIDTH,2.42),sharey=True)
    for ax,t,title in zip(axes,[4,6],["(a)  Two sinks in open boxes","(b)  One sink in an open box"]):
        ax.set(xlim=(0,6.1),ylim=(0,6.5),xticks=[0,1,3,5,6], yticks=[0,1,3,4,5,6],xlabel="$x$")
        ax.set_title(title,loc="left")
        ax.axvline(3,color=SLATE,ls=(0,(4,3)),lw=1.19)
        ax.axhline(t,color=SLATE,ls=(0,(4,3)),lw=1.19)
        ax.text(5.97,t+.15,rf"$\theta={t}$",ha="right",va="bottom",fontsize=10)
        ax.text(3.12,2.26,r"$x=3$",rotation=90,color=SLATE)
        high = [[.5,5],[1,5]] if t==4 else [[.5,5],[3,5],[5,1]]
        for path,c in [(high,RED),([[5.5,.5],[5,1]],BLUE)]:
            ax.plot(*np.array(path).T,lw=2,color=c)
            ax.plot(*path[0],marker="o",ms=4.5,mfc="white",mew=1.45,mec=c)
            ax.plot(*path[-1],marker="o",ms=6.5,mfc=c,mec="white",mew=1.17,zorder=4)
        if t==6:
            for x,y,dx,dy in [(1.8,5,.26,0),(4.08,2.84,.11,-.22)]:
                ax.add_patch(FancyArrowPatch((x,y),(x+dx,y+dy),arrowstyle="-|>",mutation_scale=11,lw=1.18,
                                            color=RED,shrinkA=0,shrinkB=0))
        ax.text(4.22,.56,"$(5,1)$",fontsize=10,ha="center",color=BLUE)
        if t==4:
            ax.text(1.1,5.35,"$(1,5)$",fontsize=10,ha="center",color=RED)
    axes[0].set_ylabel("$y$",rotation=0,labelpad=8)
    fig.subplots_adjust(wspace=.1)
    save(fig,"toggle")


def vertex(ax, point, degree, size=157):
    """A single nonzero rank, labeled by its degree."""
    ax.scatter(*point, s=size, facecolor=[BLUE, SHADE, DARK][degree],
               edgecolor=[BLUE, SLATE, DARK][degree], lw=1.18, zorder=3)
    ax.text(*point, str(degree), ha="center", va="center", fontsize=8.5,
            color=DARK if degree == 1 else "white", zorder=4)


def radii():
    """Separate the metric on comparisons from the nine discrete toggle regions."""
    fig, (ax, cells) = plt.subplots(1, 2, figsize=(WIDTH, 2.54), width_ratios=[1, 1.17])
    fig.subplots_adjust(left=.09, right=.99, bottom=.20, top=.89, wspace=.44)
    ax.set_title("(a)  The region radius", loc="left", pad=7)
    ax.set(xlim=(-.84, 1.16), ylim=(-1.16, .84), aspect="equal")
    ax.set_xticks([-.5, 0, .5, 1], ["−0.5", "0", "0.5", "1"])
    ax.set_yticks([-1, -.5, 0, .5], ["−1", "−0.5", "0", "0.5"])
    ax.set_xlabel(r"$\Delta\log p\,/\,m$", fontsize=11, labelpad=1)
    ax.set_ylabel(r"$\Delta\log T\,/\,m$", fontsize=11, labelpad=1)
    ax.add_patch(Rectangle((-.5, -.5), 1, 1, lw=1.35, ec=BLUE, fc="#e6eff4"))
    ax.plot([-.16, 1.16], [-1.16, .16], ls=(0, (4, 2.4)), lw=1.4, color=RED)
    ax.plot([0, .5], [0, -.5], color=DARK, lw=1.25)
    ax.plot(0, 0, "o", color=DARK, ms=4, mew=1.2)
    ax.plot(.5, -.5, "o", ms=5.4, mfc="white", mec=RED, mew=1.5)
    ax.text(0, .25, r"$\widehat{p}<\widehat{T}$", ha="center", va="center", fontsize=11, color=BLUE)
    ax.text(.76, -.86, r"$\widehat{p}>\widehat{T}$", ha="center", va="center", fontsize=11, color=RED)
    ax.annotate(r"$\widehat{p}=\widehat{T}$", xy=(1.04, .04), xytext=(.80, .38), ha="center",
                fontsize=10.5, color=RED, arrowprops=dict(arrowstyle="-", lw=1.2, color=RED))

    cells.set_title("(b)  The nine toggle regions", loc="left", pad=7)
    cells.set(xlim=(0, 3), ylim=(0, 3))
    for spine in cells.spines.values():
        spine.set_visible(True)
    cells.tick_params(length=0, pad=4)
    cells.set_xticks([.5, 1.5, 2.5], ["Below", "Between", "Above"])
    cells.set_yticks([.5, 1.5, 2.5], ["Below", "Between", "Above"])
    cells.set_xlabel(r"$T_x$ relative to $L_x,U_x$", fontsize=9.2, labelpad=3)
    cells.set_ylabel(r"$T_y$ relative to $L_y,U_y$", fontsize=9.2, labelpad=3)
    for i in (1, 2):
        cells.axhline(i, lw=1.18, color="#99a8b2")
        cells.axvline(i, lw=1.18, color="#99a8b2")
    cells.add_patch(Rectangle((2, 0), 1, 1, color="#dce7ed", lw=0))
    for x in (.5, 1.5, 2.5):
        for y in (.5, 1.5, 2.5):
            if x != 1.5 or y != 1.5:
                vertex(cells, (x, y), 0, 122)
    apex = (1.5, 1.79)
    vertex(cells, apex, 1, 122)
    for sink in ((1.22, 1.21), (1.78, 1.21)):
        cells.add_patch(FancyArrowPatch(apex, sink, arrowstyle="-|>", color=DARK, lw=1.25,
                                       mutation_scale=9, shrinkA=6.5, shrinkB=6.5))
        vertex(cells, sink, 0, 122)
    save(fig, "radii")


def extrapolation(data, *, verbose=False):
    """Return the two same-start AR comparisons in Figure 3."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.24), sharex=True, sharey="row",
                             height_ratios=[1, 1.55])
    fig.subplots_adjust(left=.08, bottom=.14, right=.99, top=.832, hspace=.2, wspace=.12)
    styles = [(DARK, (0, (2, 1.6))), (RED, "-"), (BLUE, (0, (6, 2.6)))]
    handles = [Line2D([], [], lw=1.55, color=c, ls=style) for c, style in styles]
    fig.legend(handles, ["Generator", "Least squares", "JointWENDy"], ncol=3,
               loc="upper center", handlelength=3.2, frameon=False, bbox_to_anchor=(.52, 1.03))
    for k, sigma in enumerate(("0.2", "0.1")):
        t, curves = persistence(data, sigma, 110, verbose=verbose)
        assert np.min(curves[:, :, 0]) > 4 and np.min(curves[[0, 2], :, 1]) > 3
        j = np.flatnonzero(curves[1, :, 1] < 3)[0]
        # Both endpoints of the first sampled crossing round to the plotted time.
        crossing = f"{t[j]:.1f}"
        assert f"{t[j-1]:.1f}" == crossing == ("23.7", "92.7")[k]
        axes[0, k].set_title(rf"({'ab'[k]})  $\sigma={sigma}$", loc="left")
        for dim, ax in enumerate(axes[:, k]):
            ax.set_xlim(0, 110)
            ax.set_xticks([0, 20, 40, 60, 80, 100])
            ax.set_yticks([4, 5, 6] if dim == 0 else [1, 2, 3, 4, 5])
            ax.set_ylim((3.76, 6.54) if dim == 0 else (.64, 5.94))
            ax.axvspan(0, 20, facecolor=SHADE, lw=0)
            ax.axhline((4, 3)[dim], lw=1.18, color="#82919c")
            for i in (2, 1, 0):
                color, style = styles[i]
                ax.plot(t, curves[i, :, dim], color=color, ls=style, lw=1.55)
            if k == 0:
                ax.set_ylabel(("$x$", "$y$")[dim], rotation=0, labelpad=8, fontsize=12)
        ax.set_xlabel("Time")
        ax.annotate(rf"$t\approx {crossing}$", xy=(t[j], 3), xytext=((50, 57)[k], 2.19),
                    ha="center", va="center", fontsize=10, color=RED,
                    arrowprops=dict(arrowstyle="-", shrinkB=2, color=RED, lw=1.18))
    return fig


def agreement_counts(ax, rows):
    """Rows indicate graph agreement and columns indicate Hill count agreement."""
    ax.set(xlim=(0, 2.7), ylim=(-.4, 2.64))
    ax.axis("off")
    ax.text(1.73, 2.35, "Hill count", fontsize=8.5, weight="bold", ha="center")
    ax.text(.04, .7, "Graph", fontsize=8.5, rotation=90, va="center", ha="center", weight="bold")
    for j, tag in enumerate(["Yes", "No"]):
        ax.text(1.33 + .8*j, 1.73, tag, ha="center", fontsize=8)
        ax.text(.82, 1.10 - .79*j, tag, ha="right", va="center", fontsize=8)
    for graph in (0, 1):
        for count in (0, 1):
            x, y = 2.13 - .8*count, .31 + .79*graph
            n = sum(r["graph"] == graph and r["correct"] == count for r in rows)
            color = ("#e0edf4" if graph else "#faeae0") if n else "#f2f4f5"
            ax.add_patch(Rectangle((x-.385, y-.375), .77, .75, facecolor=color, lw=0))
            ax.text(x, y, str(n), fontsize=9.4, weight="bold", ha="center", va="center",
                    color=DARK if n else SLATE)


def errors(data):
    fig = plt.figure(figsize=(WIDTH, 4.74))
    radius = min(map(abs, signature("mixed-2", PARAMS["mixed-2"])[1])) / 2
    outcomes = [("o", BLUE, 1, "Both"), ("^", BLUE, 1, "Graph only"),
                ("o", RED, 0, "Count only"), ("^", RED, 0, "Neither")]
    handles = [Line2D([], [], ls="none", marker=m, ms=5, mec=c, mfc=c if g else "white", mew=1.18)
               for m, c, g, _ in outcomes]
    fig.legend(handles, [e[-1] for e in outcomes], ncol=4, loc="upper center", frameon=False,
               columnspacing=1.65, handletextpad=.25, bbox_to_anchor=(.50, 1.012))
    for k, (method, name) in enumerate(zip(METHODS, ("Least squares", "JointWENDy", "PINN"))):
        rows = group(data, "mixed-2", method)
        assert len(rows) == 80
        assert all(.005 < r["error"] < 23 and .00032 < r["rms"] < .94 for r in rows)
        assert all((r["error"] < radius) == r["inside"] for r in rows)
        y0 = .705 - k*.293
        ax = fig.add_axes([.117, y0, .565, .189])
        ax.set_title(f"({'abc'[k]})  {name}", loc="left", pad=4)
        ax.set(xscale="log", yscale="log", xlim=(.005, 23), ylim=(.00032, .94))
        ax.set_xticks([.01, .1, 1, 10], ["0.01", "0.1", "1", "10"])
        ax.set_yticks([.001, .01, .1], ["0.001", "0.01", "0.1"])
        ax.minorticks_off()
        ax.axvline(radius, color=SLATE, lw=1.2, ls=(0, (3, 2.3)))
        if k == 0:
            ax.text(radius*.81, .3, rf"$\rho_{{\mathcal{{R}}}}\approx {radius:.5f}$",
                    ha="right", va="center", fontsize=9.4)
        if k == 1:
            ax.set_ylabel(r"$D_{\rm traj}$", labelpad=4, fontsize=11)
        if k == 2:
            ax.set_xlabel(r"Parameter error $E$")
        for mark, color, graph, _ in outcomes:
            samples = [r for r in rows if r["graph"] == graph and r["correct"] == (mark == "o")]
            ax.scatter([r["error"] for r in samples], [r["rms"] for r in samples],
                       facecolors=color if graph else "none", edgecolors=color, marker=mark,
                       s=14 if mark == "o" else 22, alpha=.84, linewidths=1.18, zorder=2 if mark == "o" else 3)
        if k == 2:
            rare, = [r for r in rows if r["graph"]]
            assert not rare["correct"]
            x, y = rare["error"], rare["rms"]
            ax.annotate("Only graph match", xy=(x, y), xytext=(.067, .2), ha="right", va="center",
                        fontsize=8, arrowprops=dict(arrowstyle="-", color=DARK, lw=1.18, shrinkB=3))
            ax.plot(x, y, "^", ms=6.8, color=BLUE, mec="white", mew=1.18, zorder=4)
        agreement_counts(fig.add_axes([.715, y0-.007, .27, .218]), rows)
    save(fig, "errors")


def orders():
    graphs=json.loads((RESULTS/"graphs.json").read_text())["mixed-2"]
    fig, axes=plt.subplots(1,2,figsize=(WIDTH,2.16))
    for ax,i,lbl in zip(axes,["712","1492"],["(a)   Generator and LS","(b)   JointWENDy"]):
        ax.set_title(lbl,loc="center")
        spec=graphs[i]
        ranks={int(v):t for v,t in spec["ranks"].items()}
        # Shared layout of the two diagrams, with one extra zero-rank vertex.
        core=([42,16,35,23,37,13,21,0,4] if i=="712" else [49,14,36,19,38,6,16,0,4])
        pos=dict(zip(core,[(0,0),(0,1),(1.45,0),(0,-1),(-1.45,0),
                           (1.45,1),(1.45,-1),(-1.45,-1),(-1.45,1)],strict=True))
        if i=="712":
            pos[5]=(-.86,.53)
        assert set(ranks)==set(pos)
        ax.set(xlim=(-1.85,1.85),ylim=(-1.29,1.29))
        ax.axis("off")
        for a,b in spec["arrows"]:
            highlight = b == 5 or a == 5 or b == 4
            c = RED if highlight else SLATE
            ax.add_patch(FancyArrowPatch(pos[a],pos[b],arrowstyle="-|>",shrinkA=7.6,shrinkB=7.6,
                                        mutation_scale=10.3,linewidth=1.95 if highlight else 1.25,color=c))
        for v,p in pos.items():
            label=ranks[v]
            if not any(label):
                ax.scatter(*p,s=132,facecolor="white",edgecolor=RED,lw=1.85,zorder=3)
            else:
                assert sum(label) == 1
                vertex(ax, p, label.index(1))
    fig.subplots_adjust(wspace=.05,left=0,right=1,bottom=.025,top=.85)
    save(fig,"orders")


def nullclines(data):
    """Plot the state planes and the verified corners in threshold space."""
    ref, fit, counts = ar_rectangle(data)
    fig = plt.figure(figsize=(WIDTH, 2.23))
    x, y = np.meshgrid(np.linspace(1.55, 6.55, 1001), np.linspace(.5, 4.85, 871))
    for i, (p, title) in enumerate(zip((ref, fit), ("(a)  Generator", "(b)  Least squares"))):
        ax = fig.add_axes([.059 + .32*i, .218, .29, .65])
        L, G, T = np.array([v.midpoint() for v in p]).reshape(3, 4)
        dx = L[0] + L[1] + G[0]/(1+(T[0]/x)**17) + G[1]/(1+(T[1]/y)**17) - x
        dy = (L[2]+G[2]/(1+(x/T[2])**17))*(L[3]+G[3]/(1+(T[3]/y)**17)) - y
        for f, color, style in [(dx, BLUE, "solid"), (dy, RED, (0, (3, 1.9)))]:
            ax.contour(x, y, f, levels=[0], colors=[color], linestyles=[style], linewidths=1.33)
        roots = cy.mixed_roots(p, refine=True)
        assert sorted(r[2] for r in roots) == sorted(ar_roots(p))
        for X, Y, kind in roots:
            assert 1.55 < X.midpoint() < 6.55 and .5 < Y.midpoint() < 4.85
            ax.plot(X.midpoint(), Y.midpoint(), marker="X" if kind == "saddle" else "o",
                    ms=6.7 if kind == "saddle" else 5.8, mfc="white" if kind == "source" else DARK,
                    mec=DARK if kind == "source" else "white", mew=1.18, zorder=3)
        ax.set(xlim=(1.55, 6.55), ylim=(.5, 4.85), xticks=[2, 3, 4, 5, 6], yticks=[1, 2, 3, 4], xlabel="$x$")
        ax.tick_params(labelleft=(i == 0))
        if i == 0:
            ax.set_ylabel("$y$", rotation=0, labelpad=6)
        ax.set_title(title, loc="left", pad=7)

    ax = fig.add_axes([.748, .218, .245, .65])
    ax.set_title("(c)  Thresholds", loc="left", pad=7)
    x0, x1 = fit[8].midpoint(), ref[8].midpoint()
    y0, y1 = ref[11].midpoint(), fit[11].midpoint()
    ax.set(xlim=(3.563, 4.044), ylim=(2.957, 3.438))
    ax.set_xticks([x0, x1], [r"$\widehat{T}_{xx}$", "4"])
    ax.set_yticks([y0, y1], ["3", r"$\widehat{T}_{yy}$"])
    ax.set_xlabel(r"$T_{xx}$", fontsize=10, labelpad=1)
    ax.set_ylabel(r"$T_{yy}$", rotation=0, fontsize=10)
    ax.yaxis.set_label_coords(-.17, .5)
    ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, lw=1.45, edgecolor=BLUE, facecolor="#e6eff4"))
    for (x, y), triple in counts.items():
        fitted = x == x0 and y == y1
        c = RED if fitted else DARK
        ax.plot(x, y, marker="s" if fitted else "o", ms=4, mfc=c, mec=c, mew=1.18)
        ax.annotate(str(triple), (x, y), ha="left" if x == x0 else "right", va="center",
                    xytext=(3 if x == x0 else -3, -12 if y == y1 else 12),
                    textcoords="offset points", color=c, fontsize=8)
    save(fig, "nullclines")


def emt_network():
    """Draw each edge of the EMT model, separating reciprocal repressions."""
    fig = plt.figure(figsize=(2.72, 2.3))
    ax = fig.add_axes([0,0,1,1], xlim=(0,196), ylim=(0,166))
    ax.axis("off")
    # Nodes and arrow endpoints are in points in the unscaled drawing.
    nodes = [(43,151,42,r"TGF$\beta$"), (103,105,49,"miR200"), (43,58,42,"Snail1"),
             (167,151,40,"Ovol2"), (167,58,40,"Zeb1"), (103,14,49,"miR34a")]
    edges = [
        ((88,115),(55,135)), ((146,151),(68,151)), ((55,68),(84,89)),
        ((147,64),(110,89)), ((21,63),(16,53)), ((83,24),(47,42)),
        ((43,141),(43,71)), ((166,68),(166,137)), ((124,95),(154,74)),
        ((181,141),(181,72)), ((65,58),(144,58)), ((61,48),(97,30)),
        ((157,48),(122,30))]
    assert len(edges) == len(iv.SOURCE)
    targets = {e:i for i,group in enumerate(iv.INCOMING) for e in group}
    def nearest(x):
        return min(range(len(nodes)), key=lambda j: np.linalg.norm(x - nodes[j][:2]))
    for e,(a,b) in enumerate(edges):
        a,b = np.asarray(a), np.asarray(b)
        assert nearest(a) == iv.SOURCE[e] and nearest(b) == targets[e]
        c = RED if e == 3 else BLUE if e == 10 else SLATE
        width = 2.05 if e in (3,10) else 1.3
        if e in iv.ACTIVATE:
            ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>", mutation_scale=10,
                                        shrinkA=0,shrinkB=0,color=c,lw=width))
            continue
        if e == 4:
            t = np.linspace(0,1,80)[:,None]
            curve = (1-t)**3*a + 3*t*(1-t)**2*[0,82] + 3*t**2*(1-t)*[0,34] + t**3*b
            ax.plot(*curve.T,c=c,lw=width)
            direction = b - curve[-2]
        else:
            ax.plot(*np.array([a,b]).T,c=c,lw=width)
            direction = b-a
        u = 3.5*np.array([-direction[1],direction[0]])/np.linalg.norm(direction)
        ax.plot(*np.array([b-u,b+u]).T,c=c,lw=width+.45)
    for x,y,w,label in nodes:
        ax.add_patch(FancyBboxPatch((x-w/2,y-9.5),w,19,boxstyle="round,pad=0,rounding_size=3",
                                    facecolor="#f0f4f7",edgecolor=SLATE,lw=1.26))
        ax.text(x,y,label,va="center",ha="center",fontsize=10.5,color=DARK)
    ax.text(91,63,"10 (C1)",ha="center",color=BLUE,weight="bold",fontsize=8.5)
    ax.text(122,70.7,"3 (C2)",ha="center",va="center",rotation=-36,color=RED,weight="bold",fontsize=8.5)
    save(fig,"emt-network")


def markers():
    """One pair per fitted system, ordered by the fitted cutoff relative to the lowest eligible S."""
    groups = marker_comparison()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.65), width_ratios=(1.30, 1, 1))
    fig.subplots_adjust(left=.09, bottom=.2, right=.99, top=.77, wspace=.34)
    for i, (ax, key, title) in enumerate(zip(axes, ("grounded", "contrast-1", "contrast-2"),
                                             ("(a)  Reference", "(b)  Contrast 1", "(c)  Contrast 2"))):
        rows = sorted(groups[key])
        x = np.arange(1, len(rows)+1)
        fitted, original, differs = map(np.asarray, zip(*rows))
        ax.set_title(title, loc="left", pad=6)
        ax.set_yscale("log")
        ax.set_xlim(.15, len(rows)+.85)
        if i == 1:
            ax.set_ylim(.1, 205)
            ax.set_yticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        else:
            ax.set_ylim(.86, 2.47)
            ax.set_yticks([1, 1.25, 1.5, 2], ["1", "1.25", "1.5", "2"])
        ax.minorticks_off()
        ax.set_xticks([1, 10, len(rows)] if i else [1, 10, 20, 30])
        ax.axhline(1, lw=1.2, ls=(0, (3, 2)), color=SLATE)
        ax.plot(x, original, "_", color=DARK, ms=3.9, mew=1.45, label="Generating cutoff")
        ax.plot(x[~differs], fitted[~differs], "o", color=BLUE, ms=3.1, mew=1.18, label="Same triple")
        ax.plot(x[differs], fitted[differs], "^", color=RED, ms=4, mew=1.18, label="Different triple")
    axes[0].set_ylabel(r"Cutoff $/\,S_{\min}$", labelpad=2)
    fig.supxlabel("Rank by fitted ratio", x=.54, y=-.018, fontsize=9.5)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], names[::-1],
               loc="upper center", frameon=False, ncol=3, bbox_to_anchor=(.50, 1.016),
               handletextpad=.15, columnspacing=1.25, fontsize=8.4)
    save(fig, "markers")


def readings():
    times=np.linspace(0,96,961)
    gamma=np.array([.9,*[math.log(2)/t for t in (24,25/60,8,2.5,24)]])
    delta=np.array([1 if i in iv.ACTIVATE else -1 for i in range(13)])
    fig, axes=plt.subplots(1,2,figsize=(WIDTH,2.61),sharey=True)
    fig.subplots_adjust(wspace=.11,left=.117,right=.97,top=.76,bottom=.208)
    for k,(ax,start,lbl) in enumerate(zip(axes,[THIRD,FOURTH],["(a)  Third preparation","(b)  Fourth preparation, "+r"$p$"])):
        ax.set_title(lbl,loc="left",pad=7)
        ax.axvspan(88,96,facecolor="#d8e2e9",lw=0)
        for j,(_,_,p) in enumerate(iv.generators()):
            if j==1:
                continue
            u=np.array([(x.lo+x.hi)/(2*iv.SCALE) for x in p])
            def rhs(t,z):
                h=1/(1+(u[19:]/z[list(iv.SOURCE)])**(15*delta))
                a=1+u[6:19]*h
                return gamma*(u[:6]*np.array([math.prod(a[q] for q in edges) for edges in iv.INCOMING])-z)
            sol=solve_ivp(rhs,[0,96],list(map(float,start.split())),t_eval=times,method="DOP853",rtol=1e-11,atol=1e-13)
            assert sol.success and np.all(sol.y>0)
            v=sol.y[4,-1]
            expected=[.173,.173] if k==0 else [.302,.977]
            assert abs(v-expected[j//2])<.0005
            ax.plot(times,sol.y[4],color=BLUE if j==0 else RED,ls="-" if j==0 else (0,(4.8,2.8)),
                    lw=2.12 if j==0 else 1.72,label="Reference" if j==0 else "Contrast 2")
            print(lbl,j,"Z at hour 96",v)
            if k or j==2:
                label=f"{v:.3f}" if k else f"Both round to {v:.3f}"
                ax.text(84,v+(-.13 if k and j==2 else .13),label,va="center",ha="right",size=9,
                        color=(BLUE if j==0 else RED) if k else DARK,weight="bold")
        ax.set(xlim=(0,96),xticks=[0,24,48,72,96],xlabel="Time (h)")
        ax.set_ylim(0,1.06)
        ax.set_yticks([0,.25,.5,.75,1],["0","0.25","0.5","0.75","1"])
    axes[0].set_ylabel("Scaled Zeb1")
    handles, labels=axes[0].get_legend_handles_labels()
    handles.append(Rectangle((0,0),1,1,facecolor="#d8e2e9",lw=0))
    labels.append("Reading window, 88–96 h")
    fig.legend(handles,labels,loc="upper center",frameon=False,handlelength=3,ncol=3,
               fontsize=8.5,columnspacing=1.55,bbox_to_anchor=(.535,1.014))
    save(fig,"readings")

if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    data = load()
    toggle()
    radii()
    save(extrapolation(data, verbose=True), "persistence")
    errors(data)
    orders()
    nullclines(data)
    emt_network()
    markers()
    readings()
