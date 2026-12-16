"""Figures for the Zou et al. (2024) RM3 array reproduction (see zou2024_rm3.py).

    python examples/arrays/plot_zou2024.py results/zou_rm3 [--out docs/assets/arrays]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

SERIES = {"low": "#2a78d6", "mid": "#eb6834", "high": "#1baf7a", "linear": "#6250d6",
          "paper": "#898781"}
LABELS = {"low": "Low (no array effect)", "mid": "Mid (attenuation only)",
          "high": "High (SWAN-coupled)", "linear": "Linear potential flow",
          "paper": "Zou et al. (high)"}
TEXT, MUTED, GRID, SURFACE = "#262625", "#6b6a63", "#e4e3dd", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list(
    "bgr", ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f4b5b0", "#e34948", "#8f1f1e"])
# Zou et al. Table 5 (RM3): array power [MW] and q-factor, high-fidelity model
PAPER = {"array_power": {"low": [0.22, 2.1, 0.42, 0.58], "mid": [0.19, 1.74, 0.33, 0.49],
                         "high": [0.21, 2.02, 0.39, 0.57]},
         "q_factor": {"low": [1, 1, 1, 1], "mid": [0.86, 0.83, 0.79, 0.85],
                      "high": [0.98, 0.96, 0.92, 0.98]}}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def load(root: Path):
    out = []
    for d in sorted(root.glob("ss*")):
        if (d / "summary.json").exists():
            s = json.loads((d / "summary.json").read_text())
            s["dir"] = d
            out.append(s)
    return out


def bars(cases, key, ylabel, fname, outdir, scale=1.0, paper=None, ref_line=None, ylim=None):
    models = [m for m in ("low", "mid", "high", "linear") if all(m in c["models"] for c in cases)]
    n = len(cases)
    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    w = 0.8 / (len(models) + (paper is not None))
    x = np.arange(n)
    for j, m in enumerate(models):
        v = [c["models"][m][key] * scale for c in cases]
        ax.bar(x + (j - (len(models) - 1) / 2) * w, v, w * 0.9, color=SERIES[m], label=LABELS[m],
               edgecolor=SURFACE, linewidth=1)
    if paper is not None:
        idx = [int(c["dir"].name[2:]) - 1 for c in cases]
        ax.scatter(x + (models.index("high") - (len(models) - 1) / 2) * w,
                   [paper["high"][i] for i in idx], marker="D", s=28, color=SERIES["paper"],
                   zorder=5, label=LABELS["paper"], edgecolor=SURFACE, linewidth=1)
    if ref_line is not None:
        ax.axhline(ref_line, color=MUTED, lw=1, ls="--")
    ax.set_xticks(x, [f"SS{c['dir'].name[2:]}\nHs {c['sea_state'][0]} m, Tp {c['sea_state'][1]} s"
                      for c in cases], color=TEXT, fontsize=8.5)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=9.5)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(frameon=False, fontsize=8, ncol=3, labelcolor=TEXT, loc="upper center",
              bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    fig.savefig(outdir / fname, facecolor=SURFACE)
    plt.close(fig)


def fields(cases, outdir):
    hi = [c for c in cases if (c["dir"] / "high_field.npz").exists()]
    if not hi:
        return
    fig, axs = plt.subplots(1, len(hi), figsize=(3.1 * len(hi), 3.4), dpi=150, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    vmax = max(np.nanmax(np.abs(np.load(c["dir"] / "high_field.npz")["disturbance"])) for c in hi)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    for ax, c in zip(axs[0], hi):
        f = np.load(c["dir"] / "high_field.npz")
        im = ax.pcolormesh(f["x"], f["y"], f["disturbance"], cmap=DIVERGING.reversed(), norm=norm,
                           shading="auto", rasterized=True)
        p = np.array(c["positions"])
        ax.scatter(p[:, 0], p[:, 1], s=14, facecolor="none", edgecolor=TEXT, lw=0.9)
        ax.set_aspect("equal")
        ax.set_xlim(p[:, 0].min() - 150, p[:, 0].max() + 550)
        ax.set_ylim(max(p[:, 1].min() - 300, float(np.min(f["y"]))), p[:, 1].max() + 300)
        ax.set_title(f"SS{c['dir'].name[2:]}: Hs {c['sea_state'][0]} m, Tp {c['sea_state'][1]} s",
                     fontsize=9, color=TEXT)
        ax.tick_params(colors=MUTED, labelsize=7)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.set_xlabel("x [m]  (waves travel +x)", fontsize=8, color=MUTED)
    axs[0, 0].set_ylabel("y [m]", fontsize=8, color=MUTED)
    cb = fig.colorbar(im, ax=axs[0].tolist(), shrink=0.8, pad=0.01)
    cb.set_label("Hs reduction vs undisturbed [%]", fontsize=8, color=TEXT)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    fig.savefig(outdir / "disturbance_maps.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--linear", default=None, help="results npz of linear_array_rm3.py (q-factor reference)")
    a = ap.parse_args()
    root = Path(a.root)
    outdir = Path(a.out) if a.out else root
    outdir.mkdir(parents=True, exist_ok=True)
    cases = load(root)
    if a.linear:
        lin = np.load(a.linear)
        for c in cases:
            k = f"ss{c['dir'].name[2:]}_q"
            if k in lin.files:
                c["models"]["linear"] = {"q_factor": float(lin[k])}
    nolin = [dict(c, models={k: v for k, v in c["models"].items() if k != "linear"}) for c in cases]
    bars(nolin, "array_power", "Array mean power [MW]", "array_power.png", outdir, 1e-6,
         paper=PAPER["array_power"])
    bars(cases, "q_factor", "q-factor [-]", "q_factor.png", outdir, paper=PAPER["q_factor"],
         ref_line=1.0, ylim=(0.75, 1.02))
    for c in nolin:
        for m in c["models"].values():
            m["CoV"] = m["quality"]["CoV"]
            m["P2A"] = m["quality"]["P2A"]
    cases = nolin
    bars(cases, "CoV", "Array power CoV [-]", "cov.png", outdir)
    bars(cases, "P2A", "Array peak-to-average ratio [-]", "p2a.png", outdir)
    fields(cases, outdir)
    print("figures written to", outdir)


if __name__ == "__main__":
    main()
