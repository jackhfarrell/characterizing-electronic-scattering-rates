#!/usr/bin/env python3
"""Make the tomographic figure from the compact transport sweeps."""

from __future__ import annotations

import glob
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LogNorm
from matplotlib.ticker import FormatStrFormatter, LogFormatterMathtext, LogLocator


# ------------------------------------------------------------------------------------------
# Figure Configuration
# These are the only knobs I usually touch when adjusting this paper figure.
FIGURE_TEXT_SIZE = 10
FIGURE_TICK_SIZE = 9
REVTeX_TWO_COLUMN_WIDTH_IN = 7.125
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data" / "fig3_tomographic"
PHASE_DATA_DIR = DATA_ROOT / "temp_scaled_transport"
TOMO_DATA_DIR = DATA_ROOT / "tomo_transport"
OUTPUT_PATH = Path(__file__).resolve().parent / "tomographic.png"
SUFFIX = "transport"
N_TOMO_CUTS = 10
BRANCH_INDEX = {"SE": 1, "E": 2, "NE": 3, "N": 4}


plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "font.size": FIGURE_TEXT_SIZE,
        "axes.titlesize": FIGURE_TEXT_SIZE,
        "axes.labelsize": FIGURE_TEXT_SIZE,
        "xtick.labelsize": FIGURE_TICK_SIZE,
        "ytick.labelsize": FIGURE_TICK_SIZE,
        "legend.fontsize": FIGURE_TEXT_SIZE,
    }
)


# ------------------------------------------------------------------------------------------
# Data Helpers
# Load the compact transport files and keep only the current ratios we plot.
def select_equally_spaced(values: np.ndarray, nselect: int) -> np.ndarray:
    if len(values) <= nselect:
        return values
    indices = np.unique(np.rint(np.linspace(0, len(values) - 1, num=nselect)).astype(int))
    return values[indices]


def smooth_curve(values: np.ndarray) -> np.ndarray:
    if values.size < 5:
        return values

    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=float)
    kernel /= np.sum(kernel)
    padded = np.pad(values, (2, 2), mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    smoothed[0] = values[0]
    smoothed[-1] = values[-1]
    return smoothed


def get_phase_subset(rows: list[dict[str, float]], gamma0: float) -> list[dict[str, float]]:
    subset = [row for row in rows if np.isclose(row["gamma_0"], gamma0, rtol=1.0e-12, atol=0.0)]
    return sorted(subset, key=lambda row: row["gamma_ee"])


def load_phase_rows_over_north(data_dir: Path, suffix: str) -> list[dict[str, float]]:
    pattern = str(data_dir / f"*{suffix}.h5")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files matching {pattern}")

    rows: list[dict[str, float]] = []
    for path_str in files:
        with h5py.File(path_str, "r") as h5:
            gamma0 = float(h5.attrs["gamma_0"])
            gamma_ee = float(h5.attrs["gamma_ee"])
            gamma3_ratio = float(h5.attrs["gamma3_ratio"])
            currents = np.asarray(h5["contact_currents"][:], dtype=float)
            north = currents[BRANCH_INDEX["N"]]
            if abs(north) <= np.sqrt(np.finfo(float).eps):
                continue

            rows.append(
                {
                    "gamma_0": gamma0,
                    "gamma_ee": gamma_ee,
                    "gamma3_ratio": gamma3_ratio,
                    "I_SE_over_I_N": currents[BRANCH_INDEX["SE"]] / north,
                    "I_NE_over_I_N": currents[BRANCH_INDEX["NE"]] / north,
                }
            )

    return rows


def load_tomo_rows_over_north(data_dir: Path, suffix: str) -> dict[str, list[dict[str, float]]]:
    pattern = str(data_dir / f"*{suffix}.h5")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files matching {pattern}")

    rows_by_branch = {branch: [] for branch in ("SE", "E", "NE")}
    for path_str in files:
        with h5py.File(path_str, "r") as h5:
            gamma_ee = float(h5.attrs["gamma_ee"])
            gamma3_ratio = float(h5.attrs["gamma3_ratio"])
            currents = np.asarray(h5["contact_currents"][:], dtype=float)
            north = currents[BRANCH_INDEX["N"]]
            if abs(north) <= np.sqrt(np.finfo(float).eps):
                continue

            for branch in rows_by_branch:
                rows_by_branch[branch].append(
                    {
                        "gamma_ee": gamma_ee,
                        "gamma3_ratio": gamma3_ratio,
                        "value": currents[BRANCH_INDEX[branch]] / north,
                    }
                )

    return rows_by_branch


# ------------------------------------------------------------------------------------------
# Drawing Helpers
# The two halves of the figure have different geometry, so they get separate drawers.
def draw_phase_panel(ax, rows: list[dict[str, float]]) -> list[float]:
    gamma0_values = sorted({row["gamma_0"] for row in rows})
    norm = LogNorm(vmin=float(np.min(gamma0_values)), vmax=float(np.max(gamma0_values)))
    cmap = sns.color_palette("flare_r", as_cmap=True)

    for gamma0 in gamma0_values:
        subset = get_phase_subset(rows, gamma0)
        x = np.array([row["I_SE_over_I_N"] for row in subset], dtype=float)
        y = np.array([row["I_NE_over_I_N"] for row in subset], dtype=float)
        ax.plot(x, y, color=cmap(norm(gamma0)), linewidth=1.75, alpha=0.95, zorder=4)
    ax.set_xlabel(r"$I_{\mathrm{SE}}/I_N$", fontsize=FIGURE_TEXT_SIZE, labelpad=2)
    ax.set_ylabel(r"$I_{\mathrm{NE}}/I_N$", fontsize=FIGURE_TEXT_SIZE, labelpad=4)
    ax.tick_params(labelsize=FIGURE_TICK_SIZE)
    ax.grid(True, which="major", alpha=0.18)
    ax.grid(True, which="minor", alpha=0.08)
    ax.text(
        0.36,
        0.08,
        r"$\gamma_{\mathrm{ee}}(T)$",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=FIGURE_TEXT_SIZE,
        color="black",
        zorder=8,
    )
    ax.annotate(
        "",
        xy=(0.415, 0.18),
        xytext=(0.32, 0.105),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops={
            "arrowstyle": "-|>",
            "color": "black",
            "linewidth": 0.65,
            "mutation_scale": 6,
            "shrinkA": 0,
            "shrinkB": 0,
        },
        zorder=8,
    )

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation="vertical", pad=0.03, fraction=0.05)
    cbar.set_label(r"$\xi$", size=FIGURE_TEXT_SIZE, labelpad=2)
    cbar.ax.yaxis.set_label_position("right")
    cbar.ax.yaxis.set_ticks_position("right")
    cbar.ax.tick_params(labelsize=FIGURE_TICK_SIZE, pad=1)
    cbar.locator = LogLocator(base=10.0)
    cbar.formatter = LogFormatterMathtext(base=10.0)
    cbar.update_ticks()
    cbar.solids.set_edgecolor("face")
    cbar.solids.set_linewidth(0.0)
    cbar.solids.set_rasterized(True)
    cbar.ax.set_facecolor(cmap(norm(float(np.min(gamma0_values)))))
    cbar.ax.set_ylim(float(np.min(gamma0_values)), float(np.max(gamma0_values)))
    return gamma0_values


def draw_tomography_panels(axes: list[plt.Axes], cax: plt.Axes, rows_by_branch: dict[str, list[dict[str, float]]], ncuts: int) -> None:
    gamma_ee_all = np.array(sorted({row["gamma_ee"] for row in rows_by_branch["SE"]}), dtype=float)
    gamma_ee_selected = select_equally_spaced(gamma_ee_all, ncuts)

    cmap = sns.color_palette("crest_r", as_cmap=True)
    norm = LogNorm(vmin=float(np.min(gamma_ee_selected)), vmax=float(np.max(gamma_ee_selected)))
    branches = ("SE", "E", "NE")

    for idx, (ax, branch) in enumerate(zip(axes, branches)):
        for gamma_ee in gamma_ee_selected:
            subset = [row for row in rows_by_branch[branch] if np.isclose(row["gamma_ee"], gamma_ee, rtol=1.0e-12, atol=0.0)]
            subset = sorted(subset, key=lambda row: row["gamma3_ratio"])
            x = np.array([row["gamma3_ratio"] for row in subset], dtype=float)
            y = np.array([row["value"] for row in subset], dtype=float)
            y = smooth_curve(y)
            ax.plot(x, y, color=cmap(norm(gamma_ee)), linewidth=1.45, alpha=0.95)

        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10.0))
        ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.grid(True, which="major", alpha=0.16)
        ax.grid(True, which="minor", alpha=0.08)
        ax.set_xlabel(r"$\gamma_3 / \gamma_{\mathrm{ee}}$", fontsize=FIGURE_TEXT_SIZE, labelpad=2)
        ax.set_title(rf"$I_{{\mathrm{{{branch}}}}}/I_N$", pad=10, fontsize=FIGURE_TEXT_SIZE)
        ax.tick_params(labelsize=FIGURE_TICK_SIZE)
        if idx == 0:
            ax.tick_params(labelleft=True)
            ax.set_ylabel(r"$I_\alpha/I_N$", fontsize=FIGURE_TEXT_SIZE, labelpad=12)
        else:
            ax.tick_params(labelleft=False)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = plt.colorbar(sm, cax=cax, orientation="vertical")
    cbar.set_label(r"$\gamma_{\mathrm{ee}}$", size=FIGURE_TEXT_SIZE, labelpad=-7)
    cbar.ax.tick_params(labelsize=FIGURE_TICK_SIZE, pad=1)
    cbar.locator = LogLocator(base=10.0)
    cbar.formatter = LogFormatterMathtext(base=10.0)
    cbar.update_ticks()
    cbar.solids.set_edgecolor("face")
    cbar.solids.set_linewidth(0.0)
    cbar.solids.set_rasterized(True)
    cbar.ax.set_facecolor(cmap(norm(float(np.min(gamma_ee_selected)))))
    cbar.ax.set_ylim(float(np.min(gamma_ee_selected)), float(np.max(gamma_ee_selected)))


# ------------------------------------------------------------------------------------------
# Make The Figure
# Everything below is the hand-tuned paper layout.
# Read the two compact transport sweeps.  The left panel is the temperature
# scaled sweep; the three right panels are the gamma_3 tomography cuts.
phase_rows = load_phase_rows_over_north(PHASE_DATA_DIR, f"_{SUFFIX}")
tomo_rows = load_tomo_rows_over_north(TOMO_DATA_DIR, f"_{SUFFIX}")

fig_width = REVTeX_TWO_COLUMN_WIDTH_IN
fig_height = 2.55
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=False)

# The layout here is deliberately explicit.  It is easier to tweak a paper
# figure when the axes positions are plain numbers instead of layout magic.
phase_height = 0.68
phase_width = phase_height * (fig_height / fig_width)
phase_left = 0.096
phase_bottom = 0.18

ax_phase = fig.add_axes([phase_left, phase_bottom, phase_width, phase_height])
tomo_width = 0.126
tomo_gap = 0.014
tomo_bottom = phase_bottom
tomo_height = phase_height
cax_tomo_width = 0.0125
right_margin = 0.070
cax_tomo_left = 1.0 - right_margin - cax_tomo_width
tomo_right = cax_tomo_left - 0.012
ax_tomo_ne_left = tomo_right - tomo_width
ax_tomo_e_left = ax_tomo_ne_left - tomo_gap - tomo_width
ax_tomo_se_left = ax_tomo_e_left - tomo_gap - tomo_width
ax_tomo_left = fig.add_axes([ax_tomo_se_left, tomo_bottom, tomo_width, tomo_height])
ax_tomo_mid = fig.add_axes([ax_tomo_e_left, tomo_bottom, tomo_width, tomo_height], sharey=ax_tomo_left)
ax_tomo_right = fig.add_axes([ax_tomo_ne_left, tomo_bottom, tomo_width, tomo_height], sharey=ax_tomo_left)
ax_tomo = [ax_tomo_left, ax_tomo_mid, ax_tomo_right]
cax_tomo = fig.add_axes([cax_tomo_left, tomo_bottom, cax_tomo_width, tomo_height])

draw_phase_panel(ax_phase, phase_rows)
phase_x = np.array([row["I_SE_over_I_N"] for row in phase_rows], dtype=float)
phase_y = np.array([row["I_NE_over_I_N"] for row in phase_rows], dtype=float)
ax_phase.set_xlim(np.nanmin(phase_x) - 0.03 * np.ptp(phase_x), np.nanmax(phase_x) + 0.03 * np.ptp(phase_x))
ax_phase.set_ylim(np.nanmin(phase_y) - 0.04 * np.ptp(phase_y), np.nanmax(phase_y) + 0.04 * np.ptp(phase_y))

draw_tomography_panels(ax_tomo, cax_tomo, tomo_rows, N_TOMO_CUTS)

title_y = ax_tomo_left.get_position().y1 + 0.072
for idx, (label, ax) in enumerate(zip(["a)", "b)", "c)", "d)"], [ax_phase, *ax_tomo])):
    bbox = ax.get_position()
    x_offset = 0.030 if idx == 0 else 0.024
    fig.text(bbox.x0 - x_offset, title_y, label, ha="left", va="top", fontsize=FIGURE_TEXT_SIZE)

fig.savefig(OUTPUT_PATH, dpi=240)
fig.savefig(OUTPUT_PATH.with_suffix(".pdf"))
plt.close(fig)

print(f"Wrote {OUTPUT_PATH}")
