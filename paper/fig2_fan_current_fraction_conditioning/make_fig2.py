#!/usr/bin/env python3
"""Make the fan current-fraction figure with the conditioning panels."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FormatStrFormatter, ScalarFormatter
from pypdf import PdfReader, PdfWriter
from scipy.ndimage import gaussian_filter
from scipy.signal import savgol_filter


FIGURE_TEXT_SIZE = 10
FIGURE_TICK_SIZE = 9
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA_PATH = ROOT / "data" / "fig2_fan_current_fraction_conditioning" / "fan_current_fraction_conditioning.npz"
OUTPUT_PATH = HERE / "fan_current_fraction_conditioning.png"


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
# Plot Helpers
# These compact helpers are copied into the figure so the script is self-contained.

def smooth_heatmap(data: np.ndarray, sigma: float = 2.2) -> np.ndarray:
    mask = np.isfinite(data).astype(float)
    filled = np.where(np.isfinite(data), data, 0.0)
    smoothed_values = gaussian_filter(filled, sigma=sigma, mode="nearest")
    smoothed_mask = gaussian_filter(mask, sigma=sigma, mode="nearest")
    return np.divide(smoothed_values, smoothed_mask, out=np.full_like(data, np.nan), where=smoothed_mask > 1.0e-12)


def log_tick_labels(values_log: np.ndarray) -> list[str]:
    labels: list[str] = []
    for value in values_log:
        rounded = int(np.rint(value))
        labels.append(str(rounded) if np.isclose(value, rounded, atol=1.0e-9) else "")
    return labels


def cell_edges(values: np.ndarray) -> np.ndarray:
    if values.size == 1:
        return np.array([values[0] - 0.5, values[0] + 0.5], dtype=float)

    mids = 0.5 * (values[:-1] + values[1:])
    left = values[0] - 0.5 * (values[1] - values[0])
    right = values[-1] + 0.5 * (values[-1] - values[-2])
    return np.concatenate(([left], mids, [right]))


def raster_heatmap(ax, x: np.ndarray, y: np.ndarray, data: np.ndarray, *, cmap, vmin=None, vmax=None):
    masked = np.ma.masked_invalid(data)
    cmap = cmap.copy()
    cmap.set_bad(alpha=0.0)
    return ax.pcolormesh(
        cell_edges(x),
        cell_edges(y),
        masked,
        shading="flat",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
    )


def crop_vertical_whitespace(image_path: str, *, threshold: int = 250, pad_px: int = 10) -> tuple[float, float]:
    image = Image.open(image_path)
    rgb = np.asarray(image.convert("RGB"))
    nonwhite_rows = np.any(np.any(rgb < threshold, axis=2), axis=1)
    if not np.any(nonwhite_rows):
        return 0.0, 0.0

    top = int(np.argmax(nonwhite_rows))
    bottom = int(len(nonwhite_rows) - np.argmax(nonwhite_rows[::-1]))
    top = max(0, top - pad_px)
    bottom = min(image.height, bottom + pad_px)
    image.crop((0, top, image.width, bottom)).save(image_path)
    return top / image.height, (image.height - bottom) / image.height


def crop_pdf_vertically(pdf_path: str, top_frac: float, bottom_frac: float) -> None:
    if top_frac <= 0.0 and bottom_frac <= 0.0:
        return

    reader = PdfReader(pdf_path)
    writer = PdfWriter()
    for page in reader.pages:
        left, bottom = (float(value) for value in page.mediabox.lower_left)
        right, top = (float(value) for value in page.mediabox.upper_right)
        height = top - bottom
        new_bottom = bottom + bottom_frac * height
        new_top = top - top_frac * height
        page.mediabox.lower_left = (left, new_bottom)
        page.mediabox.upper_right = (right, new_top)
        page.cropbox.lower_left = (left, new_bottom)
        page.cropbox.upper_right = (right, new_top)
        writer.add_page(page)

    with open(pdf_path, "wb") as fh:
        writer.write(fh)


def style_colorbar(cbar, label: str, fmt: str):
    cbar.set_label(label, size=FIGURE_TEXT_SIZE, labelpad=4)
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
    cbar.ax.tick_params(labelsize=FIGURE_TICK_SIZE)


def style_horizontal_observable_colorbar(cbar, label: str, data: np.ndarray):
    cbar.set_label(label, size=FIGURE_TEXT_SIZE, labelpad=3)
    finite = np.asarray(data, dtype=float)
    finite = finite[np.isfinite(finite)]
    use_scientific = False
    if finite.size:
        max_abs = float(np.max(np.abs(finite)))
        use_scientific = max_abs >= 1.0e3 or (0.0 < max_abs < 1.0e-2)

    if use_scientific:
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-2, 2))
        cbar.ax.xaxis.set_major_formatter(formatter)
        cbar.ax.xaxis.get_offset_text().set_size(FIGURE_TICK_SIZE)
    else:
        cbar.ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    cbar.ax.tick_params(labelsize=FIGURE_TICK_SIZE, pad=1)
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.xaxis.set_ticks_position("top")


def observable_colorbar_label(branch_name: str) -> str:
    return rf"$I_{{{branch_name}}} / I_N$"


def build_jacobian_metrics(heatmaps: dict[str, np.ndarray], gamma_mr_vals: np.ndarray, gamma_ee_vals: np.ndarray, branch_names: list[str]):
    x_log = np.log10(gamma_mr_vals)
    y_log = np.log10(gamma_ee_vals)
    smoothed = np.stack([smooth_heatmap(heatmaps[name], sigma=2.6) for name in branch_names], axis=0)

    window_length = 5 if x_log.size < 7 or y_log.size < 7 else 7
    polyorder = 3 if window_length > 3 else 2
    dx = float(np.median(np.diff(x_log)))
    dy = float(np.median(np.diff(y_log)))
    dfdx = savgol_filter(smoothed, window_length=window_length, polyorder=polyorder, deriv=1, delta=dx, axis=2, mode="interp")
    dfdy = savgol_filter(smoothed, window_length=window_length, polyorder=polyorder, deriv=1, delta=dy, axis=1, mode="interp")

    shape = smoothed.shape[1:]
    sigma_min = np.full(shape, np.nan)
    condition_number = np.full(shape, np.nan)
    for row in range(shape[0]):
        for col in range(shape[1]):
            jacobian = np.column_stack((dfdx[:, row, col], dfdy[:, row, col]))
            if not np.all(np.isfinite(jacobian)):
                continue
            singular_values = np.linalg.svd(jacobian, compute_uv=False)
            sigma_min[row, col] = singular_values[-1]
            if singular_values[-1] > 1.0e-12:
                condition_number[row, col] = singular_values[0] / singular_values[-1]

    return sigma_min, condition_number


# ------------------------------------------------------------------------------------------
# Figure Assembly
# The layout is deliberately numeric because it is a hand-tuned paper figure.

with np.load(DATA_PATH, allow_pickle=False) as data:
    gamma_mr_vals = np.asarray(data["gamma_mr_vals"], dtype=float)
    gamma_ee_vals = np.asarray(data["gamma_ee_vals"], dtype=float)
    branch_names = [str(name) for name in data["branch_names"]]
    heatmaps = {name: np.asarray(data[f"heatmap_{name}"], dtype=float) for name in branch_names}

x_log = np.log10(gamma_ee_vals)
y_log_full = np.log10(gamma_mr_vals)
valid = y_log_full <= 2.0
y_log = y_log_full[valid]
sigma_min, condition_number = build_jacobian_metrics(heatmaps, gamma_mr_vals, gamma_ee_vals, branch_names)
sigma_min_plot = np.log10(np.clip(sigma_min[:, valid], 1.0e-6, None)).T
condition_plot = np.log10(np.clip(condition_number[:, valid], 1.0, None)).T
fraction_maps = {name: heatmaps[name][:, valid].T for name in branch_names}

fig = plt.figure(figsize=(7.1, 2.70), constrained_layout=False)
gs = GridSpec(2, 4, figure=fig, width_ratios=[1.0, 1.0, 1.0, 0.72], height_ratios=[1.0, 1.0])
axes = [fig.add_subplot(gs[:, col]) for col in range(len(branch_names))]
cond_axes = [fig.add_subplot(gs[0, 3]), fig.add_subplot(gs[1, 3])]
panel_labels = ["a)", "b)", "c)", "d)", "e)"]

fraction_colorbars = []
for idx, (ax, branch_name) in enumerate(zip(axes, branch_names)):
    plot_data = fraction_maps[branch_name]
    image = raster_heatmap(ax, x_log, y_log, plot_data, cmap=sns.color_palette("rocket", as_cmap=True))
    ax.set_xlabel(r"$\log_{10}\gamma_{\mathrm{ee}}$")
    ax.set_xlim(x_log[0], x_log[-1])
    ax.set_ylim(y_log[0], y_log[-1])
    if idx == 0:
        ax.set_ylabel(r"$\log_{10}\gamma_{\mathrm{mr}}$")
    x_ticks = np.arange(np.ceil(x_log[0]), np.floor(x_log[-1]) + 1)
    y_ticks = np.arange(np.ceil(y_log[0]), np.floor(y_log[-1]) + 1)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(log_tick_labels(x_ticks))
    ax.set_yticks(y_ticks)
    if idx == 0:
        ax.set_yticklabels(log_tick_labels(y_ticks))
    else:
        ax.tick_params(labelleft=False)
    cbar = fig.colorbar(image, ax=ax, location="top", pad=0.02, shrink=0.98)
    style_horizontal_observable_colorbar(cbar, observable_colorbar_label(branch_name), plot_data)
    fraction_colorbars.append(cbar)
    ax.text(-0.13, 1.05, panel_labels[idx], transform=ax.transAxes, ha="left", va="bottom", fontsize=FIGURE_TEXT_SIZE, clip_on=False)

cond_colorbars = []
for idx, (ax, panel, label) in enumerate(
    [
        (cond_axes[0], sigma_min_plot, r"$\log_{10}\sigma_{\min}(J)$"),
        (cond_axes[1], condition_plot, r"$\log_{10}\kappa(J)$"),
    ]
):
    image = raster_heatmap(ax, x_log, y_log, panel, cmap=sns.color_palette("mako", as_cmap=True))
    ax.set_xlim(x_log[0], x_log[-1])
    ax.set_ylim(y_log[0], y_log[-1])
    ax.set_ylabel(r"$\log_{10}\gamma_{\mathrm{mr}}$", labelpad=1)
    if idx == 0:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel(r"$\log_{10}\gamma_{\mathrm{ee}}$")
    x_ticks = np.arange(np.ceil(x_log[0]), np.floor(x_log[-1]) + 1)
    y_ticks = np.arange(np.ceil(y_log[0]), np.floor(y_log[-1]) + 1)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(log_tick_labels(x_ticks))
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(log_tick_labels(y_ticks))
    cbar = fig.colorbar(image, ax=ax)
    style_colorbar(cbar, label, "%.1f")
    cond_colorbars.append(cbar)
    ax.text(-0.22, 1.03, panel_labels[len(branch_names) + idx], transform=ax.transAxes, ha="left", va="bottom", fontsize=FIGURE_TEXT_SIZE, clip_on=False)

fig.subplots_adjust(left=0.078, right=0.955, bottom=0.16, top=0.875)

left = 0.078
right = 0.940
fraction_y0 = axes[0].get_position().y0
fraction_y1 = axes[0].get_position().y1
fraction_height = fraction_y1 - fraction_y0
fraction_cbar_height = fraction_colorbars[0].ax.get_position().height
fraction_cbar_gap = 0.012
fraction_gap = 0.038
group_gap = 0.082
cond_cbar_pad = 0.010
cond_cbar_width = cond_colorbars[0].ax.get_position().width
cond_plot_width = 0.082
fraction_width = (right - left - 2 * fraction_gap - group_gap - cond_plot_width - cond_cbar_pad - cond_cbar_width) / 3

for idx, (ax, cbar) in enumerate(zip(axes, fraction_colorbars)):
    x0 = left + idx * (fraction_width + fraction_gap)
    ax.set_position([x0, fraction_y0, fraction_width, fraction_height])
    cbar.ax.set_position([x0, fraction_y1 + fraction_cbar_gap, fraction_width, fraction_cbar_height])

cond_x0 = left + 3 * fraction_width + 2 * fraction_gap + group_gap
cond_gap = 0.12 * fraction_height
cond_height = 0.50 * (fraction_height - cond_gap)
cond_top_y0 = fraction_y0 + cond_height + cond_gap
cond_bottom_y0 = fraction_y0
for ax, cbar, y0 in zip(cond_axes, cond_colorbars, [cond_top_y0, cond_bottom_y0]):
    ax.set_position([cond_x0, y0, cond_plot_width, cond_height])
    cbar.ax.set_position([cond_x0 + cond_plot_width + cond_cbar_pad, y0, cond_cbar_width, cond_height])

fig.savefig(OUTPUT_PATH, dpi=200)
top_frac, bottom_frac = crop_vertical_whitespace(str(OUTPUT_PATH))
pdf_path = os.path.splitext(str(OUTPUT_PATH))[0] + ".pdf"
fig.savefig(pdf_path)
crop_pdf_vertically(pdf_path, top_frac, bottom_frac)
plt.close(fig)

print(f"Wrote {OUTPUT_PATH.with_suffix('.pdf')}")
