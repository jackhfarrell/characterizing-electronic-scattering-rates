#!/usr/bin/env python3
"""Make the fan schematic panel from the mesh-native current preview."""

from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib import patches
from matplotlib.path import Path as MplPath
from matplotlib.tri import Triangulation
from scipy.spatial import cKDTree


# ------------------------------------------------------------------------------------------
# Figure Configuration
# A compact single-column schematic, tuned by hand for the paper.
REVTEX_COLUMN_WIDTH_IN = 3.375
SCHEMATIC_XLIM = (-0.38, 0.98)
SCHEMATIC_YLIM = (-0.84, 0.84)
SCHEMATIC_HEIGHT_IN = REVTEX_COLUMN_WIDTH_IN * (
    (SCHEMATIC_YLIM[1] - SCHEMATIC_YLIM[0]) / (SCHEMATIC_XLIM[1] - SCHEMATIC_XLIM[0])
)
FIGURE_TEXT_SIZE = 10.0
DIMENSION_TEXT_SIZE = 10.0
CAPTION_TEXT_SIZE = 8.0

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
    }
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PREVIEW_PATH = PROJECT_ROOT / "data" / "fig1_fan_schematic" / "fan_hydro_preview.h5"


# ------------------------------------------------------------------------------------------
# Data Loading
# The preview file stores the current field directly on the unstructured mesh.
def load_mesh_native_current(path: Path):
    with h5py.File(path, "r") as h5:
        x = np.asarray(h5["x"][:], dtype=float)
        y = np.asarray(h5["y"][:], dtype=float)
        triangles = np.asarray(h5["triangles"][:], dtype=int)
        if triangles.ndim == 2 and triangles.shape[0] == 3 and triangles.shape[1] != 3:
            triangles = triangles.T
        jx = np.asarray(h5["jx"][:], dtype=float)
        jy = np.asarray(h5["jy"][:], dtype=float)
    return x, y, triangles, jx, jy, np.sqrt(jx**2 + jy**2)


# ------------------------------------------------------------------------------------------
# Drawing Utilities
# These are just small drawing conveniences for the fan outline and labels.
def clip_artist_to_boundary(artist, boundary, ax):
    clip_path = patches.Polygon(boundary, closed=True, transform=ax.transData)
    artist.set_clip_path(clip_path)
    return artist


def draw_contact(ax, point_a, point_b, outward, *, pad_length=0.032, pad_width_scale=1.24):
    a = np.array(point_a, dtype=float)
    b = np.array(point_b, dtype=float)
    tangent = b - a
    width = np.linalg.norm(tangent)
    tangent /= width
    normal = np.array(outward, dtype=float)
    normal /= np.linalg.norm(normal)

    pad_width = pad_width_scale * width
    contact_mid = 0.5 * (a + b)
    inner_left = contact_mid - 0.5 * pad_width * tangent
    inner_right = contact_mid + 0.5 * pad_width * tangent
    outer_right = inner_right + pad_length * normal
    outer_left = inner_left + pad_length * normal

    ax.add_patch(
        patches.Polygon(
            np.array([inner_left, inner_right, outer_right, outer_left]),
            closed=True,
            facecolor="white",
            edgecolor="black",
            linewidth=0.7,
            joinstyle="miter",
            zorder=3,
        )
    )


def draw_dimension(
    ax,
    point_a,
    point_b,
    label,
    *,
    offset=0.0,
    label_offset=0.042,
    label_side=1,
    label_xy=None,
    fontsize=DIMENSION_TEXT_SIZE,
    show_extensions=True,
):
    a = np.array(point_a, dtype=float)
    b = np.array(point_b, dtype=float)
    tangent = b - a
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])

    arrow_a = a + offset * normal
    arrow_b = b + offset * normal

    if offset != 0.0 and show_extensions:
        sign = np.sign(offset)
        ext_gap = 0.005
        ext_over = 0.012
        for edge_pt, arrow_pt in ((a, arrow_a), (b, arrow_b)):
            start = edge_pt + ext_gap * sign * normal
            end = arrow_pt + ext_over * sign * normal
            ax.plot(
                [start[0], end[0]],
                [start[1], end[1]],
                color="black",
                lw=0.5,
                zorder=4,
                solid_capstyle="butt",
            )

    ax.annotate(
        "",
        xy=tuple(arrow_b),
        xytext=tuple(arrow_a),
        arrowprops=dict(arrowstyle="<->", lw=0.6, color="black", shrinkA=0, shrinkB=0),
        zorder=4.1,
    )

    if label_xy is not None:
        label_position = np.array(label_xy, dtype=float)
    else:
        label_position = 0.5 * (arrow_a + arrow_b) + label_side * label_offset * normal

    ax.text(
        label_position[0],
        label_position[1],
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.96),
        zorder=4.2,
    )


# ------------------------------------------------------------------------------------------
# Fan Drawing
# Compose the fan body, clipped current field, contacts, and annotations.
def draw_fan_schematic(ax, x, y, triangles, jx, jy, jmag):
    p1 = (-0.075000, -0.720000)
    p2 = (0.075000, -0.720000)
    p3 = (0.075000, -0.220000)
    p4 = (0.107240, -0.192093)
    p5 = (0.390083, -0.474936)
    p6 = (0.474935, -0.390083)
    p7 = (0.192093, -0.107240)
    p8 = (0.208567, -0.070000)
    p9 = (0.675233, -0.070000)
    p10 = (0.675233, 0.070000)
    p11 = (0.208567, 0.070000)
    p12 = (0.201482, 0.088345)
    p13 = (0.578606, 0.465469)
    p14 = (0.465469, 0.578606)
    p15 = (0.088345, 0.201482)
    p16 = (0.075000, 0.220000)
    p17 = (0.075000, 0.720000)
    p18 = (-0.075000, 0.720000)
    p19 = (-0.075000, 0.220000)
    p20 = (-0.075000, -0.220000)

    theta1 = np.linspace(-0.5091713152452746, -0.32381034441187345, 64)
    theta2 = np.linspace(0.32381034441187345, 0.4132292586997136, 64)
    arc1 = np.c_[0.22 * np.cos(theta1), 0.22 * np.sin(theta1)]
    arc2 = np.c_[0.22 * np.cos(theta2), 0.22 * np.sin(theta2)]

    boundary = np.array(
        [
            p1,
            p2,
            p3,
            p4,
            p5,
            p6,
            *arc1.tolist(),
            p9,
            p10,
            *arc2.tolist(),
            p13,
            p14,
            p15,
            p16,
            p17,
            p18,
            p19,
            p20,
        ]
    )

    boundary_path = MplPath(boundary)
    tri = Triangulation(x, y, triangles)
    triangle_centers = np.c_[x[tri.triangles].mean(axis=1), y[tri.triangles].mean(axis=1)]
    tri.set_mask(~boundary_path.contains_points(triangle_centers, radius=1.0e-10))
    local_vmin = float(np.nanmin(jmag))
    local_vmax = float(np.nanmax(jmag))
    normalized = (jmag - local_vmin) / max(local_vmax - local_vmin, 1.0e-14)
    heatmap = ax.tripcolor(
        tri,
        normalized,
        shading="gouraud",
        cmap=sns.color_palette("rocket", as_cmap=True),
        vmin=0.0,
        vmax=1.0,
        alpha=0.98,
        zorder=1,
    )
    clip_artist_to_boundary(heatmap, boundary, ax)

    xg = np.linspace(-0.08, 0.72, 110)
    yg = np.linspace(-0.78, 0.78, 140)
    Xg, Yg = np.meshgrid(xg, yg)
    sample_points = np.c_[Xg.ravel(), Yg.ravel()]
    tree = cKDTree(np.c_[x, y])
    distances, indices = tree.query(sample_points, k=6)
    distances = np.maximum(distances, 1.0e-8)
    weights = 1.0 / distances**2
    weights /= np.sum(weights, axis=1, keepdims=True)
    U = np.sum(weights * jx[indices], axis=1).reshape(Xg.shape)
    V = np.sum(weights * jy[indices], axis=1).reshape(Xg.shape)
    inside = boundary_path.contains_points(sample_points, radius=1.0e-10).reshape(Xg.shape)
    U = np.where(inside, U, np.nan)
    V = np.where(inside, V, np.nan)
    U_stream = np.ma.masked_invalid(U)
    V_stream = np.ma.masked_invalid(V)
    stream = ax.streamplot(
        xg,
        yg,
        U_stream,
        V_stream,
        color=(1.0, 1.0, 1.0, 0.90),
        linewidth=0.35,
        zorder=1.7,
    )
    clip_artist_to_boundary(stream.lines, boundary, ax)
    clip_artist_to_boundary(stream.arrows, boundary, ax)

    ax.add_patch(
        patches.Polygon(
            boundary,
            closed=True,
            facecolor="none",
            edgecolor="black",
            linewidth=0.75,
            joinstyle="miter",
            zorder=2,
        )
    )

    draw_contact(ax, p17, p18, (0.0, 1.0))
    draw_contact(ax, p13, p14, (1.0, 1.0))
    draw_contact(ax, p9, p10, (1.0, 0.0))
    draw_contact(ax, p5, p6, (1.0, -1.0))
    draw_contact(ax, p1, p2, (0.0, -1.0))

    voltage_label_kw = dict(
        ha="center",
        va="center",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.94),
        zorder=5,
    )
    ax.text(0.000, 0.795, r"$V_N=0$", **voltage_label_kw)
    ax.text(0.610, 0.655, r"$V_{NE}=0$", **voltage_label_kw)
    ax.text(0.815, 0.000, r"$V_E=0$", **voltage_label_kw)
    ax.text(0.555, -0.555, r"$V_{SE}=0$", **voltage_label_kw)
    ax.text(0.000, -0.795, r"$V_S=V$", **voltage_label_kw)
    draw_dimension(
        ax,
        (-0.150, -0.72),
        (-0.150, 0.72),
        r"$L$",
        offset=0.0,
        label_offset=0.09,
        label_side=1,
    )
    ne_arm_inner = 0.5 * (np.array(p12) + np.array(p15))
    ne_arm_outer = 0.5 * (np.array(p13) + np.array(p14))
    ne_arm_outer = ne_arm_inner + 0.88 * (ne_arm_outer - ne_arm_inner)
    ne_arrow_shift = np.array([0.02, 0.02])
    ne_arm_inner = ne_arm_inner + ne_arrow_shift
    ne_arm_outer = ne_arm_outer + ne_arrow_shift
    ne_label_pos = 0.5 * (ne_arm_inner + ne_arm_outer) + np.array([-0.11, 0.14])
    draw_dimension(
        ax,
        ne_arm_inner,
        ne_arm_outer,
        r"$\ell_{NE}$",
        offset=0.105,
        label_xy=tuple(ne_label_pos),
        fontsize=CAPTION_TEXT_SIZE,
        show_extensions=False,
    )

    ax.set_aspect("equal")
    ax.set_xlim(*SCHEMATIC_XLIM)
    ax.set_ylim(*SCHEMATIC_YLIM)
    ax.axis("off")


# ------------------------------------------------------------------------------------------
# Make The Figure
# The rest is intentionally top-level: load the preview, draw, save.
x, y, triangles, jx, jy, jmag = load_mesh_native_current(PREVIEW_PATH)

fig = plt.figure(figsize=(REVTEX_COLUMN_WIDTH_IN, SCHEMATIC_HEIGHT_IN))
ax = fig.add_subplot(111)
draw_fan_schematic(ax, x, y, triangles, jx, jy, jmag)
fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)

output_path = HERE / "fan_schematic.pdf"
fig.savefig(output_path)
fig.savefig(output_path.with_suffix(".png"), dpi=360)
plt.close(fig)

print(f"Wrote {output_path}")
print(f"Wrote {output_path.with_suffix('.png')}")
