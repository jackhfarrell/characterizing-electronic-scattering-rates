#!/usr/bin/env python3

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import h5py
import numpy as np


# ------------------------------------------------------------------------------------------
# Loaders
# These are local so extraction does not depend on the paper figure directories.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT.parent

CONTACT_SEGMENTS = {
    "south": ((-0.075000, -0.720000), (0.075000, -0.720000)),
    "southeast": ((0.390083, -0.474936), (0.474935, -0.390083)),
    "east": ((0.675233, -0.070000), (0.675233, 0.070000)),
    "northeast": ((0.578606, 0.465469), (0.465469, 0.578606)),
    "north": ((0.075000, 0.720000), (-0.075000, 0.720000)),
}

BRANCH_CONTACT_NAMES = {"NE": "northeast", "E": "east", "SE": "southeast"}
DEFAULT_FAN_DOGLEG_PROBE_LABELS = ("N", "NE", "SE")


def decode_attr(value):
    if isinstance(value, bytes):
        return value.decode()
    return value


def point_segment_distance(x_coords: np.ndarray, y_coords: np.ndarray, segment: tuple[tuple[float, float], tuple[float, float]]) -> np.ndarray:
    (x1, y1), (x2, y2) = segment
    vx = x2 - x1
    vy = y2 - y1
    wx = x_coords - x1
    wy = y_coords - y1
    denominator = vx * vx + vy * vy
    t = np.clip((wx * vx + wy * vy) / denominator, 0.0, 1.0)
    proj_x = x1 + t * vx
    proj_y = y1 + t * vy
    return np.hypot(x_coords - proj_x, y_coords - proj_y)


def measure_contact_potential(x_vals: np.ndarray, y_vals: np.ndarray, a0: np.ndarray, mask: np.ndarray, contact_name: str) -> float:
    x_grid, y_grid = np.meshgrid(x_vals, y_vals)
    valid = np.asarray(mask, dtype=bool)
    spacing = np.hypot(np.median(np.diff(x_vals)), np.median(np.diff(y_vals)))
    distances = point_segment_distance(x_grid, y_grid, CONTACT_SEGMENTS[contact_name])
    support = valid & (distances <= 1.2 * spacing)
    if not np.any(support):
        support = valid & np.isclose(distances, np.nanmin(distances[valid]))
    return float(np.nanmean(a0[support]))


def branch_minus_north_over_source(contact_currents: np.ndarray, branch_names: list[str]) -> np.ndarray:
    south, southeast, east, northeast, north = np.asarray(contact_currents, dtype=float)
    branch_currents = {"NE": northeast, "E": east, "SE": southeast}
    return np.array([(branch_currents[name] - north) / south for name in branch_names], dtype=float)


def branch_over_source(contact_currents: np.ndarray, branch_names: list[str]) -> np.ndarray:
    south, southeast, east, northeast, north = np.asarray(contact_currents, dtype=float)
    branch_currents = {"NE": northeast, "E": east, "SE": southeast}
    return np.array([abs(branch_currents[name] / south) for name in branch_names], dtype=float)


def branch_over_drain_side(contact_currents: np.ndarray, branch_names: list[str]) -> np.ndarray:
    south, southeast, east, northeast, north = np.asarray(contact_currents, dtype=float)
    drain_side_currents = {"NE": northeast, "E": east, "SE": southeast, "N": north}
    denominator_terms = [max(drain_side_currents[name], 0.0) for name in ("NE", "E", "N", "SE")]
    denominator = float(np.sum(denominator_terms))

    if denominator <= np.sqrt(np.finfo(float).eps):
        denominator_terms = [abs(drain_side_currents[name]) for name in ("NE", "E", "N", "SE")]
        denominator = float(np.sum(denominator_terms))
        branch_values = {name: abs(drain_side_currents[name]) for name in branch_names}
    else:
        branch_values = {name: max(drain_side_currents[name], 0.0) for name in branch_names}

    if denominator <= np.sqrt(np.finfo(float).eps):
        return np.full(len(branch_names), np.nan, dtype=float)

    return np.array([branch_values[name] / denominator for name in branch_names], dtype=float)


def load_sweep(data_dir: str):
    files = sorted(glob.glob(os.path.join(data_dir, "*.h5")))
    if not files:
        raise FileNotFoundError(f"no .h5 files found in {data_dir}")

    rows = []
    branch_names = None
    for path in files:
        with h5py.File(path, "r") as h5:
            gamma_mr = float(h5.attrs["gamma_mr"])
            gamma_ee = float(h5.attrs["gamma_ee"])
            ratios = np.asarray(h5["drain_branching_ratios"][:], dtype=float)
            contact_currents = np.asarray(h5["contact_currents"][:], dtype=float)
            x_vals = np.asarray(h5["x"][:], dtype=float)
            y_vals = np.asarray(h5["y"][:], dtype=float)
            a0 = np.asarray(h5["a0"][:], dtype=float)
            mask = np.asarray(h5["mask"][:], dtype=bool)
            local_branch_names = decode_attr(h5.attrs["drain_branch_names"]).split(",")
            north_current = abs(contact_currents[4])
            if north_current > np.sqrt(np.finfo(float).eps):
                drain_sum = np.sum(np.maximum(contact_currents[[3, 2, 1]], 0.0))
                ratios = ratios * (drain_sum / north_current)
            else:
                ratios = np.full_like(ratios, np.nan)
            source_normalized = branch_over_source(contact_currents, local_branch_names)
            source_normalized_difference = branch_minus_north_over_source(contact_currents, local_branch_names)
            contact_potentials = np.array(
                [measure_contact_potential(x_vals, y_vals, a0, mask, BRANCH_CONTACT_NAMES[name]) for name in local_branch_names],
                dtype=float,
            )
        if branch_names is None:
            branch_names = local_branch_names
        elif branch_names != local_branch_names:
            raise ValueError(f"inconsistent branch names in {path}: {local_branch_names} != {branch_names}")

        rows.append((gamma_mr, gamma_ee, ratios, source_normalized, source_normalized_difference, contact_currents, contact_potentials))

    gamma_mr_vals = np.array(sorted({row[0] for row in rows}), dtype=float)
    gamma_ee_vals = np.array(sorted({row[1] for row in rows}), dtype=float)
    heatmaps = {name: np.full((len(gamma_ee_vals), len(gamma_mr_vals)), np.nan) for name in branch_names}
    gamma_mr_index = {value: idx for idx, value in enumerate(gamma_mr_vals)}
    gamma_ee_index = {value: idx for idx, value in enumerate(gamma_ee_vals)}

    source_normalized_heatmaps = {name: np.full((len(gamma_ee_vals), len(gamma_mr_vals)), np.nan) for name in branch_names}
    drain_side_normalized_heatmaps = {name: np.full((len(gamma_ee_vals), len(gamma_mr_vals)), np.nan) for name in branch_names}
    source_normalized_difference_heatmaps = {name: np.full((len(gamma_ee_vals), len(gamma_mr_vals)), np.nan) for name in branch_names}
    contact_potential_heatmaps = {name: np.full((len(gamma_ee_vals), len(gamma_mr_vals)), np.nan) for name in branch_names}
    north_current_equalized_contact_potential_heatmaps = {name: np.full((len(gamma_ee_vals), len(gamma_mr_vals)), np.nan) for name in branch_names}

    north_currents = np.array([abs(row[5][4]) for row in rows], dtype=float)
    finite_north_currents = north_currents[np.isfinite(north_currents) & (north_currents > np.sqrt(np.finfo(float).eps))]
    north_current_reference = float(np.median(finite_north_currents)) if finite_north_currents.size else 1.0

    for gamma_mr, gamma_ee, ratios, source_normalized, source_normalized_difference, contact_currents, contact_potentials in rows:
        col = gamma_mr_index[gamma_mr]
        row = gamma_ee_index[gamma_ee]
        for branch_name, ratio in zip(branch_names, ratios):
            heatmaps[branch_name][row, col] = ratio
        for branch_name, value in zip(branch_names, source_normalized):
            source_normalized_heatmaps[branch_name][row, col] = value
        drain_side_normalized = branch_over_drain_side(contact_currents, branch_names)
        for branch_name, value in zip(branch_names, drain_side_normalized):
            drain_side_normalized_heatmaps[branch_name][row, col] = value
        for branch_name, value in zip(branch_names, source_normalized_difference):
            source_normalized_difference_heatmaps[branch_name][row, col] = value
        for branch_name, value in zip(branch_names, contact_potentials):
            contact_potential_heatmaps[branch_name][row, col] = value
        north_current = abs(contact_currents[4])
        scale = north_current_reference / north_current if north_current > np.sqrt(np.finfo(float).eps) else np.nan
        for branch_name, value in zip(branch_names, contact_potentials):
            north_current_equalized_contact_potential_heatmaps[branch_name][row, col] = value * scale

    observable_rows = []
    for gamma_mr, gamma_ee, _, source_normalized, _, _, _ in rows:
        observable_rows.append({"gamma_mr": gamma_mr, "gamma_ee": gamma_ee, "ratios": np.asarray(source_normalized, dtype=float)})

    return (
        gamma_mr_vals,
        gamma_ee_vals,
        branch_names,
        heatmaps,
        source_normalized_heatmaps,
        drain_side_normalized_heatmaps,
        source_normalized_difference_heatmaps,
        contact_potential_heatmaps,
        north_current_equalized_contact_potential_heatmaps,
        observable_rows,
    )


def parse_probe_names(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",")]
    return [name for name in names if name]


def resolve_probe_voltage_names(h5: h5py.File, path: str) -> list[str]:
    raw = decode_attr(h5.attrs.get("probe_voltage_names", ""))
    names = parse_probe_names(raw)
    if names:
        return names
    n = len(np.asarray(h5["probe_voltages"][:], dtype=float))
    if n == len(DEFAULT_FAN_DOGLEG_PROBE_LABELS):
        return list(DEFAULT_FAN_DOGLEG_PROBE_LABELS)
    raise ValueError(f"{path}: probe_voltage_names missing and len(probe_voltages)=={n}")


def current_magnitude(contact_currents: np.ndarray) -> float:
    currents = np.asarray(contact_currents, dtype=float)
    finite = currents[np.isfinite(currents)]
    if finite.size == 0:
        return np.nan
    return 0.5 * float(np.sum(np.abs(finite)))


def load_probe_potential_sweep(data_dir: str, probe_names: list[str]):
    files = sorted(glob.glob(os.path.join(data_dir, "fan_dogleg_*_transport.h5")))
    if not files:
        files = sorted(glob.glob(os.path.join(data_dir, "*.h5")))
    if not files:
        raise FileNotFoundError(f"no .h5 files found in {data_dir}")

    rows: list[tuple[float, float, np.ndarray]] = []
    for path in files:
        with h5py.File(path, "r") as h5:
            if "probe_voltages" not in h5 or "contact_currents" not in h5:
                continue

            gamma_mr = float(h5.attrs["gamma_mr"])
            gamma_ee = float(h5.attrs["gamma_ee"])
            local_probe_names = resolve_probe_voltage_names(h5, path)
            total_current = current_magnitude(h5["contact_currents"][:])
            if not np.isfinite(total_current) or total_current <= np.sqrt(np.finfo(float).eps):
                raise ValueError(f"{path} has nonfinite or zero total current")

            voltage_map = {
                name: float(value)
                for name, value in zip(local_probe_names, np.asarray(h5["probe_voltages"][:], dtype=float), strict=False)
            }
            missing = [name for name in probe_names if name not in voltage_map]
            if missing:
                raise ValueError(f"{path} is missing requested probe voltage(s): {', '.join(missing)}")

            rows.append((gamma_mr, gamma_ee, np.array([voltage_map[name] / total_current for name in probe_names], dtype=float)))

    if not rows:
        raise RuntimeError("found .h5 files but none contained probe_voltages and contact_currents")

    gamma_mr_vals = np.array(sorted({row[0] for row in rows}), dtype=float)
    gamma_ee_vals = np.array(sorted({row[1] for row in rows}), dtype=float)
    gamma_mr_index = {value: idx for idx, value in enumerate(gamma_mr_vals)}
    gamma_ee_index = {value: idx for idx, value in enumerate(gamma_ee_vals)}
    heatmaps = {name: np.full((len(gamma_ee_vals), len(gamma_mr_vals)), np.nan) for name in probe_names}

    for gamma_mr, gamma_ee, voltages in rows:
        col = gamma_mr_index[gamma_mr]
        row = gamma_ee_index[gamma_ee]
        for probe_name, voltage in zip(probe_names, voltages, strict=True):
            heatmaps[probe_name][row, col] = voltage

    return gamma_mr_vals, gamma_ee_vals, heatmaps


# ------------------------------------------------------------------------------------------
# Data Extraction
# Save only gridded arrays needed by the figure scripts.
def write_fig2(contact_transport_dir: Path) -> Path:
    (
        gamma_mr_vals,
        gamma_ee_vals,
        branch_names,
        heatmaps,
        _source_normalized_heatmaps,
        _drain_side_normalized_heatmaps,
        _source_normalized_difference_heatmaps,
        _contact_potential_heatmaps,
        _north_current_equalized_contact_potential_heatmaps,
        _observable_rows,
    ) = load_sweep(str(contact_transport_dir))

    output_path = PROJECT_ROOT / "data" / "fig2_fan_current_fraction_conditioning" / "fan_current_fraction_conditioning.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gamma_mr_vals": gamma_mr_vals,
        "gamma_ee_vals": gamma_ee_vals,
        "branch_names": np.asarray(branch_names, dtype="U"),
    }
    payload.update({f"heatmap_{name}": np.asarray(heatmaps[name], dtype=float) for name in branch_names})
    np.savez_compressed(output_path, **payload)
    return output_path


def write_fig4(dogleg_transport_dir: Path) -> Path:
    probe_names = ["N", "NE", "SE"]
    gamma_mr_vals, gamma_ee_vals, heatmaps = load_probe_potential_sweep(str(dogleg_transport_dir), probe_names)

    output_path = PROJECT_ROOT / "data" / "fig4_fan_dogleg_conditioning" / "fan_dogleg_probe_potential_conditioning.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gamma_mr_vals": gamma_mr_vals,
        "gamma_ee_vals": gamma_ee_vals,
        "probe_names": np.asarray(probe_names, dtype="U"),
    }
    payload.update({f"heatmap_{name}": np.asarray(heatmaps[name], dtype=float) for name in probe_names})
    np.savez_compressed(output_path, **payload)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract compact figure data from the original sweep directories.")
    parser.add_argument(
        "--fan-transport-dir",
        default=SOURCE_ROOT / "results" / "simple_geometries_fan_sweep_2026-04-09_230137" / "data" / "transport",
        type=Path,
        help="transport directory for the fan branching sweep used by figure 2",
    )
    parser.add_argument(
        "--dogleg-transport-dir",
        default=SOURCE_ROOT / "results" / "simple_geometries_fan_dogleg_sweep_2026-04-27_123708" / "data" / "transport",
        type=Path,
        help="transport directory for the dogleg probe-potential sweep used by figure 4",
    )
    args = parser.parse_args()

    fig2_path = write_fig2(args.fan_transport_dir.expanduser().resolve())
    fig4_path = write_fig4(args.dogleg_transport_dir.expanduser().resolve())
    print(f"Wrote {fig2_path}")
    print(f"Wrote {fig4_path}")


if __name__ == "__main__":
    main()
