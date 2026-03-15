from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import BATCH_FILES, FIGSIZE_WIDE, FIGURES_DIR, G_ACCEL, PLOT_DPI


def _normalise_text(value: object) -> str:
    return str(value).strip()


def _thickness_and_density_lookup(summary_df: pd.DataFrame) -> pd.DataFrame:
    cols = ["specimen", "specimen_norm", "t [mm]", "Density [kg/m^3]", "bolt dia rounded"]
    return summary_df[cols].drop_duplicates().copy()


def _summary_from_curve(displacement: pd.Series, force_norm: pd.Series) -> dict[str, float]:
    clean = pd.DataFrame({"disp": displacement, "force_norm": force_norm}).dropna()
    if clean.empty:
        return {
            "max_disp_mm": np.nan,
            "max_norm_force": np.nan,
            "area_under_curve": np.nan,
        }

    order = np.argsort(clean["disp"].to_numpy())
    clean = clean.iloc[order]
    return {
        "max_disp_mm": float(clean["disp"].max()),
        "max_norm_force": float(clean["force_norm"].max()),
        "area_under_curve": float(np.trapz(clean["force_norm"], clean["disp"])),
    }


def run_load_displacement(summary_df: pd.DataFrame) -> pd.DataFrame:
    lookup = _thickness_and_density_lookup(summary_df)
    t_lookup = lookup.set_index("specimen_norm")["t [mm]"].to_dict()
    rho_lookup = lookup.set_index("specimen_norm")["Density [kg/m^3]"].to_dict()
    bolt_lookup = lookup.set_index("specimen_norm")["bolt dia rounded"].to_dict()

    records: list[dict[str, float | str]] = []

    plt.figure(figsize=FIGSIZE_WIDE)
    ax = plt.gca()

    for file_path in BATCH_FILES:
        if not Path(file_path).exists():
            continue

        batch_df = pd.read_csv(file_path, header=[0, 1, 2])
        first_level_headers = batch_df.columns.get_level_values(0)
        n_series = batch_df.shape[1] // 3

        for i in range(n_series):
            specimen = str(first_level_headers[i * 3]).strip()
            specimen_norm = _normalise_text(specimen)
            thickness = t_lookup.get(specimen_norm)
            density = rho_lookup.get(specimen_norm)
            bolt_dia = bolt_lookup.get(specimen_norm)

            if thickness in (None, 0) or density in (None, 0):
                continue

            displacement = pd.to_numeric(batch_df.iloc[:, i * 3 + 2], errors="coerce")
            load = pd.to_numeric(batch_df.iloc[:, i * 3 + 1], errors="coerce")
            thickness_m = thickness / 1000.0
            load_norm = load / (thickness_m**3 * density * G_ACCEL)

            ax.plot(displacement, load_norm, linewidth=0.8)

            stats = _summary_from_curve(displacement, load_norm)
            records.append(
                {
                    "batch_file": file_path.name,
                    "specimen": specimen,
                    "bolt_dia_mm": bolt_dia,
                    "thickness_mm": thickness,
                    "density_kg_m3": density,
                    **stats,
                }
            )

    ax.set_xlabel("Displacement [mm]")
    ax.set_ylabel("F / (t^3 rho g) [-]")
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "load_displacement_overlay.png", dpi=PLOT_DPI)
    plt.close()

    if records:
        return pd.DataFrame(records).sort_values(["batch_file", "specimen"]).reset_index(drop=True)
    return pd.DataFrame(
        columns=[
            "batch_file",
            "specimen",
            "bolt_dia_mm",
            "thickness_mm",
            "density_kg_m3",
            "max_disp_mm",
            "max_norm_force",
            "area_under_curve",
        ]
    )
