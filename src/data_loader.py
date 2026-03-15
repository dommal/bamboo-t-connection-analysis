from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from config import (
    BATCH_FILES,
    DROP_SLICE_1,
    DROP_SLICE_2,
    REQUIRED_SUMMARY_COLUMNS,
    SUMMARY_NROWS,
    SUMMARY_SHEET,
    SUMMARY_WORKBOOK,
)


@dataclass
class DataBundle:
    summary: pd.DataFrame
    batch_files: list[Path]


def _normalise_text(value: object) -> str:
    return str(value).strip()


def validate_inputs() -> list[str]:
    missing = []
    if not SUMMARY_WORKBOOK.exists():
        missing.append(str(SUMMARY_WORKBOOK))
    for path in BATCH_FILES:
        if not path.exists():
            missing.append(str(path))
    return missing


def load_summary_data() -> pd.DataFrame:
    df = pd.read_excel(SUMMARY_WORKBOOK, sheet_name=SUMMARY_SHEET, nrows=SUMMARY_NROWS)
    all_cols = df.columns
    cols_to_drop = all_cols[DROP_SLICE_1].tolist() + all_cols[DROP_SLICE_2].tolist()
    df = df.drop(columns=cols_to_drop, errors="ignore").copy()

    missing_required = [col for col in REQUIRED_SUMMARY_COLUMNS if col not in df.columns]
    if missing_required:
        raise ValueError(
            "The summary workbook is missing required columns: "
            + ", ".join(missing_required)
        )

    df["t^2"] = df["t [mm]"] ** 2
    df["density^2"] = df["Density [kg/m^3]"] ** 2
    df["specimen_norm"] = df["specimen"].map(_normalise_text)
    return df


def summarise_dataset(df: pd.DataFrame) -> pd.DataFrame:
    numeric = {
        "rows": len(df),
        "columns": df.shape[1],
        "bolt_diameter_groups": df["bolt dia rounded"].nunique(dropna=True),
        "thickness_min_mm": df["t [mm]"].min(),
        "thickness_mean_mm": df["t [mm]"].mean(),
        "thickness_max_mm": df["t [mm]"].max(),
        "density_min_kg_m3": df["Density [kg/m^3]"].min(),
        "density_mean_kg_m3": df["Density [kg/m^3]"].mean(),
        "density_max_kg_m3": df["Density [kg/m^3]"].max(),
        "max_load_min_N": df["Max Load [N]"].min(),
        "max_load_mean_N": df["Max Load [N]"].mean(),
        "max_load_max_N": df["Max Load [N]"].max(),
    }
    return pd.DataFrame({"metric": list(numeric.keys()), "value": list(numeric.values())})


def load_specimen_lookup(summary_df: pd.DataFrame) -> pd.DataFrame:
    cols = ["specimen", "specimen_norm", "t [mm]", "Density [kg/m^3]", "bolt dia rounded"]
    return summary_df[cols].drop_duplicates().copy()


def load_batch_first_row_values(batch_files: Iterable[Path] | None = None) -> pd.DataFrame:
    files_to_read = list(batch_files or BATCH_FILES)
    records: list[dict[str, str]] = []

    for file_path in files_to_read:
        df_first = pd.read_csv(file_path, header=None, nrows=1)
        values = [
            str(value).strip()
            for value in df_first.iloc[0].tolist()
            if pd.notna(value) and str(value).strip()
        ]
        for specimen in values:
            records.append({"batch_file": file_path.name, "specimen": specimen})

    if not records:
        return pd.DataFrame(columns=["batch_file", "specimen", "specimen_norm"])

    out = pd.DataFrame(records)
    out["specimen_norm"] = out["specimen"].map(_normalise_text)
    return out


def build_data_bundle() -> DataBundle:
    return DataBundle(summary=load_summary_data(), batch_files=BATCH_FILES)
