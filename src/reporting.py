from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import FIGURES_DIR, RESULTS_DIR, TABLES_DIR


def save_table(df: pd.DataFrame, file_name: str) -> Path:
    path = TABLES_DIR / file_name
    df.to_csv(path, index=False)
    return path


def save_manifest(entries: list[dict[str, str]]) -> Path:
    manifest = pd.DataFrame(entries)
    path = RESULTS_DIR / "pipeline_manifest.csv"
    manifest.to_csv(path, index=False)
    return path


def write_executive_summary(
    dataset_overview: pd.DataFrame,
    theory_summary: pd.DataFrame,
    regression_summary: pd.DataFrame,
    dimensional_summary: pd.DataFrame,
    characteristic_summary: pd.DataFrame,
    load_displacement_summary: pd.DataFrame | None,
) -> Path:
    best_theory = theory_summary.sort_values("r2", ascending=False).iloc[0]
    best_reg = regression_summary.sort_values("original_r2", ascending=False).iloc[0]
    best_dim = dimensional_summary.sort_values("r2_original_force", ascending=False).iloc[0]
    best_char = characteristic_summary.sort_values("unconservative_share").iloc[0]

    lines = [
        "# Bamboo T-connection analysis summary",
        "",
        "## Dataset snapshot",
        "",
    ]

    for _, row in dataset_overview.iterrows():
        lines.append(f"- **{row['metric']}**: {row['value']}")
    lines.extend(
        [
            "",
            "## Best-performing models",
            "",
            f"- **Theory model:** {best_theory['model']} (group={best_theory['group']}, R²={best_theory['r2']:.3f})",
            f"- **Regression model:** {best_reg['model']} (R²={best_reg['original_r2']:.3f})",
            f"- **Dimensional model:** {best_dim['model']} (R²={best_dim['r2_original_force']:.3f})",
            (
                f"- **Most conservative characteristic model:** {best_char['model']} "
                f"(unconservative share={best_char['unconservative_share']:.3f})"
            ),
            "",
            "## Output files",
            "",
            f"- Tables folder: `{TABLES_DIR}`",
            f"- Figures folder: `{FIGURES_DIR}`",
        ]
    )

    if load_displacement_summary is not None and not load_displacement_summary.empty:
        lines.extend(
            [
                "",
                "## Load-displacement summary",
                "",
                f"- Curves processed: {len(load_displacement_summary)}",
                (
                    f"- Mean maximum normalised load: "
                    f"{load_displacement_summary['max_norm_force'].mean():.2f}"
                ),
            ]
        )

    path = RESULTS_DIR / "executive_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
