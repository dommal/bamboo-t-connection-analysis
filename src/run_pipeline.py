from __future__ import annotations

import traceback

import pandas as pd

from characteristic_models import run_characteristic_models
from config import ensure_directories
from data_loader import load_summary_data, summarise_dataset, validate_inputs
from dimensional_analysis import run_dimensional_analysis
from load_displacement import run_load_displacement
from regression_models import run_regression_models
from reporting import save_manifest, save_table, write_executive_summary
from theory_models import run_theory_models


def main() -> None:
    ensure_directories()

    missing = validate_inputs()
    if missing:
        print("Missing input files:")
        for item in missing:
            print(f" - {item}")
        print("\nAdd the source files to the data folder, then run this script again.")
        return

    manifest_entries: list[dict[str, str]] = []

    summary_df = load_summary_data()
    dataset_overview = summarise_dataset(summary_df)
    manifest_entries.append(
        {
            "step": "01_load_data",
            "script": "data_loader.py",
            "output": str(save_table(dataset_overview, "data_overview.csv")),
            "purpose": "Basic shape and descriptive statistics of the experimental dataset",
        }
    )

    theory_df, theory_summary, alpha_table = run_theory_models(summary_df)
    manifest_entries.extend(
        [
            {
                "step": "02_theory_models",
                "script": "theory_models.py",
                "output": str(save_table(theory_summary, "theory_model_summary.csv")),
                "purpose": "Performance metrics for NS and EW analytical models",
            },
            {
                "step": "02_theory_models",
                "script": "theory_models.py",
                "output": str(save_table(alpha_table, "theory_alpha_search.csv")),
                "purpose": "Best alpha values found during grid search",
            },
        ]
    )

    regression_df, regression_summary, best_regression_model = run_regression_models(theory_df)
    manifest_entries.append(
        {
            "step": "03_regression_models",
            "script": "regression_models.py",
            "output": str(save_table(regression_summary, "regression_model_summary.csv")),
            "purpose": "Comparison of candidate power-law regression models",
        }
    )

    dimensional_df, dimensional_summary, best_dimensional_formula = run_dimensional_analysis(regression_df)
    manifest_entries.append(
        {
            "step": "04_dimensional_analysis",
            "script": "dimensional_analysis.py",
            "output": str(save_table(dimensional_summary, "dimensional_analysis_summary.csv")),
            "purpose": "Comparison of pi-group models and fitted equations",
        }
    )

    characteristic_outputs = run_characteristic_models(
        dimensional_df,
        regression_model=best_regression_model,
        dimensional_formula=best_dimensional_formula,
    )
    manifest_entries.append(
        {
            "step": "05_characteristic_models",
            "script": "characteristic_models.py",
            "output": str(save_table(characteristic_outputs.summary, "characteristic_model_summary.csv")),
            "purpose": "Characteristic design models and conservatism checks",
        }
    )

    try:
        load_disp_summary = run_load_displacement(characteristic_outputs.df)
        if not load_disp_summary.empty:
            manifest_entries.append(
                {
                    "step": "06_load_displacement",
                    "script": "load_displacement.py",
                    "output": str(save_table(load_disp_summary, "load_displacement_summary.csv")),
                    "purpose": "Normalised load-displacement curve features by specimen",
                }
            )
    except Exception as exc:
        print(f"Load-displacement step skipped: {exc}")
        traceback.print_exc()
        load_disp_summary = pd.DataFrame()

    summary_path = write_executive_summary(
        dataset_overview=dataset_overview,
        theory_summary=theory_summary,
        regression_summary=regression_summary,
        dimensional_summary=dimensional_summary,
        characteristic_summary=characteristic_outputs.summary,
        load_displacement_summary=load_disp_summary,
    )
    manifest_entries.append(
        {
            "step": "07_reporting",
            "script": "reporting.py",
            "output": str(summary_path),
            "purpose": "Markdown summary for GitHub-ready results browsing",
        }
    )

    save_manifest(manifest_entries)
    print("Pipeline complete.")
    print("Results saved to the results folder.")


if __name__ == "__main__":
    main()
