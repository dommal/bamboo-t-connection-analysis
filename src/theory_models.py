from __future__ import annotations

from typing import Callable

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import FIGSIZE_SCATTER, FIGURES_DIR, FM90_EW, FM90_NS, PLOT_DPI


FormulaFn = Callable[[float, pd.DataFrame], pd.Series]


def _metric_block(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    return {
        "r2": r2_score(y_true, y_pred),
        "rmse": mean_squared_error(y_true, y_pred, squared=False),
        "mae": mean_absolute_error(y_true, y_pred),
    }


def _optimise_alpha(
    df: pd.DataFrame,
    formula_fn: FormulaFn,
    alpha_grid: np.ndarray,
) -> tuple[float, float]:
    best_alpha = float(alpha_grid[0])
    best_r2 = -np.inf

    for alpha in alpha_grid:
        y_pred = formula_fn(alpha, df)
        current_r2 = r2_score(df["Max Load [N]"], y_pred)
        if current_r2 > best_r2:
            best_r2 = current_r2
            best_alpha = float(alpha)

    return best_alpha, float(best_r2)


def _f_ns(alpha: float, df: pd.DataFrame) -> pd.Series:
    L = alpha * df["D [mm]"]
    return (
        FM90_NS
        * L
        * df["t [mm]"]
        * df["h"]
        * df["Ri"]
        / ((df["R (centreline)"] / np.pi) * (df["R (centreline)"] - df["Ri"] - df["h"]))
    )


def _f_ew(alpha: float, df: pd.DataFrame) -> pd.Series:
    L = alpha * df["D [mm]"]
    denominator = (
        df["R (centreline)"]
        * (1 / np.pi - 0.5)
        * (-df["R (centreline)"] + df["Ro"] + df["h"])
        - 0.5 * df["Ro"]
    )
    return FM90_EW * L * df["t [mm]"] * df["h"] * df["Ro"] / denominator


def _save_pred_vs_obs(
    df: pd.DataFrame,
    prediction_col: str,
    figure_name: str,
    title: str,
) -> None:
    plt.figure(figsize=FIGSIZE_SCATTER)
    plt.grid(True, zorder=0)
    sns.scatterplot(
        data=df,
        x=prediction_col,
        y="Max Load [N]",
        hue="bolt dia rounded",
        edgecolor="black",
        zorder=2,
    )
    max_axis = float(np.nanmax([df[prediction_col].max(), df["Max Load [N]"].max()]) * 1.05)
    plt.plot([0, max_axis], [0, max_axis], linestyle="--", color="gray", zorder=1)
    plt.xlabel("Predicted load [N]")
    plt.ylabel("Observed max load [N]")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / figure_name, dpi=PLOT_DPI)
    plt.close()


def run_theory_models(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out = df.copy()

    ns_alpha, ns_best_r2 = _optimise_alpha(out, _f_ns, np.linspace(2, 4, 100))
    ew_alpha, ew_best_r2 = _optimise_alpha(out, _f_ew, np.linspace(-10, 10, 100))

    out["F_NS"] = _f_ns(ns_alpha, out)
    out["F_EW"] = _f_ew(ew_alpha, out)

    summary_rows = []
    for model_name, pred_col, alpha, grid_r2 in [
        ("theory_ns", "F_NS", ns_alpha, ns_best_r2),
        ("theory_ew", "F_EW", ew_alpha, ew_best_r2),
    ]:
        overall_metrics = _metric_block(out["Max Load [N]"], out[pred_col])
        summary_rows.append(
            {
                "model": model_name,
                "group": "all",
                "alpha": alpha,
                "grid_search_r2": grid_r2,
                **overall_metrics,
            }
        )

        for bolt_dia, subset in out.groupby("bolt dia rounded"):
            if len(subset) < 2:
                continue
            summary_rows.append(
                {
                    "model": model_name,
                    "group": f"bolt_{int(bolt_dia)}mm",
                    "alpha": alpha,
                    "grid_search_r2": grid_r2,
                    **_metric_block(subset["Max Load [N]"], subset[pred_col]),
                }
            )

    alpha_table = pd.DataFrame(
        [
            {"model": "theory_ns", "best_alpha": ns_alpha, "best_r2_during_search": ns_best_r2},
            {"model": "theory_ew", "best_alpha": ew_alpha, "best_r2_during_search": ew_best_r2},
        ]
    )

    summary_table = pd.DataFrame(summary_rows)
    _save_pred_vs_obs(out, "F_NS", "theory_ns_pred_vs_obs.png", "Theory model: NS")
    _save_pred_vs_obs(out, "F_EW", "theory_ew_pred_vs_obs.png", "Theory model: EW")

    return out, summary_table, alpha_table
