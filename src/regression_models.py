from __future__ import annotations

import math
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import FIGSIZE_SCATTER, FIGURES_DIR, PLOT_DPI


@dataclass
class PowerLawModel:
    name: str
    predictors: list[str]
    intercept: float
    coefficients: dict[str, float]
    log_r2: float
    original_r2: float


def _fit_power_law(df: pd.DataFrame, predictors: list[str], response: str, model_name: str) -> PowerLawModel:
    required = predictors + [response]
    clean = df[required].replace([np.inf, -np.inf], np.nan).dropna()
    clean = clean[(clean[required] > 0).all(axis=1)]
    if clean.empty:
        raise ValueError(f"No positive rows available for model {model_name}")

    X_log = np.log(clean[predictors])
    y_log = np.log(clean[response])

    model = LinearRegression()
    model.fit(X_log, y_log)

    y_log_pred = model.predict(X_log)
    y_pred = np.exp(y_log_pred)
    y_true = clean[response].to_numpy()

    return PowerLawModel(
        name=model_name,
        predictors=predictors,
        intercept=float(math.exp(model.intercept_)),
        coefficients={col: float(coef) for col, coef in zip(predictors, model.coef_)},
        log_r2=float(r2_score(y_log, y_log_pred)),
        original_r2=float(r2_score(y_true, y_pred)),
    )


def _predict_power_law(df: pd.DataFrame, model: PowerLawModel) -> pd.Series:
    pred = pd.Series(model.intercept, index=df.index, dtype=float)
    for predictor, exponent in model.coefficients.items():
        pred = pred * (df[predictor] ** exponent)
    return pred


def _adjusted_r2(r2_value: float, n_rows: int, n_predictors: int) -> float:
    if n_rows <= n_predictors + 1:
        return np.nan
    return 1 - (1 - r2_value) * (n_rows - 1) / (n_rows - n_predictors - 1)


def _save_pred_vs_obs(df: pd.DataFrame, pred_col: str, title: str, figure_name: str) -> None:
    plt.figure(figsize=FIGSIZE_SCATTER)
    plt.grid(True, zorder=0)
    sns.scatterplot(
        data=df,
        x=pred_col,
        y="Max Load [N]",
        hue="bolt dia rounded",
        edgecolor="black",
        zorder=2,
    )
    max_axis = float(np.nanmax([df[pred_col].max(), df["Max Load [N]"].max()]) * 1.05)
    plt.plot([0, max_axis], [0, max_axis], linestyle="--", color="gray", zorder=1)
    plt.xlabel("Predicted load [N]")
    plt.ylabel("Observed max load [N]")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / figure_name, dpi=PLOT_DPI)
    plt.close()


def run_regression_models(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, PowerLawModel]:
    out = df.copy()

    candidate_models = [
        _fit_power_law(out, ["t [mm]"], "Max Load [N]", "power_t_only"),
        _fit_power_law(out, ["t [mm]", "Density [kg/m^3]"], "Max Load [N]", "power_t_density"),
        _fit_power_law(out, ["D [mm]"], "Max Load [N]", "power_d_only"),
    ]

    for model in candidate_models:
        pred_col = f"pred_{model.name}"
        out[pred_col] = _predict_power_law(out, model)

    best_model = max(candidate_models, key=lambda item: item.original_r2)
    out["F_regr"] = out[f"pred_{best_model.name}"]

    rows = []
    for model in candidate_models:
        pred_col = f"pred_{model.name}"
        clean = out[["Max Load [N]", pred_col]].dropna()
        rows.append(
            {
                "model": model.name,
                "formula": " * ".join(
                    [f"{model.intercept:.6g}"]
                    + [f"{name}^{exp:.4f}" for name, exp in model.coefficients.items()]
                ),
                "log_r2": model.log_r2,
                "original_r2": model.original_r2,
                "adjusted_original_r2": _adjusted_r2(
                    model.original_r2,
                    len(clean),
                    len(model.predictors),
                ),
                "rmse": mean_squared_error(clean["Max Load [N]"], clean[pred_col], squared=False),
                "mae": mean_absolute_error(clean["Max Load [N]"], clean[pred_col]),
            }
        )

    summary = pd.DataFrame(rows).sort_values("original_r2", ascending=False).reset_index(drop=True)
    _save_pred_vs_obs(out, "F_regr", f"Best regression: {best_model.name}", "regression_best_pred_vs_obs.png")
    return out, summary, best_model
