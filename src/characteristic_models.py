from __future__ import annotations

from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import CHARACTERISTIC_DENSITY, FIGSIZE_SCATTER, FIGURES_DIR, G_ACCEL, PLOT_DPI
from regression_models import PowerLawModel


@dataclass
class CharacteristicOutputs:
    df: pd.DataFrame
    summary: pd.DataFrame


def _save_pred_vs_obs(df: pd.DataFrame, pred_col: str, figure_name: str, title: str) -> None:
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
    plt.xlabel("Characteristic prediction [N]")
    plt.ylabel("Observed max load [N]")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / figure_name, dpi=PLOT_DPI)
    plt.close()


def _power_prediction(
    df: pd.DataFrame,
    intercept: float,
    coeffs: dict[str, float],
) -> pd.Series:
    pred = pd.Series(intercept, index=df.index, dtype=float)
    for name, exponent in coeffs.items():
        pred = pred * (df[name] ** exponent)
    return pred


def run_characteristic_models(
    df: pd.DataFrame,
    regression_model: PowerLawModel,
    dimensional_formula: dict[str, float],
) -> CharacteristicOutputs:
    out = df.copy()

    out["F_predk_regression"] = _power_prediction(
        out.assign(**{"Density [kg/m^3]": CHARACTERISTIC_DENSITY}),
        regression_model.intercept,
        regression_model.coefficients,
    )

    thickness_m = out["t [mm]"] / 1000.0
    out["F_predk_dimensional"] = (
        CHARACTERISTIC_DENSITY
        * G_ACCEL
        * thickness_m**3
        * dimensional_formula["alpha"]
        * (out["D [mm]"] / out["t [mm]"]) ** dimensional_formula["beta_pi2"]
    )

    out["delta"] = out["Max Load [N]"] / out["F_regr"]
    t_cov = out["t [mm]"].std() / out["t [mm]"].mean()
    rho_cov = out["Density [kg/m^3]"].std() / out["Density [kg/m^3]"].mean()
    delta_cov = out["delta"].std() / out["delta"].mean()

    coeff_t = regression_model.coefficients.get("t [mm]", 0.0)
    coeff_rho = regression_model.coefficients.get("Density [kg/m^3]", 0.0)
    a = regression_model.intercept

    out["part_t"] = a * coeff_t * out["t [mm]"] ** (coeff_t - 1) * out["Density [kg/m^3]"] ** coeff_rho
    out["part_rho"] = a * coeff_rho * out["t [mm]"] ** coeff_t * out["Density [kg/m^3]"] ** (coeff_rho - 1)
    out["part_delta"] = out["F_regr"]

    out["F_sigma"] = np.sqrt(
        (out["part_t"] ** 2) * t_cov
        + (out["part_rho"] ** 2) * rho_cov
        + (out["part_delta"] ** 2) * delta_cov
    )
    out["F_predk_monti"] = out["F_regr"] - 1.64 * out["F_sigma"]

    rows = []
    for model_name, pred_col in [
        ("characteristic_regression", "F_predk_regression"),
        ("characteristic_dimensional", "F_predk_dimensional"),
        ("characteristic_monti", "F_predk_monti"),
    ]:
        clean = out[["Max Load [N]", pred_col]].dropna()
        unconservative_share = float((clean[pred_col] > clean["Max Load [N]"]).mean())
        rows.append(
            {
                "model": model_name,
                "characteristic_density_kg_m3": CHARACTERISTIC_DENSITY,
                "unconservative_share": unconservative_share,
                "r2": r2_score(clean["Max Load [N]"], clean[pred_col]),
                "rmse": mean_squared_error(clean["Max Load [N]"], clean[pred_col], squared=False),
                "mae": mean_absolute_error(clean["Max Load [N]"], clean[pred_col]),
            }
        )

    _save_pred_vs_obs(out, "F_predk_regression", "characteristic_regression_pred_vs_obs.png", "Characteristic regression model")
    _save_pred_vs_obs(out, "F_predk_dimensional", "characteristic_dimensional_pred_vs_obs.png", "Characteristic dimensional model")
    _save_pred_vs_obs(out, "F_predk_monti", "characteristic_monti_pred_vs_obs.png", "Characteristic Monti-style model")
    return CharacteristicOutputs(df=out, summary=pd.DataFrame(rows))
