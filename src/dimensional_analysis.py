from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures

from config import FIGSIZE_SCATTER, FIGURES_DIR, G_ACCEL, PLOT_DPI


def add_pi_terms(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    thickness_m = out["t [mm]"] / 1000.0
    out["pi1"] = out["Max Load [N]"] / (out["Density [kg/m^3]"] * G_ACCEL * thickness_m**3)
    out["pi2"] = out["D [mm]"] / out["t [mm]"]
    out["pi3"] = out["bolt dia rounded"] / out["t [mm]"]
    return out


def _clean_pi(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    clean = df[columns].replace([np.inf, -np.inf], np.nan).dropna()
    positive_cols = [col for col in columns if col.startswith("pi")]
    if positive_cols:
        clean = clean[(clean[positive_cols] > 0).all(axis=1)]
    return clean


def _back_to_force(df: pd.DataFrame, pi1_pred: pd.Series) -> pd.Series:
    thickness_m = df["t [mm]"] / 1000.0
    return pi1_pred * df["Density [kg/m^3]"] * G_ACCEL * thickness_m**3


def _save_scatter_with_curve(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_curve: np.ndarray,
    y_curve: np.ndarray,
    figure_name: str,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    plt.figure(figsize=FIGSIZE_SCATTER)
    plt.grid(True, zorder=0)
    sns.scatterplot(
        data=df,
        x=x_col,
        y=y_col,
        hue="bolt dia rounded",
        edgecolor="black",
        zorder=2,
    )
    plt.plot(x_curve, y_curve, color="black", zorder=3)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / figure_name, dpi=PLOT_DPI)
    plt.close()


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
    plt.xlabel("Predicted load [N]")
    plt.ylabel("Observed max load [N]")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / figure_name, dpi=PLOT_DPI)
    plt.close()


def run_dimensional_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    out = add_pi_terms(df)

    clean_one = _clean_pi(out, ["pi1", "pi2", "Max Load [N]", "Density [kg/m^3]", "t [mm]"])
    X_log = np.log(clean_one[["pi2"]])
    y_log = np.log(clean_one["pi1"])
    power_one = LinearRegression().fit(X_log, y_log)
    clean_one["pi1_pred_power_one"] = np.exp(power_one.predict(X_log))
    clean_one["F_pred_DA"] = _back_to_force(clean_one, clean_one["pi1_pred_power_one"])

    clean_two = _clean_pi(out, ["pi1", "pi2", "pi3"])
    X_log_two = np.log(clean_two[["pi2", "pi3"]])
    y_log_two = np.log(clean_two["pi1"])
    power_two = LinearRegression().fit(X_log_two, y_log_two)

    clean_lin = _clean_pi(out, ["pi1", "pi2", "Max Load [N]", "Density [kg/m^3]", "t [mm]"])
    lin_model = LinearRegression().fit(clean_lin[["pi2"]], clean_lin["pi1"])
    clean_lin["pi1_pred_linear"] = lin_model.predict(clean_lin[["pi2"]])
    clean_lin["F_pred_linear"] = _back_to_force(clean_lin, clean_lin["pi1_pred_linear"])

    clean_poly = _clean_pi(out, ["pi1", "pi2", "Max Load [N]", "Density [kg/m^3]", "t [mm]"])
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_poly = poly.fit_transform(clean_poly[["pi2"]])
    poly_model = LinearRegression().fit(X_poly, clean_poly["pi1"])
    clean_poly["pi1_pred_poly2"] = poly_model.predict(X_poly)
    clean_poly["F_pred_poly2"] = _back_to_force(clean_poly, clean_poly["pi1_pred_poly2"])

    out["F_pred_DA"] = np.nan
    out.loc[clean_one.index, "F_pred_DA"] = clean_one["F_pred_DA"]

    x_curve_pi2 = np.linspace(clean_one["pi2"].min(), clean_one["pi2"].max(), 300)
    y_curve_pi2 = np.exp(power_one.intercept_) * x_curve_pi2 ** power_one.coef_[0]
    _save_scatter_with_curve(
        out.dropna(subset=["pi1", "pi2"]),
        "pi2",
        "pi1",
        x_curve_pi2,
        y_curve_pi2,
        "dimensional_pi1_vs_pi2.png",
        "Dimensional analysis: pi1 vs pi2",
        "D / t",
        "F / (rho g t^3)",
    )

    x_curve_pi3 = np.linspace(clean_two["pi3"].min(), clean_two["pi3"].max(), 300)
    mean_pi2 = float(clean_two["pi2"].mean())
    y_curve_pi3 = np.exp(power_two.intercept_) * mean_pi2 ** power_two.coef_[0] * x_curve_pi3 ** power_two.coef_[1]
    _save_scatter_with_curve(
        out.dropna(subset=["pi1", "pi3"]),
        "pi3",
        "pi1",
        x_curve_pi3,
        y_curve_pi3,
        "dimensional_pi1_vs_pi3.png",
        "Dimensional analysis: pi1 vs pi3",
        "d / t",
        "F / (rho g t^3)",
    )

    _save_pred_vs_obs(out.dropna(subset=["F_pred_DA"]), "F_pred_DA", "dimensional_best_pred_vs_obs.png", "Best dimensional model")

    summary_rows = [
        {
            "model": "pi_power_one_var",
            "equation": f"pi1 = {np.exp(power_one.intercept_):.6g} * pi2^{power_one.coef_[0]:.4f}",
            "r2_log_space": r2_score(y_log, power_one.predict(X_log)),
            "r2_original_force": r2_score(clean_one["Max Load [N]"], clean_one["F_pred_DA"]),
            "rmse_original_force": mean_squared_error(clean_one["Max Load [N]"], clean_one["F_pred_DA"], squared=False),
            "mae_original_force": mean_absolute_error(clean_one["Max Load [N]"], clean_one["F_pred_DA"]),
        },
        {
            "model": "pi_power_two_var",
            "equation": (
                f"pi1 = {np.exp(power_two.intercept_):.6g} * pi2^{power_two.coef_[0]:.4f} * pi3^{power_two.coef_[1]:.4f}"
            ),
            "r2_log_space": r2_score(y_log_two, power_two.predict(X_log_two)),
            "r2_original_force": np.nan,
            "rmse_original_force": np.nan,
            "mae_original_force": np.nan,
        },
        {
            "model": "pi_linear_one_var",
            "equation": f"pi1 = {lin_model.coef_[0]:.6g} * pi2 + {lin_model.intercept_:.6g}",
            "r2_log_space": np.nan,
            "r2_original_force": r2_score(clean_lin["Max Load [N]"], clean_lin["F_pred_linear"]),
            "rmse_original_force": mean_squared_error(clean_lin["Max Load [N]"], clean_lin["F_pred_linear"], squared=False),
            "mae_original_force": mean_absolute_error(clean_lin["Max Load [N]"], clean_lin["F_pred_linear"]),
        },
        {
            "model": "pi_poly2_one_var",
            "equation": (
                f"pi1 = {poly_model.coef_[1]:.6g} * pi2^2 + {poly_model.coef_[0]:.6g} * pi2 + {poly_model.intercept_:.6g}"
            ),
            "r2_log_space": np.nan,
            "r2_original_force": r2_score(clean_poly["Max Load [N]"], clean_poly["F_pred_poly2"]),
            "rmse_original_force": mean_squared_error(clean_poly["Max Load [N]"], clean_poly["F_pred_poly2"], squared=False),
            "mae_original_force": mean_absolute_error(clean_poly["Max Load [N]"], clean_poly["F_pred_poly2"]),
        },
    ]

    best_formula = {
        "alpha": float(np.exp(power_one.intercept_)),
        "beta_pi2": float(power_one.coef_[0]),
    }
    return out, pd.DataFrame(summary_rows), best_formula
