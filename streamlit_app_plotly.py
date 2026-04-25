"""
Streamlit + Plotly app for dose-response polynomial regression and basic ANOVA.

Expected Excel format, wide layout:
- First row contains concentrations across columns, for example: 0, 24, 120, 240, 720, 1440
- Replicates are listed below each concentration.
- If cell A1 is text, it is used as the default x-axis label and ignored as a concentration column.
- Multiple sheets are supported; each sheet is treated as a different response variable.

Run locally:
    streamlit run streamlit_app_plotly.py
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.stats as stats
import streamlit as st
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests


# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Dose-response Regression & ANOVA",
    page_icon="📈",
    layout="wide",
)


# -----------------------------
# Helper functions
# -----------------------------
@dataclass
class FitResult:
    model: object
    params: np.ndarray
    r2: float
    p_value: float
    y_pred_grid: np.ndarray
    x_grid: np.ndarray
    x_opt_continuous: Optional[float]
    y_opt_continuous: Optional[float]
    x_best_observed: float
    y_best_observed: float
    equation: str


def to_float(value) -> float:
    """Return float(value), or np.nan if conversion fails."""
    try:
        return float(value)
    except Exception:
        return np.nan


def fmt_num(value: Optional[float], digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{value:.{digits}g}"


def fmt_p(value: Optional[float]) -> str:
    if value is None or pd.isna(value):
        return "NA"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def make_example_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    concentrations = np.array([0, 24, 120, 240, 720, 1440], dtype=float)
    means = np.array([8.2, 15.8, 14.5, 12.7, 9.8, 6.5], dtype=float)
    rows = []
    for x, mean in zip(concentrations, means):
        reps = rng.normal(mean, 1.2, size=6)
        rows.extend([{"Concentration": x, "Response": float(y)} for y in reps])
    return pd.DataFrame(rows)


def parse_excel_wide_layout(excel_bytes: bytes, sheet_name: str) -> tuple[pd.DataFrame, str]:
    """Parse user's wide Excel layout into long format.

    First row = concentrations; rows below = replicates.
    A text value in A1 is used as x-axis label.
    """
    raw = pd.read_excel(BytesIO(excel_bytes), sheet_name=sheet_name, header=None)
    raw = raw.dropna(how="all").dropna(axis=1, how="all")

    if raw.empty or raw.shape[0] < 2:
        raise ValueError("The selected sheet is empty or does not contain replicate rows below the concentration row.")

    first_row = raw.iloc[0, :]

    # Default x label from A1 if A1 is text, otherwise generic label.
    a1 = raw.iat[0, 0]
    a1_as_num = to_float(a1)
    if isinstance(a1, str) and pd.isna(a1_as_num) and a1.strip():
        x_label = a1.strip()
    else:
        x_label = "Concentration"

    concentration_cols = []
    concentration_values = []
    for col in raw.columns:
        x = to_float(first_row[col])
        if not pd.isna(x):
            concentration_cols.append(col)
            concentration_values.append(float(x))

    if len(concentration_cols) < 2:
        raise ValueError(
            "I could not find at least two numeric concentrations in the first row. "
            "Use the first row for concentrations and put replicates below each concentration."
        )

    records = []
    for col, x in zip(concentration_cols, concentration_values):
        values = pd.to_numeric(raw.loc[1:, col], errors="coerce").dropna()
        for y in values:
            records.append({"Concentration": float(x), "Response": float(y)})

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No numeric replicate values were found below the concentration row.")

    return df, x_label


def summarize_groups(df_long: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df_long.groupby("Concentration", as_index=False)["Response"]
        .agg(n="count", mean="mean", sd="std")
        .sort_values("Concentration")
    )
    summary["sd"] = summary["sd"].fillna(0.0)
    summary["sem"] = summary["sd"] / np.sqrt(summary["n"].clip(lower=1))
    return summary


def design_matrix(x: np.ndarray, degree: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    columns = [np.ones_like(x)]
    for power in range(1, degree + 1):
        columns.append(x**power)
    return np.column_stack(columns)


def build_equation(params: np.ndarray, degree: int) -> str:
    terms = [fmt_num(params[0])]
    superscripts = {2: "²", 3: "³", 4: "⁴", 5: "⁵"}
    for power in range(1, degree + 1):
        coef = params[power]
        sign = "+" if coef >= 0 else "−"
        abs_coef = abs(coef)
        if power == 1:
            xpart = "x"
        else:
            xpart = f"x{superscripts.get(power, '^' + str(power))}"
        terms.append(f" {sign} {fmt_num(abs_coef)}·{xpart}")
    return "y = " + "".join(terms)


def compute_optimum_from_polynomial(
    params: np.ndarray,
    degree: int,
    xmin: float,
    xmax: float,
) -> tuple[Optional[float], Optional[float]]:
    """Find the maximum of the polynomial inside [xmin, xmax]."""
    candidates = [xmin, xmax]

    if degree >= 2:
        # Polynomial coefficients for np.roots must be in descending order.
        derivative_desc = [power * params[power] for power in range(degree, 0, -1)]
        roots = np.roots(derivative_desc)
        for root in roots:
            if abs(root.imag) < 1e-8:
                real_root = float(root.real)
                if xmin <= real_root <= xmax:
                    candidates.append(real_root)

    if not candidates:
        return None, None

    cand_x = np.array(candidates, dtype=float)
    cand_y = design_matrix(cand_x, degree) @ params
    idx = int(np.argmax(cand_y))
    return float(cand_x[idx]), float(cand_y[idx])


def fit_polynomial(
    df_long: pd.DataFrame,
    summary: pd.DataFrame,
    degree: int,
    fit_based_on: str,
    weighted: bool,
    weight_metric: str,
    x_min_plot: float,
    x_max_plot: float,
) -> FitResult:
    if fit_based_on == "Raw replicates":
        fit_df = df_long.copy()
        x = fit_df["Concentration"].to_numpy(dtype=float)
        y = fit_df["Response"].to_numpy(dtype=float)
        weights = None
    else:
        fit_df = summary.copy()
        x = fit_df["Concentration"].to_numpy(dtype=float)
        y = fit_df["mean"].to_numpy(dtype=float)
        weights = None
        if weighted:
            metric_col = "sem" if weight_metric == "SEM" else "sd"
            sigma = fit_df[metric_col].to_numpy(dtype=float)
            positive = sigma[sigma > 0]
            fallback = float(np.min(positive)) if len(positive) else 1.0
            sigma = np.where(sigma > 0, sigma, fallback)
            weights = 1.0 / (sigma**2)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if weights is not None:
        weights = weights[valid]

    if len(np.unique(x)) < degree + 1:
        raise ValueError(
            f"A degree-{degree} polynomial needs at least {degree + 1} different concentrations."
        )
    if len(y) <= degree + 1:
        raise ValueError(
            f"Not enough data points for degree-{degree} regression. Add more data or reduce the polynomial degree."
        )

    X = design_matrix(x, degree)
    if weights is None:
        model = sm.OLS(y, X).fit()
    else:
        model = sm.WLS(y, X, weights=weights).fit()

    params = np.asarray(model.params, dtype=float)
    x_grid = np.linspace(float(x_min_plot), float(x_max_plot), 600)
    y_pred_grid = design_matrix(x_grid, degree) @ params

    x_opt, y_opt = compute_optimum_from_polynomial(params, degree, float(x_min_plot), float(x_max_plot))

    best_row = summary.loc[summary["mean"].idxmax()]
    x_best = float(best_row["Concentration"])
    y_best = float(best_row["mean"])

    return FitResult(
        model=model,
        params=params,
        r2=float(model.rsquared),
        p_value=float(model.f_pvalue) if model.f_pvalue is not None else np.nan,
        y_pred_grid=y_pred_grid,
        x_grid=x_grid,
        x_opt_continuous=x_opt,
        y_opt_continuous=y_opt,
        x_best_observed=x_best,
        y_best_observed=y_best,
        equation=build_equation(params, degree),
    )


def interpretation_text(fit: FitResult, r2_good_threshold: float = 0.70) -> str:
    if pd.isna(fit.p_value):
        return "The global p-value could not be calculated for this model."

    p_part = (
        "The polynomial model is statistically significant overall"
        if fit.p_value < 0.05
        else "The polynomial model is not statistically significant overall"
    )
    r2_part = (
        "and R² suggests a good fit"
        if fit.r2 >= r2_good_threshold
        else "but R² is modest, so the fit should be interpreted cautiously"
    )

    warning = ""
    if fit.x_opt_continuous is not None:
        denom = max(abs(fit.x_best_observed), 1.0)
        relative_gap = abs(fit.x_opt_continuous - fit.x_best_observed) / denom
        if relative_gap > 0.50:
            warning = (
                " The continuous X_opt is far from the best tested concentration; "
                "in this case, report both values and avoid overinterpreting the mathematical maximum."
            )

    return f"{p_part} (p={fmt_p(fit.p_value)}) {r2_part} (R²={fit.r2:.3f}).{warning}"


def build_regression_figure(
    df_long: pd.DataFrame,
    summary: pd.DataFrame,
    fit: FitResult,
    graph_type: str,
    error_metric: str,
    show_raw_points: bool,
    show_mean_points: bool,
    show_fit: bool,
    show_xopt: str,
    x_label: str,
    y_label: str,
    title: str,
    jitter_percent: float,
) -> go.Figure:
    fig = go.Figure()
    error_col = "sem" if error_metric == "SEM" else "sd"

    if graph_type == "Bar chart":
        custom = np.column_stack([
            summary["n"].to_numpy(),
            summary["sd"].to_numpy(),
            summary["sem"].to_numpy(),
        ])
        fig.add_trace(
            go.Bar(
                x=summary["Concentration"],
                y=summary["mean"],
                error_y=dict(type="data", array=summary[error_col], visible=True),
                name=f"Mean ± {error_metric}",
                customdata=custom,
                hovertemplate=(
                    "Concentration: %{x}<br>"
                    "Mean: %{y:.4g}<br>"
                    "n: %{customdata[0]}<br>"
                    "SD: %{customdata[1]:.4g}<br>"
                    "SEM: %{customdata[2]:.4g}<extra></extra>"
                ),
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=summary["Concentration"],
                y=summary["mean"],
                mode="lines+markers" if show_mean_points else "lines",
                error_y=dict(type="data", array=summary[error_col], visible=True),
                name=f"Mean ± {error_metric}",
                hovertemplate=(
                    "Concentration: %{x}<br>"
                    "Mean: %{y:.4g}<extra></extra>"
                ),
            )
        )

    if show_raw_points:
        span = max(df_long["Concentration"].max() - df_long["Concentration"].min(), 1.0)
        rng = np.random.default_rng(7)
        jitter = rng.normal(0, jitter_percent / 100.0 * span, size=len(df_long)) if jitter_percent > 0 else 0
        fig.add_trace(
            go.Scatter(
                x=df_long["Concentration"].to_numpy(dtype=float) + jitter,
                y=df_long["Response"],
                mode="markers",
                name="Raw replicates",
                marker=dict(size=7, opacity=0.65),
                hovertemplate="Concentration: %{customdata}<br>Response: %{y:.4g}<extra></extra>",
                customdata=df_long["Concentration"],
            )
        )

    if show_fit:
        legend_name = (
            f"Fit: R²={fit.r2:.3f}; p={fmt_p(fit.p_value)}; "
            f"X_opt={fmt_num(fit.x_opt_continuous)}"
        )
        fig.add_trace(
            go.Scatter(
                x=fit.x_grid,
                y=fit.y_pred_grid,
                mode="lines",
                name=legend_name,
                line=dict(width=3),
                hovertemplate="x: %{x:.4g}<br>Predicted y: %{y:.4g}<extra></extra>",
            )
        )

    if show_xopt in ["Continuous X_opt", "Both"] and fit.x_opt_continuous is not None:
        fig.add_vline(
            x=fit.x_opt_continuous,
            line_dash="dash",
            annotation_text=f"X_opt={fmt_num(fit.x_opt_continuous)}",
            annotation_position="top right",
        )
        fig.add_hline(y=fit.y_opt_continuous, line_dash="dash")

    if show_xopt in ["Best tested concentration", "Both"]:
        fig.add_vline(
            x=fit.x_best_observed,
            line_dash="dot",
            annotation_text=f"Best tested={fmt_num(fit.x_best_observed)}",
            annotation_position="bottom right",
        )

    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title=y_label,
        template="plotly_white",
        hovermode="closest",
        legend=dict(x=1, y=1, xanchor="right", yanchor="top"),
        margin=dict(l=60, r=40, t=70, b=60),
    )
    return fig


def run_anova(df_long: pd.DataFrame) -> pd.DataFrame:
    work = df_long.copy()
    work["Group"] = work["Concentration"].map(lambda v: f"{v:g}")
    model = ols("Response ~ C(Group)", data=work).fit()
    table = anova_lm(model, typ=2)
    return table.reset_index().rename(columns={"index": "Source"})


def run_tukey(df_long: pd.DataFrame) -> pd.DataFrame:
    work = df_long.copy()
    groups = work["Concentration"].map(lambda v: f"{v:g}")
    tukey = pairwise_tukeyhsd(endog=work["Response"], groups=groups, alpha=0.05)
    data = tukey.summary().data
    return pd.DataFrame(data[1:], columns=data[0])


def run_bonferroni_pairs(df_long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = {k: v["Response"].to_numpy(dtype=float) for k, v in df_long.groupby("Concentration")}
    for g1, g2 in combinations(sorted(grouped.keys()), 2):
        t_stat, p_raw = stats.ttest_ind(grouped[g1], grouped[g2], equal_var=False, nan_policy="omit")
        rows.append({"group1": g1, "group2": g2, "t": t_stat, "p_raw": p_raw})
    out = pd.DataFrame(rows)
    if not out.empty:
        _, p_adj, _, _ = multipletests(out["p_raw"].fillna(1.0), method="bonferroni")
        out["p_bonferroni"] = p_adj
        out["significant_0.05"] = out["p_bonferroni"] < 0.05
    return out


def run_dunnett_style_vs_control(df_long: pd.DataFrame, control: float) -> pd.DataFrame:
    """Conservative Dunnett-style comparison using Bonferroni-corrected Welch t-tests.

    This is not the exact multivariate-t Dunnett test, but is useful when an exact Dunnett
    implementation is unavailable. The label in the app states this explicitly.
    """
    rows = []
    grouped = {k: v["Response"].to_numpy(dtype=float) for k, v in df_long.groupby("Concentration")}
    control_values = grouped[control]
    for group, values in sorted(grouped.items()):
        if group == control:
            continue
        t_stat, p_raw = stats.ttest_ind(control_values, values, equal_var=False, nan_policy="omit")
        rows.append({"control": control, "group": group, "t": t_stat, "p_raw": p_raw})
    out = pd.DataFrame(rows)
    if not out.empty:
        _, p_adj, _, _ = multipletests(out["p_raw"].fillna(1.0), method="bonferroni")
        out["p_adjusted"] = p_adj
        out["significant_0.05"] = out["p_adjusted"] < 0.05
    return out


# -----------------------------
# UI
# -----------------------------
st.title("Dose-response regression & ANOVA with Plotly")
st.caption("Interactive Streamlit app for Excel-based concentration-response datasets.")

with st.sidebar:
    st.header("Input")
    uploaded = st.file_uploader("Upload Excel file", type=["xlsx", "xls"])

    if uploaded is not None:
        excel_bytes = uploaded.getvalue()
        xls = pd.ExcelFile(BytesIO(excel_bytes))
        sheet = st.selectbox("Sheet / response variable", xls.sheet_names)
        try:
            df_long, parsed_x_label = parse_excel_wide_layout(excel_bytes, sheet)
        except Exception as exc:
            st.error(str(exc))
            st.stop()
    else:
        st.info("No Excel file uploaded. The app is using example data.")
        df_long = make_example_data()
        sheet = "Example response"
        parsed_x_label = "Concentration"

    st.header("Labels")
    x_label = st.text_input("X-axis label", value=parsed_x_label)
    y_label = st.text_input("Y-axis label", value=sheet)

summary = summarize_groups(df_long)

if summary["Concentration"].nunique() < 3:
    st.error("At least three different concentrations are recommended for polynomial regression.")
    st.stop()

regression_tab, anova_tab, data_tab = st.tabs(["Regression", "ANOVA", "Data"])

with regression_tab:
    controls, output = st.columns([0.30, 0.70], gap="large")

    with controls:
        st.subheader("Regression settings")
        degree = st.selectbox("Polynomial degree", options=[1, 2, 3], index=1)
        fit_based_on = st.radio(
            "Fit based on",
            options=["Group means", "Raw replicates"],
            index=0,
            help="Use group means for dose-response summaries; use raw replicates when you want every replicate to contribute directly to the fit.",
        )
        weighted = st.checkbox(
            "Weighted fit",
            value=True,
            disabled=(fit_based_on == "Raw replicates"),
            help="Available when fitting group means. SEM weighting is usually preferable when the fitted points are means.",
        )
        weight_metric = st.radio(
            "Weight/error metric",
            options=["SEM", "SD"],
            index=0,
            horizontal=True,
            help="SEM describes uncertainty of the mean; SD describes spread among replicates.",
        )

        st.subheader("Plot settings")
        graph_type = st.radio("Graph type", options=["Bar chart", "Line chart"], index=0)
        show_raw_points = st.checkbox("Show raw replicate points", value=True)
        show_mean_points = st.checkbox("Show mean markers", value=True)
        show_fit = st.checkbox("Show polynomial fit", value=True)
        show_xopt = st.selectbox(
            "X_opt marker",
            options=["Both", "Continuous X_opt", "Best tested concentration", "None"],
            index=0,
        )
        jitter_percent = st.slider(
            "Raw-point horizontal jitter (%)",
            min_value=0.0,
            max_value=3.0,
            value=0.4,
            step=0.1,
        )

        xmin_data = float(summary["Concentration"].min())
        xmax_data = float(summary["Concentration"].max())
        st.subheader("X range for curve")
        x_min_plot, x_max_plot = st.slider(
            "Curve range",
            min_value=xmin_data,
            max_value=xmax_data,
            value=(xmin_data, xmax_data),
        )
        title = st.text_input("Plot title", value=f"{sheet}: dose-response")

    with output:
        try:
            fit = fit_polynomial(
                df_long=df_long,
                summary=summary,
                degree=degree,
                fit_based_on=fit_based_on,
                weighted=weighted and fit_based_on == "Group means",
                weight_metric=weight_metric,
                x_min_plot=x_min_plot,
                x_max_plot=x_max_plot,
            )
        except Exception as exc:
            st.error(str(exc))
            st.stop()

        fig = build_regression_figure(
            df_long=df_long,
            summary=summary,
            fit=fit,
            graph_type=graph_type,
            error_metric=weight_metric,
            show_raw_points=show_raw_points,
            show_mean_points=show_mean_points,
            show_fit=show_fit,
            show_xopt=show_xopt,
            x_label=x_label,
            y_label=y_label,
            title=title,
            jitter_percent=jitter_percent,
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={
                "displaylogo": False,
                "toImageButtonOptions": {
                    "format": "png",
                    "filename": "dose_response_plot",
                    "height": 900,
                    "width": 1400,
                    "scale": 3,
                },
            },
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("R²", f"{fit.r2:.3f}")
        c2.metric("Overall p-value", fmt_p(fit.p_value))
        c3.metric("Continuous X_opt", fmt_num(fit.x_opt_continuous))
        c4.metric("Best tested concentration", fmt_num(fit.x_best_observed))

        st.markdown("#### Results")
        st.info(interpretation_text(fit))
        st.code(fit.equation, language="text")

        results_df = pd.DataFrame(
            {
                "parameter": ["degree", "fit_based_on", "weighted", "weight_metric", "equation", "r2", "p_value", "continuous_x_opt", "continuous_y_opt", "best_tested_x", "best_tested_y"],
                "value": [
                    degree,
                    fit_based_on,
                    weighted and fit_based_on == "Group means",
                    weight_metric,
                    fit.equation,
                    fit.r2,
                    fit.p_value,
                    fit.x_opt_continuous,
                    fit.y_opt_continuous,
                    fit.x_best_observed,
                    fit.y_best_observed,
                ],
            }
        )

        st.download_button(
            "Download regression results CSV",
            data=results_df.to_csv(index=False).encode("utf-8"),
            file_name="regression_results.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download interactive Plotly HTML",
            data=fig.to_html(include_plotlyjs="cdn").encode("utf-8"),
            file_name="dose_response_interactive.html",
            mime="text/html",
        )
        try:
            png_bytes = fig.to_image(format="png", scale=3, width=1400, height=900)
            st.download_button(
                "Download static PNG",
                data=png_bytes,
                file_name="dose_response_plot.png",
                mime="image/png",
            )
        except Exception:
            st.warning(
                "PNG export requires Kaleido and a compatible Chrome/Chromium installation. "
                "The interactive HTML download still works."
            )

with anova_tab:
    st.subheader("One-way ANOVA")
    st.caption("Uses raw replicates grouped by concentration.")

    anova_plot = go.Figure()
    anova_plot.add_trace(
        go.Box(
            x=df_long["Concentration"].map(lambda v: f"{v:g}"),
            y=df_long["Response"],
            boxpoints="all",
            name="Raw data",
        )
    )
    anova_plot.update_layout(
        title=f"{sheet}: raw replicate distribution by concentration",
        xaxis_title=x_label,
        yaxis_title=y_label,
        template="plotly_white",
        showlegend=False,
    )
    st.plotly_chart(anova_plot, use_container_width=True, config={"displaylogo": False})

    try:
        anova_table = run_anova(df_long)
        st.markdown("#### ANOVA table")
        st.dataframe(anova_table, use_container_width=True)
        st.download_button(
            "Download ANOVA CSV",
            data=anova_table.to_csv(index=False).encode("utf-8"),
            file_name="anova_table.csv",
            mime="text/csv",
        )
    except Exception as exc:
        st.error(f"ANOVA could not be calculated: {exc}")

    posthoc = st.selectbox(
        "Post hoc test",
        options=["Tukey HSD", "Bonferroni pairwise", "Dunnett-style vs control"],
        index=0,
    )

    try:
        if posthoc == "Tukey HSD":
            posthoc_df = run_tukey(df_long)
            st.caption("Tukey HSD compares all pairs while controlling family-wise error rate.")
        elif posthoc == "Bonferroni pairwise":
            posthoc_df = run_bonferroni_pairs(df_long)
            st.caption("Welch t-tests for all pairs with Bonferroni correction.")
        else:
            control = st.selectbox("Control concentration", options=sorted(df_long["Concentration"].unique()), index=0)
            posthoc_df = run_dunnett_style_vs_control(df_long, control)
            st.caption(
                "Conservative Dunnett-style output: control-vs-treatment Welch t-tests with Bonferroni correction. "
                "This is not the exact multivariate-t Dunnett test."
            )

        st.markdown("#### Post hoc results")
        st.dataframe(posthoc_df, use_container_width=True)
        st.download_button(
            "Download post hoc CSV",
            data=posthoc_df.to_csv(index=False).encode("utf-8"),
            file_name="posthoc_results.csv",
            mime="text/csv",
        )
    except Exception as exc:
        st.error(f"Post hoc test could not be calculated: {exc}")

with data_tab:
    st.subheader("Parsed data")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Long-format raw replicates")
        st.dataframe(df_long, use_container_width=True)
        st.download_button(
            "Download long-format data CSV",
            data=df_long.to_csv(index=False).encode("utf-8"),
            file_name="parsed_long_data.csv",
            mime="text/csv",
        )
    with right:
        st.markdown("#### Group summary")
        st.dataframe(summary, use_container_width=True)
        st.download_button(
            "Download summary CSV",
            data=summary.to_csv(index=False).encode("utf-8"),
            file_name="group_summary.csv",
            mime="text/csv",
        )
