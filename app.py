
from flask import Flask, abort, render_template, request, redirect, url_for
from datetime import date

from data_source import load_dataset
import pandas as pd
import plotly.express as px
import plotly.io as pio
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PERSONAL = os.path.join(
    BASE_DIR, "data", "processed", "humanos_cleaned.csv"
)

DEMO = os.path.join(
    BASE_DIR, "demo_data", "humanos_demo.csv"
)

TABLES = os.path.join(BASE_DIR, "tables")


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

df, DATA_MODE = load_dataset(
    PERSONAL, DEMO, os.environ.get("HUMANOS_DATA_MODE", "demo")
)


# Precision analytics palette (aligned with style.css semantic channels)
PROD = "#0F766E"
DEEP = "#2563EB"
STRESS = "#D9532F"
MOOD = "#7C3AED"
GREY = "#64748B"


# --------------------------------------------------
# GENERAL HELPERS
# --------------------------------------------------

def numeric(data, col):
    """Return a numeric version of a column."""
    if col not in data.columns:
        return pd.Series(dtype="float64")

    return pd.to_numeric(
        data[col],
        errors="coerce"
    )


def average(col, data=None):
    """Calculate a column average without replacing missing values."""
    frame = df if data is None else data
    values = numeric(frame, col).dropna()

    if values.empty:
        return None

    return round(values.mean(), 2)


def load_csv(name):
    """Load a supporting results CSV if it exists."""
    path = os.path.join(TABLES, name)

    if not os.path.exists(path):
        return None

    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError):
        return None


def html(fig):
    """Convert a Plotly figure into HTML."""
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=False,
        config={
            "responsive": True,
            "displaylogo": False,
            "displayModeBar": False
        }
    )


# --------------------------------------------------
# CHART STYLING
# --------------------------------------------------

def style(fig, x=None, y=None, zero=False):

    fig.update_layout(
        template="plotly_white",

        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",

        font=dict(
            color="#3A434A",
            size=12,
            family="IBM Plex Sans, Segoe UI, Arial, sans-serif"
        ),

        margin=dict(
            l=52,
            r=24,
            t=52,
            b=46
        ),

        title=dict(
            x=0.02,
            xref="container",
            y=0.96,
            yref="container",
            font=dict(
                size=14,
                color="#12171A",
                family="IBM Plex Sans, Segoe UI, Arial, sans-serif"
            )
        ),

        legend=dict(
            orientation="h",
            x=0,
            y=1.12,
            title=None,
            font=dict(size=11, color="#3A434A")
        ),

        xaxis_title=x,
        yaxis_title=y,

        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#DCE1DD",
            font=dict(
                color="#12171A",
                size=12,
                family="IBM Plex Sans, Segoe UI, Arial, sans-serif"
            )
        ),

        hovermode="closest",
        bargap=0.3
    )

    fig.update_xaxes(
        showgrid=False,
        showline=True,
        linecolor="#DCE1DD",
        ticks="outside",
        tickcolor="#DCE1DD",
        tickfont=dict(color="#606B73", size=11),
        title_font=dict(color="#3A434A", size=12),
        zeroline=False
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E6EAE7",
        gridwidth=1,
        showline=False,
        tickfont=dict(color="#606B73", size=11),
        title_font=dict(color="#3A434A", size=12),
        zeroline=False
    )

    if zero:
        fig.update_yaxes(rangemode="tozero")

    return fig


def direct_labels(fig):
    """Label each line at its last available point."""

    notes = []

    for trace in fig.data:

        if not trace.name or trace.x is None or trace.y is None:
            continue

        points = [
            (x, y)
            for x, y in zip(trace.x, trace.y)
            if pd.notna(y)
        ]

        if not points:
            continue

        colour = getattr(trace.line, "color", None)

        if not colour:
            continue

        notes.append(
            dict(
                x=points[-1][0],
                y=points[-1][1],
                xref="x",
                yref="y",
                text=trace.name,
                showarrow=False,
                xanchor="left",
                xshift=8,
                font=dict(
                    color=colour,
                    size=13
                )
            )
        )

    existing = list(fig.layout.annotations or [])

    fig.update_layout(
        showlegend=False,
        annotations=existing + notes,
        margin=dict(
            l=48,
            r=96,
            t=52,
            b=44
        )
    )

    return fig


# --------------------------------------------------
# MINI CHARTS
# --------------------------------------------------

def mini(col, data=None, w=88, h=22, pad=3):
    """Generate points for an inline sparkline."""
    frame = df if data is None else data
    values = numeric(frame, col).dropna().tolist()

    if len(values) < 2:
        return None

    low = min(values)
    high = max(values)

    points = [
        (
            i / (len(values) - 1) * w,
            h - pad - (
                (value - low) / ((high - low) or 1)
            ) * (h - 2 * pad)
        )
        for i, value in enumerate(values)
    ]

    return dict(
        points=" ".join(
            "%.1f,%.1f" % point
            for point in points
        ),
        cx=round(points[-1][0], 1),
        cy=round(points[-1][1], 1),
        lo=round(low, 1),
        hi=round(high, 1)
    )


def telemetry_series(data):
    """Build reconciled per-day telemetry JSON for the interactive KPI switcher."""
    if data.empty or "date" not in data.columns:
        return []

    frame = data.sort_values("date").copy()
    records = []

    def num_val(row, col):
        if col not in frame.columns:
            return None
        v = pd.to_numeric(row[col], errors="coerce")
        return None if pd.isna(v) else round(float(v), 2)

    for _, row in frame.iterrows():
        records.append(dict(
            iso=row["date"].strftime("%Y-%m-%d"),
            ts=int(row["date"].timestamp() * 1000),
            date=row["date"].strftime("%d %b %Y"),
            dow=row["date"].strftime("%a"),
            prod=num_val(row, "productivity"),
            deep=num_val(row, "deep_work"),
            stress=num_val(row, "stress_level"),
            mood=num_val(row, "mood"),
            sleep=num_val(row, "sleep_hours"),
            exercise=str(row["exercise"]) if "exercise" in frame.columns and pd.notna(row["exercise"]) else None
        ))

    return records


# --------------------------------------------------
# STATISTICAL INSIGHTS
# --------------------------------------------------

def insights(data=None):

    base = df if data is None else data
    data = base.copy()

    data["productivity"] = numeric(
        data, "productivity"
    )

    data = data.dropna(
        subset=["productivity"]
    )

    out = dict(
        hi=None,
        hi_date="Unavailable",
        lo=None,
        lo_date="Unavailable"
    )

    if not data.empty:

        high = data.loc[
            data["productivity"].idxmax()
        ]

        low = data.loc[
            data["productivity"].idxmin()
        ]

        out.update(
            hi=high["productivity"],
            hi_date=high["date"].strftime("%d %b %Y"),
            lo=low["productivity"],
            lo_date=low["date"].strftime("%d %b %Y")
        )

    labels = {
        "stress_level": "Stress",
        "social_contact_num": "Social contact",
        "mood": "Mood",
        "energy": "Energy",
        "sleep_hours": "Sleep",
        "exercise_yn": "Exercise",
        "meals_quality_num": "Meal quality"
    }

    found = []

    for col, label in labels.items():

        if col not in base.columns:
            continue

        pair = pd.DataFrame({
            "x": numeric(base, col),
            "y": numeric(base, "productivity")
        }).dropna()

        if len(pair) < 3:
            continue

        correlation = pair["x"].corr(
            pair["y"],
            method="spearman"
        )

        if pd.isna(correlation):
            continue

        found.append(
            dict(
                label=label,
                rho=round(correlation, 3),
                n=len(pair),
                direction=(
                    "Positive" if correlation > 0
                    else "Negative" if correlation < 0
                    else "None"
                )
            )
        )

    out["top"] = (
        max(found, key=lambda item: abs(item["rho"]))
        if found
        else dict(
            label="Unavailable",
            rho=0,
            n=0,
            direction="Unavailable"
        )
    )

    return out


# --------------------------------------------------
# EXPLORATORY CHARTS
# --------------------------------------------------

def exploration(data):

    charts = []

    f = data.copy()

    # Convert relevant columns safely.
    for col in [
        "productivity",
        "stress_level",
        "mood",
        "energy"
    ]:
        if col in f.columns:
            f[col] = numeric(f, col)

    # 1. Productivity over time

    if {"date", "productivity"}.issubset(f.columns):

        prod_data = f.dropna(
            subset=["productivity"]
        )

        if not prod_data.empty:

            prod = px.line(
                prod_data,
                x="date",
                y="productivity",
                title="Productivity over time",
                color_discrete_sequence=[PROD]
            )

            best = prod_data.loc[
                prod_data["productivity"].idxmax()
            ]

            prod.add_annotation(
                x=best["date"],
                y=best["productivity"],
                text="Best day: %g" % best["productivity"],
                showarrow=False,
                yshift=14,
                font=dict(size=13)
            )

            style(
                prod,
                None,
                "Productivity (0 to 5)",
                zero=True
            ).update_layout(
                hovermode="x unified",
                showlegend=False
            )

            charts.append(prod)

    # 2. Stress over time

    if {"date", "stress_level"}.issubset(f.columns):

        stress_data = f.dropna(
            subset=["stress_level"]
        )

        if not stress_data.empty:

            stress = px.line(
                stress_data,
                x="date",
                y="stress_level",
                title="Stress over time",
                color_discrete_sequence=[STRESS]
            )

            style(
                stress,
                None,
                "Stress (0 to 5)",
                zero=True
            ).update_layout(
                hovermode="x unified",
                showlegend=False
            )

            charts.append(stress)

    # 3. Mood and energy over time

    if {"date", "mood", "energy"}.issubset(f.columns):

        mood_data = f[
            ["date", "mood", "energy"]
        ].melt(
            id_vars=["date"],
            value_vars=["mood", "energy"],
            var_name="Variable",
            value_name="Score"
        )

        mood_data["Variable"] = (
            mood_data["Variable"].str.capitalize()
        )

        mood_data = mood_data.dropna(
            subset=["Score"]
        )

        if not mood_data.empty:

            mood_data = mood_data.sort_values("date")

            mood = px.line(
                mood_data,
                x="date",
                y="Score",
                color="Variable",
                line_dash="Variable",
                line_dash_sequence=["solid", "dot"],
                color_discrete_map={
                    "Mood": MOOD,
                    "Energy": GREY
                },
                title="Mood and energy over time"
            )

            style(
                mood,
                None,
                "Score",
                zero=True
            ).update_layout(
                hovermode="x unified",
                legend=dict(
                    orientation="h",
                    x=0,
                    y=1.15,
                    title=None
                ),
                margin=dict(l=52, r=24, t=64, b=46)
            )

            charts.append(mood)

    # 4. Stress against productivity

    if {"stress_level", "productivity"}.issubset(f.columns):

        scatter_data = f.dropna(
            subset=[
                "stress_level",
                "productivity"
            ]
        )

        if not scatter_data.empty:

            try:
                scatter = px.scatter(
                    scatter_data,
                    x="stress_level",
                    y="productivity",
                    trendline="ols",
                    opacity=0.5,
                    title="Stress against productivity",
                    color_discrete_sequence=[PROD],
                    trendline_color_override=GREY
                )

            except (ImportError, ValueError):
                scatter = px.scatter(
                    scatter_data,
                    x="stress_level",
                    y="productivity",
                    opacity=0.5,
                    title="Stress against productivity",
                    color_discrete_sequence=[PROD]
                )

            scatter.update_traces(
                marker=dict(size=9),
                selector=dict(mode="markers")
            )

            style(
                scatter,
                "Stress level",
                "Productivity",
                zero=True
            ).update_layout(
                showlegend=False
            )

            charts.append(scatter)

    return [
        html(chart)
        for chart in charts
    ]


# --------------------------------------------------
# MACHINE LEARNING
# --------------------------------------------------

def ml_section():

    # Bundled model results come from the synthetic dataset.
    if DATA_MODE != "demo":
        return dict(ml_ok=False)

    comparison = load_csv(
        "25_ml_model_comparison.csv"
    )

    importance = load_csv(
        "25_ml_feature_importance.csv"
    )

    folds = load_csv(
        "25_ml_fold_results.csv"
    )

    if any(
        table is None or table.empty
        for table in (
            comparison,
            importance,
            folds
        )
    ):
        return dict(ml_ok=False)

    model_col = (
        "Model"
        if "Model" in comparison.columns
        else "model"
    )

    required_comparison = {
        model_col,
        "MAE",
        "RMSE"
    }

    required_importance = {
        "Feature",
        "Importance"
    }

    required_folds = {
        "Fold",
        "R2",
        "Model"
    }

    if not required_comparison.issubset(comparison.columns):
        return dict(ml_ok=False)

    if not required_importance.issubset(importance.columns):
        return dict(ml_ok=False)

    if not required_folds.issubset(folds.columns):
        return dict(ml_ok=False)

    comparison = comparison.copy()
    importance = importance.copy()
    folds = folds.copy()

    comparison["MAE"] = pd.to_numeric(
        comparison["MAE"],
        errors="coerce"
    )

    comparison["RMSE"] = pd.to_numeric(
        comparison["RMSE"],
        errors="coerce"
    )

    comparison = comparison.dropna(
        subset=["MAE", "RMSE"]
    )

    if comparison.empty:
        return dict(ml_ok=False)

    # 1. Prediction error

    f1 = px.bar(
        comparison,
        x=["MAE", "RMSE"],
        y=model_col,
        orientation="h",
        barmode="group",
        text_auto=".2f",
        title="Prediction error",
        color_discrete_sequence=[
            DEEP,
            GREY
        ],
        labels={
            "value": "Error (score points)",
            "variable": "Metric",
            model_col: "Model"
        }
    )

    style(
        f1,
        "Error (score points)",
        None
    )

    f1.update_layout(
        legend=dict(
            orientation="h",
            x=0,
            y=-0.26,
            yanchor="top",
            title=None
        ),
        margin=dict(
            l=155,
            r=48,
            t=52,
            b=80
        ),
        bargap=0.4,
        bargroupgap=0.12
    )

    f1.update_yaxes(ticksuffix="  ")

    f1.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    # 2. Performance across validation folds

    folds["Fold"] = pd.to_numeric(
        folds["Fold"],
        errors="coerce"
    )

    folds["R2"] = pd.to_numeric(
        folds["R2"],
        errors="coerce"
    )

    folds = folds.dropna(
        subset=["Fold", "R2", "Model"]
    ).sort_values("Fold")

    if folds.empty:
        return dict(ml_ok=False)

    f2 = px.line(
        folds,
        x="Fold",
        y="R2",
        color="Model",
        markers=True,
        title="Performance across validation folds",
        color_discrete_sequence=[
            PROD,
            STRESS,
            MOOD
        ],
        labels={
            "Fold": "Validation fold",
            "R2": "R²",
            "Model": "Model"
        }
    )

    f2.add_hline(
        y=0,
        line_dash="dash",
        line_color=GREY,
        annotation_text="Zero baseline",
        annotation_position="top right",
        annotation_font=dict(size=10, color=GREY)
    )

    style(
        f2,
        "Validation fold",
        "R²"
    )

    f2.update_xaxes(
        dtick=1,
        range=[
            max(0, folds["Fold"].min() - 0.25),
            folds["Fold"].max() + 0.25
        ]
    )

    f2.update_layout(
        hovermode="x unified",
        legend=dict(
            orientation="h",
            x=0,
            y=-0.26,
            yanchor="top",
            title=None
        ),
        margin=dict(
            l=55,
            r=24,
            t=52,
            b=84
        )
    )

    f2.update_traces(
        marker=dict(size=7),
        line=dict(width=2)
    )

    # 3. Feature importance

    importance["Importance"] = pd.to_numeric(
        importance["Importance"],
        errors="coerce"
    )

    importance = importance.dropna(
        subset=["Importance", "Feature"]
    )

    if importance.empty:
        return dict(ml_ok=False)

    importance["Feature"] = (
        importance["Feature"]
        .astype(str)
        .str.replace("_", " ", regex=False)
        .str.title()
    )

    importance = importance.sort_values(
        "Importance",
        ascending=True
    )

    f3 = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        text_auto=".3f",
        title="Random forest feature importance",
        color_discrete_sequence=[DEEP],
        labels={
            "Importance": "Importance",
            "Feature": ""
        }
    )

    style(
        f3,
        "Feature importance",
        None
    )

    f3.update_layout(
        showlegend=False,
        margin=dict(
            l=135,
            r=55,
            t=56,
            b=46
        )
    )

    f3.update_yaxes(ticksuffix="  ")

    f3.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    # Model comparison results

    best = comparison.loc[
        comparison["MAE"].idxmin()
    ]

    rows = []

    for _, row in comparison.iterrows():

        rows.append(
            dict(
                name=row[model_col],
                MAE=row["MAE"],
                RMSE=row["RMSE"],
                R2=(float(row["R2"]) if "R2" in row and pd.notna(row["R2"]) else None)
            )
        )

    return dict(
        ml_ok=True,
        ml_rows=rows,
        best_name=best[model_col],
        best_mae=best["MAE"],
        ml_charts=[
            html(f1),
            html(f2),
            html(f3)
        ]
    )


# --------------------------------------------------
# MAIN DASHBOARD
# --------------------------------------------------

@app.route("/")
def index():

    filtered = df.copy()

    start = request.args.get("start_date")
    end = request.args.get("end_date")

    min_date = df["date"].min().strftime("%Y-%m-%d") if not df.empty else ""
    max_date = df["date"].max().strftime("%Y-%m-%d") if not df.empty else ""

    date_error = None
    swap_url = None
    status_code = 200

    # Accept only calendar dates, and reject reversed ranges with inline recovery.
    def parse_date(value):
        if not value:
            return None, None
        try:
            parsed = date.fromisoformat(value)
        except ValueError:
            return None, "Dates must use YYYY-MM-DD format."
        if parsed.isoformat() != value:
            return None, "Dates must use YYYY-MM-DD format."
        return pd.Timestamp(parsed), None

    start_date, start_err = parse_date(start)
    end_date, end_err = parse_date(end)

    if start_err or end_err:
        date_error = start_err or end_err
        status_code = 400
    elif start_date is not None and end_date is not None and start_date > end_date:
        date_error = "Start date must be on or before end date."
        swap_url = url_for("index", start_date=end, end_date=start)
        status_code = 400
    else:
        if start_date is not None:
            filtered = filtered[filtered["date"] >= start_date]
        if end_date is not None:
            filtered = filtered[filtered["date"] <= end_date]

    # Date presets (stay anchored at top workbench).

    last = df["date"].max()

    presets = [
        dict(
            label="All days",
            url=url_for("index"),
            active=not (start or end)
        )
    ]

    for label, days in (
        ("Last 30 days", 30),
        ("Last 90 days", 90)
    ):

        date_from = (
            last - pd.Timedelta(days=days)
        ).strftime("%Y-%m-%d")

        presets.append(
            dict(
                label=label,
                url=url_for("index", start_date=date_from),
                active=(
                    start == date_from
                    and not end
                )
            )
        )

    # Reconcile telemetry, KPI averages, and insights strictly with filtered data.
    empty_range = filtered.empty and date_error is None

    if empty_range:
        ins = dict(
            hi=None,
            hi_date="No data",
            lo=None,
            lo_date="No data",
            top=dict(label="Unavailable", rho=0, n=0, direction="Unavailable")
        )
        date_range_label = "%s – %s" % (start or min_date, end or max_date)
        minis = dict(prod=None, deep=None, stress=None, mood=None)
        avg_prod = avg_deep = avg_stress = avg_mood = None
        spark_vals = []
        spark_dates = []
    else:
        active_frame = filtered
        ins = insights(active_frame)
        spark_frame = pd.DataFrame({
            "date": active_frame["date"],
            "productivity": numeric(active_frame, "productivity")
        }).dropna(subset=["productivity"]).sort_values("date")

        date_range_label = (
            "%s – %s" % (
                active_frame["date"].min().strftime("%d %b %Y"),
                active_frame["date"].max().strftime("%d %b %Y")
            )
            if not active_frame.empty and "date" in active_frame.columns
            else "No dates"
        )
        minis = dict(
            prod=mini("productivity", active_frame),
            deep=mini("deep_work", active_frame),
            stress=mini("stress_level", active_frame),
            mood=mini("mood", active_frame)
        )
        avg_prod = average("productivity", active_frame)
        avg_deep = average("deep_work", active_frame)
        avg_stress = average("stress_level", active_frame)
        avg_mood = average("mood", active_frame)
        spark_vals = spark_frame["productivity"].round(2).tolist()
        spark_dates = (
            spark_frame["date"].dt.strftime("%d %b %Y").tolist()
            if not spark_frame.empty
            else []
        )

    return render_template(
        "index.html",

        mode=DATA_MODE,

        n=len(df),
        n_filtered=len(filtered),
        date_range_label=date_range_label,
        empty_range=empty_range,
        date_error=date_error,
        swap_url=swap_url,
        min_date=min_date,
        max_date=max_date,

        start_date=start,
        end_date=end,

        presets=presets,

        telemetry=telemetry_series(filtered) if not empty_range else [],

        spark=spark_vals,
        spark_dates=spark_dates,

        minis=minis,

        avg_prod=avg_prod,
        avg_deep=avg_deep,
        avg_stress=avg_stress,
        avg_mood=avg_mood,

        charts=(
            exploration(filtered)
            if not empty_range
            else []
        ),

        **ins,
        **ml_section()
    ), status_code


# --------------------------------------------------
# LEGACY ROUTES
# --------------------------------------------------

for route, anchor in (
    ("/analysis", "exploration"),
    ("/statistics", "statistics"),
    ("/machine-learning", "machine-learning"),
    ("/about", "about")
):

    app.add_url_rule(
        route,
        anchor,
        lambda a=anchor: redirect(
            url_for("index") + "#" + a
        )
    )


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    app.run(debug=False)
