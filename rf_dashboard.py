"""
Interactive SHAP dashboard (explainerdashboard) for the run_rf.py random forest.

For each run in run_rf.RUNS, rebuilds the model exactly as run_rf.py does (same data loading,
detrending, grid and leave-one-year-out tuning), refits it on all months, and makes an
explainerdashboard for it. All dashboards are served from one ExplainerHub index page.
Nothing is written to S3.

Usage (one dashboard per glacier in GLACIERS and run in run_rf.RUNS):
    pixi run -e dashboard rf-dashboard                       # hub with every run, http://localhost:8050
    RUN=2015_2025_melange pixi run -e dashboard rf-dashboard # hub with just that run
    PORT=8051 pixi run -e dashboard rf-dashboard

Note: the dashboard's metrics, residuals and permutation importances are computed on the
same months the model was fit on, so they are in-sample and optimistic. The honest
(held-out-year) scores are the ones run_rf.py writes to modelresults.md.
"""
import os
from urllib.parse import quote

import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, dcc, html
from explainerdashboard import ExplainerDashboard, ExplainerHub, RegressionExplainer
from explainerdashboard.custom import ExplainerComponent
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut

import run_rf
from run_rf import DETREND, N_TREES, PARAM_GRID, RESOLUTION, RUNS, SEED, TARGET, detrend, load_data

# Glaciers in the hub: display name -> data file (same layout as run_rf.DATA_PATH)
GLACIERS = {
    "Zachariæ": "s3://gaia/cjense/data/testmodel/zach_non_spatial.parquet",
    "79N":      "s3://gaia/cjense/data/testmodel/79N_non_spatial.parquet",
}

RUN  = os.environ.get("RUN", "all")   # "all" = every run in run_rf.RUNS, or one run name (for every glacier)
PORT = int(os.environ.get("PORT", 8050))
if RUN != "all" and RUN not in RUNS:
    raise ValueError(f"Unknown RUN '{RUN}'. Choose 'all' or one of {list(RUNS)}.")

def build_model(start: str, end: str, features: list):
    """Same steps as run_rf.run_model up to the final fit."""
    raw = load_data(start, end, features)
    df = detrend(raw) if DETREND else raw
    X, y = df[features], df[TARGET]
    search = GridSearchCV(
        RandomForestRegressor(n_estimators=N_TREES, random_state=SEED, n_jobs=-1),
        PARAM_GRID, cv=LeaveOneGroupOut(), scoring="neg_root_mean_squared_error", n_jobs=1,
    )
    search.fit(X, y, groups=df.index.year)
    print(f"Best params: {search.best_params_}  (leave-one-year-out CV RMSE {-search.best_score_:.4f})")
    model = search.best_estimator_.fit(X, y)
    # Month labels become the dashboard's row ids (used in the "Individual Predictions" tab)
    X.index = X.index.strftime("%Y-%m")
    y.index = X.index
    return model, X, y


class TimeDependenceTab(ExplainerComponent):
    """SHAP dependence plot (feature value vs. its SHAP value) with points coloured by time
    instead of by another feature: by year to see drift, or by month of year to see seasonality."""

    def __init__(self, explainer, title="Dependence over time", name=None):
        super().__init__(explainer, title, name)
        # The explainer keeps the original row labels ("YYYY-MM", see build_model) in idxs; X itself is renumbered
        self.months = pd.to_datetime(pd.Index(explainer.idxs), format="%Y-%m")
        self.shap_df = explainer.get_shap_values_df()
        self.features = explainer.columns_ranked_by_shap()

    def layout(self):
        return dbc.Card([
            dbc.CardHeader(html.H3("SHAP dependence, coloured by time")),
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([dbc.Label("Feature"),
                             dcc.Dropdown(id="time-dep-feature-" + self.name, value=self.features[0],
                                          options=[{"label": f, "value": f} for f in self.features],
                                          clearable=False)], md=8),
                    dbc.Col([dbc.Label("Colour by"),
                             dbc.RadioItems(id="time-dep-colour-" + self.name, value="year", inline=True,
                                            options=[{"label": "Year", "value": "year"},
                                                     {"label": "Month of year", "value": "month"}])], md=4),
                ]),
                dcc.Graph(id="time-dep-graph-" + self.name),
            ]),
        ])

    def component_callbacks(self, app):
        @app.callback(
            Output("time-dep-graph-" + self.name, "figure"),
            Input("time-dep-feature-" + self.name, "value"),
            Input("time-dep-colour-" + self.name, "value"),
        )
        def update(feature, colour_by):
            if colour_by == "year":   # decimal year, sequential colours
                colour = self.months.year + (self.months.month - 1) / 12
                marker = dict(colorscale="Viridis", colorbar=dict(title="Year"))
            else:                     # month of year, cyclic colours so Dec and Jan sit next to each other
                colour = self.months.month
                marker = dict(colorscale="Twilight", cmin=1, cmax=12,
                              colorbar=dict(title="Month", tickvals=list(range(1, 13)),
                                            ticktext=[m[:3] for m in pd.date_range("2000-01", periods=12, freq="MS").month_name()]))
            fig = go.Figure(go.Scatter(
                x=self.explainer.X[feature], y=self.shap_df[feature], mode="markers",
                marker=dict(color=colour, size=8, **marker),
                customdata=self.months.strftime("%b %Y"),
                hovertemplate="%{customdata}<br>value: %{x:.3g}<br>SHAP: %{y:.3g}<extra></extra>",
            ))
            fig.update_layout(xaxis_title=feature, yaxis_title=f"SHAP value ({self.explainer.units})",
                              height=500, margin=dict(t=20))
            return fig


class CorrelationHeatmapTab(ExplainerComponent):
    """Interactive correlation heatmap of the input features (explainerdashboard has no built-in one for regression)."""

    def __init__(self, explainer, title="Feature correlation", name=None):
        super().__init__(explainer, title, name)

    def layout(self):
        return dbc.Card([
            dbc.CardHeader(html.H3("Feature correlation")),
            dbc.CardBody([
                dbc.Label("Method"),
                dbc.RadioItems(id="corr-method-" + self.name, value="pearson", inline=True,
                               options=[{"label": "Pearson (linear)", "value": "pearson"},
                                        {"label": "Spearman (rank)", "value": "spearman"}]),
                dcc.Graph(id="corr-graph-" + self.name),
            ]),
        ])

    def component_callbacks(self, app):
        @app.callback(Output("corr-graph-" + self.name, "figure"),
                      Input("corr-method-" + self.name, "value"))
        def update(method):
            corr = self.explainer.X.corr(method=method)
            fig = go.Figure(go.Heatmap(
                z=corr.values, x=corr.columns, y=corr.index,
                colorscale="RdBu_r", zmin=-1, zmax=1,   # diverging, white at zero
                text=corr.round(2).values, texttemplate="%{text}",
                hovertemplate="%{y}<br>%{x}<br>r = %{z:.2f}<extra></extra>",
            ))
            fig.update_layout(height=600, margin=dict(t=20), yaxis_autorange="reversed")
            return fig


def make_dashboard(glacier: str, name: str, features: list) -> ExplainerDashboard:
    run = RUNS[name]
    print(f"\n===== {glacier}, run {name} =====")
    run_rf.DATA_PATH = GLACIERS[glacier]   # run_rf.load_data reads this module-level path
    model, X, y = build_model(run["start"], run["end"], features)
    label = f"{'Detrended ' if DETREND else ''}{TARGET}"

    explainer = RegressionExplainer(
        model, X, y,
        target=label,
        units=TARGET[TARGET.rfind("(") + 1:-1],   # e.g. "Gt/yr" or "m/yr", from the target name
        index_name="Month",
        shap="tree",
    )
    return ExplainerDashboard(
        explainer,
        name=f"rf_{GLACIERS[glacier].split('/')[-1].split('_')[0]}_{name}",   # URL path: /dashboards/rf_zach_2008_2025
        title=f"{glacier} random forest ({name}, {RESOLUTION})",
        description=f"{len(X)} months, {X.index[0]} to {X.index[-1]}, {len(features)} inputs: "
                    f"{', '.join(features)}. Predicts {label}; refit on all months, so metrics "
                    "here are in-sample (see modelresults.md for held-out-year scores).",
        # Built-in tabs plus two custom ones: time-coloured dependence and the correlation heatmap
        tabs=["importances", "model_summary", "contributions", "whatif",
              "shap_dependence", TimeDependenceTab, "shap_interaction", CorrelationHeatmapTab,
              "decision_trees"],
    )


def main():
    # One dashboard per glacier and run_rf.py run, served together from one index page
    names = list(RUNS) if RUN == "all" else [RUN]
    dashboards = []
    for glacier, path in GLACIERS.items():
        columns = set(pd.read_parquet(path, storage_options=run_rf.storage_options).columns)
        seen = []
        for name in names:
            # Use only the features this glacier has (79N has no terminus area change or mélange data)
            features = [f for f in RUNS[name]["features"] if f in columns]
            missing = [f for f in RUNS[name]["features"] if f not in columns]
            if missing:
                print(f"{glacier} {name}: no data for {missing}, dropped")
            if features in seen:   # e.g. 79N's mélange run without mélange = the base run over fewer years
                print(f"{glacier} {name}: same inputs as an earlier run, skipped")
                continue
            seen.append(features)
            dashboards.append(make_dashboard(glacier, name, features))
    ExplainerHub(
        dashboards,
        title="Random forest SHAP",
        description="Random forest models from run_rf.py, one per glacier and run.",
        users_file=None,          # no logins, so don't write a users.yaml
    ).run(port=PORT)


if __name__ == "__main__":
    main()
