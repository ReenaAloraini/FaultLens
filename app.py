"""FaultLens: explainable AI maintenance decision support (Streamlit app).

Start it from the FaultLens folder with:   streamlit run app.py

How Streamlit works, in short:
- Streamlit runs this whole file again from top to bottom every time the user clicks,
  types or uploads something.
- @st.cache_resource / @st.cache_data remember a function's result, so the model is loaded
  once and the same data is not scored twice.
- st.session_state is a dictionary that keeps its values between reruns and between pages.
  FaultLens keeps three things in it:
    "source"   - which dataset is loaded (sample, full dataset or an uploaded file)
    "uploaded" - the uploaded DataFrame, if any
    "selected" - the observation chosen for investigation or what-if analysis

Each page is a function. st.navigation (at the bottom of this file) builds the sidebar menu.
The app never trains a model: it loads the files saved by model_development.ipynb.
"""

import logging
from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src.prediction import (
    add_risk,
    build_report,
    compare_with_reference,
    explain,
    failure_mode_scores,
    load_failure_mode_models,
    load_model,
    make_explainer,
    plausibility_warnings,
    reference_status,
    score_observations,
    sensor_columns,
    suggest_investigations,
)
from src.preprocessing import DataLoadError, config, data_quality_report, get_path, load_csv, validate_data

logging.basicConfig(level=logging.INFO)
st.set_page_config(page_title="FaultLens", page_icon=":material/precision_manufacturing:", layout="wide")

# ---------------------------------------------------------------------------
# Look and feel
# ---------------------------------------------------------------------------
colors = {
    "navy": "#0F1B2D", "slate": "#64748B", "teal": "#0F766E", "grid": "#E2E8F0",
    "High": "#B91C1C", "Elevated": "#D97706", "Low": "#0F766E",
}
risk_order = ["High", "Elevated", "Low"]

pio.templates["faultlens"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=12, color="#0F172A"),
    colorway=[colors["teal"], colors["navy"], colors["slate"], "#5BA8A0", "#94A3B8"],
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=10, r=10, t=64, b=10),
    title=dict(font=dict(size=13, color="#0F172A"), x=0, xanchor="left", xref="paper",
               y=0.98, yref="container", yanchor="top"),
    xaxis=dict(gridcolor=colors["grid"], zeroline=False),
    yaxis=dict(gridcolor=colors["grid"], zeroline=False),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text=""),
))
pio.templates.default = "plotly_white+faultlens"

st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; padding-bottom: 2rem;}
  h1 {font-size: 1.6rem !important; font-weight: 650 !important; margin-bottom: 0 !important;}
  h2 {font-size: 1.15rem !important; font-weight: 600 !important;}
  h3 {font-size: 1.0rem !important; font-weight: 600 !important;}
  [data-testid="stMetricValue"] {font-size: 1.55rem;}
  [data-testid="stMetricLabel"] p {font-size: 0.8rem; color: #475569;}
  .fl-badge {display:inline-block; padding:2px 10px; border-radius:4px; font-size:0.8rem;
             font-weight:600; color:white;}
</style>
""", unsafe_allow_html=True)


def show_chart(fig, height=300):
    fig.update_layout(height=height)
    st.plotly_chart(fig, theme=None, config={"displaylogo": False, "displayModeBar": False})


def badge(risk):
    return f'<span class="fl-badge" style="background:{colors[risk]}">{risk} risk</span>'


def page_header(title, subtitle):
    st.title(title)
    st.caption(subtitle)


# ---------------------------------------------------------------------------
# Model and data (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model():
    parts, metadata = load_model()
    return parts, metadata, make_explainer(parts), load_failure_mode_models()


try:
    parts, metadata, explainer, mode_models = get_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()


@st.cache_data
def read_file(path):
    return load_csv(path)


@st.cache_data
def score(raw):
    return score_observations(raw, parts, metadata)


@st.cache_data
def get_report(results):
    return build_report(results, explainer, parts, metadata)


source_options = {
    "sample": "Sample: 40 new machines",
    "full": "Full AI4I dataset",
    "upload": "Upload CSV",
}
if "source" not in st.session_state:
    st.session_state.source = "sample"


def thresholds():
    return {"elevated": st.session_state.get("elevated", config["risk_thresholds"]["elevated"]),
            "high": st.session_state.get("high", config["risk_thresholds"]["high"])}


def current_raw():
    """The raw data for the chosen source, and a short name for it (or None if nothing is uploaded)."""
    if st.session_state.source == "sample":
        return read_file(get_path("raw_new_machines_path")), "new_machines.csv"
    if st.session_state.source == "full":
        return read_file(get_path("raw_data_path")), "ai4i2020.csv"
    return st.session_state.get("uploaded"), st.session_state.get("uploaded_name", "")


def current_results(show_messages=False):
    """Scored observations with risk categories, or None (with a message) if there is nothing usable."""
    raw, name = current_raw()
    if raw is None:
        st.info("No data loaded. Choose a sample or upload a CSV of equipment observations on the "
                "**Equipment health** page.")
        return None
    errors, warnings = validate_data(raw)
    if errors:
        for message in errors:
            st.error(f"{name}: {message}")
        return None
    if show_messages and warnings:
        with st.expander(f"Data quality: {len(warnings)} issue(s) found and handled by cleaning"):
            for message in warnings:
                st.markdown(f"- {message}")
            st.caption("Invalid values were set to missing and filled in with training medians (or the most "
                       "common type) before scoring. Treat those rows' scores with extra caution.")
    return add_risk(score(raw), thresholds())


def select_observation(results, key):
    """Selectbox listing observations by priority. Returns the chosen row."""
    ordered = results.sort_values("priority_rank")
    ids = ordered["Observation"].tolist()
    selected = st.session_state.get("selected")
    index = ids.index(selected) if selected in ids else 0

    labels = {row["Observation"]: f"#{row['priority_rank']} · ID {row['Observation']} · type {row['Type']} · "
                                  f"score {row['failure_score']:.2f} · {row['risk']}"
              for _, row in ordered.iterrows()}
    chosen = st.selectbox("Observation (sorted by inspection priority)", ids, index=index,
                          format_func=labels.get, key=key)
    st.session_state.selected = chosen
    return ordered[ordered["Observation"] == chosen].iloc[0]


def format_value(value):
    return "missing" if pd.isna(value) else f"{value:,.1f}"


# ---------------------------------------------------------------------------
# Charts used on several pages
# ---------------------------------------------------------------------------
def reference_chart(comparison):
    """Where each reading lies among healthy training machines (percentile 0-100)."""
    low_pct, high_pct = config["reference_band"]
    status_colors = {"Normal": colors["teal"], "Unusually low": colors["Elevated"],
                     "Unusually high": colors["Elevated"], "Missing": colors["slate"]}
    data = comparison.dropna(subset=["percentile"])
    fig = go.Figure()
    fig.add_vrect(x0=low_pct, x1=high_pct, fillcolor=colors["teal"], opacity=0.08, line_width=0)
    fig.add_vline(x=50, line=dict(color=colors["slate"], width=1, dash="dot"))
    fig.add_trace(go.Scatter(
        x=data["percentile"], y=data["condition"], mode="markers",
        marker=dict(size=13, color=[status_colors[s] for s in data["status"]], line=dict(color="white", width=1.5)),
        customdata=data[["value", "reference low", "reference high", "status"]],
        hovertemplate="%{y}<br>value %{customdata[0]:,.1f}<br>healthy range %{customdata[1]:,.1f} – "
                      "%{customdata[2]:,.1f}<br>%{customdata[3]}<extra></extra>",
    ))
    fig.update_xaxes(range=[-2, 102], title="Percentile among healthy training machines")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=f"Readings vs healthy reference (shaded: {low_pct}th–{high_pct}th percentile)",
                      showlegend=False)
    return fig


def contribution_chart(contributions, row, title):
    """SHAP contributions in percentage points: red raises the failure score, teal lowers it."""
    data = contributions.sort_values()
    labels = [f"{feature} = {row[feature] if feature == 'Type' else format_value(row[feature])}"
              for feature in data.index]
    values = data.values * 100
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker_color=[colors["High"] if v > 0 else colors["teal"] for v in values],
        text=[f"{v:+.1f} pp" if abs(v) >= 0.5 else "" for v in values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>%{x:+.1f} percentage points<extra></extra>",
    ))
    padding = max(2, 0.2 * max(abs(values.min()), abs(values.max())))
    fig.update_xaxes(title="Contribution to failure score (percentage points)",
                     range=[min(0, values.min()) - padding, max(0, values.max()) + padding])
    fig.update_layout(title=title, showlegend=False)
    return fig


# ---------------------------------------------------------------------------
# Page 1: Equipment health dashboard
# ---------------------------------------------------------------------------
def remember_source():
    st.session_state.source = st.session_state.source_widget


def dashboard_page():
    page_header("Equipment health",
                "Failure scores for a batch of equipment observations, ranked by inspection priority.")

    with st.container(border=True):
        left, right = st.columns([1.3, 1])
        with left:
            st.segmented_control("Data source", list(source_options), format_func=source_options.get,
                                 default=st.session_state.source, key="source_widget",
                                 on_change=remember_source, required=True)
        with right:
            if st.session_state.source == "upload":
                uploaded = st.file_uploader("CSV with the six input columns (labels are not needed)", type="csv")
                if uploaded is not None and uploaded.name != st.session_state.get("uploaded_name"):
                    try:
                        st.session_state.uploaded = load_csv(uploaded)
                        st.session_state.uploaded_name = uploaded.name
                    except DataLoadError as error:
                        st.error(f"Could not read {uploaded.name}: {error}")
            elif st.session_state.source == "full":
                st.caption("All 10,000 AI4I observations. 80% of them were used to train the model, so their "
                           "scores look better than they would on new machines.")
            else:
                st.caption("40 machines from the held-out test set (the model has not seen them). "
                           "Five rows contain deliberate data problems.")

    results = current_results(show_messages=True)
    if results is None:
        return
    report = get_report(results)

    counts = results["risk"].value_counts()
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Observations analysed", f"{len(results):,}", border=True)
    k2.metric("Predicted failures", f"{results['predicted_failure'].sum():,}", border=True,
              help=f"Failure score at or above the model's decision threshold ({metadata['threshold']}).")
    k3.metric("High risk", f"{counts.get('High', 0):,}", border=True,
              help=f"Failure score ≥ {thresholds()['high']}")
    k4.metric("Elevated risk", f"{counts.get('Elevated', 0):,}", border=True,
              help=f"Failure score {thresholds()['elevated']} – {thresholds()['high']}")
    k5.metric("Low risk", f"{counts.get('Low', 0):,}", border=True,
              help=f"Failure score below {thresholds()['elevated']}")

    c1, c2, c3 = st.columns([1, 1.3, 1.3])
    with c1:
        risk_counts = pd.DataFrame({"risk": risk_order, "count": [counts.get(r, 0) for r in risk_order]})
        fig = px.bar(risk_counts, x="count", y="risk", orientation="h", color="risk", text="count",
                     color_discrete_map=colors, title="Observations per risk category")
        fig.update_layout(showlegend=False, yaxis_title=None, xaxis_title="Observations")
        show_chart(fig, 280)
    with c2:
        fig = px.histogram(results, x="failure_score", color="risk", nbins=25, color_discrete_map=colors,
                           category_orders={"risk": risk_order}, title="Failure score distribution")
        for name, value in thresholds().items():
            fig.add_vline(x=value, line=dict(color=colors["slate"], dash="dash", width=1))
        fig.update_layout(xaxis_title="Failure score", yaxis_title="Observations", xaxis_range=[0, 1],
                          bargap=0.05, legend_title=None)
        if len(results) > 500:
            fig.update_yaxes(type="log", title="Observations (log scale)")
        show_chart(fig, 280)
    with c3:
        fig = px.strip(results, x="Type", y="failure_score", color="risk", color_discrete_map=colors,
                       category_orders={"Type": config["allowed_types"], "risk": risk_order},
                       hover_data=["Observation"], title="Failure scores by equipment type")
        fig.update_traces(marker=dict(size=6, opacity=0.75))
        fig.update_layout(xaxis_title="Equipment type", yaxis_title="Failure score", yaxis_range=[-0.02, 1.02],
                          legend_title=None)
        show_chart(fig, 280)

    st.subheader("Inspection queue")
    f1, f2, f3 = st.columns([1, 1, 2])
    type_options = config["allowed_types"] + (["Unknown"] if (report["Equipment type"] == "Unknown").any() else [])
    types = f1.multiselect("Equipment type", type_options, default=type_options)
    risks = f2.multiselect("Risk category", risk_order, default=risk_order)
    queue = report[report["Equipment type"].isin(types) & report["Risk"].isin(risks)]
    f3.caption(f"Showing {len(queue):,} of {len(report):,} observations, highest failure score first. "
               "Select a row to investigate it.")

    if queue.empty:
        st.info("No observations match these filters.")
        return
    table = queue[["Priority rank", "Observation", "Equipment type", "Failure score", "Risk",
                   "Predicted class", "Unusual operating conditions"]]
    styled = table.style.map(lambda risk: f"color: {colors[risk]}; font-weight: 600", subset=["Risk"])
    event = st.dataframe(
        styled, hide_index=True, height=min(420, 38 + 35 * len(table)), key="queue",
        on_select="rerun", selection_mode="single-row",
        column_config={
            "Priority rank": st.column_config.NumberColumn("Rank", width="small"),
            "Failure score": st.column_config.ProgressColumn("Failure score", min_value=0, max_value=1, format="%.2f"),
            "Unusual operating conditions": st.column_config.TextColumn("Unusual operating conditions", width="large"),
        },
    )
    if event.selection.rows and event.selection.rows[0] < len(table):
        st.session_state.selected = table.iloc[event.selection.rows[0]]["Observation"]

    selected = st.session_state.get("selected")
    b1, b2, b3 = st.columns([1.2, 1.2, 4])
    b3.caption(f"Selected observation: **{selected}**" if selected in set(results["Observation"])
               else "No observation selected. The highest-priority one is used by default.")
    if b1.button("Investigate fault", type="primary", icon=":material/troubleshoot:"):
        st.switch_page(pages["investigation"])
    if b2.button("What-if analysis", icon=":material/tune:"):
        st.switch_page(pages["what_if"])


# ---------------------------------------------------------------------------
# Page 2: Fault investigation
# ---------------------------------------------------------------------------
def manual_entry_form():
    """Compact form for typing in one machine's readings. Returns a one-row DataFrame or None."""
    ranges = metadata["training_ranges"]
    with st.form("manual_entry", border=True):
        cols = st.columns(6)
        inputs = {"Type": cols[0].selectbox("Type", config["allowed_types"])}
        for col, widget_col in zip(sensor_columns, cols[1:]):
            inputs[col] = widget_col.number_input(col, value=round(ranges[col]["median"], 1), format="%.1f",
                                                  help=f"Training range {ranges[col]['min']:g} – {ranges[col]['max']:g}")
        submitted = st.form_submit_button("Analyse", type="primary")
    if submitted:
        st.session_state.manual_input = inputs
    if "manual_input" not in st.session_state:
        st.info("Enter the readings and press **Analyse**.")
        return None
    results = add_risk(score(pd.DataFrame([st.session_state.manual_input])), thresholds())
    results["Observation"] = "Manual entry"
    return results


def investigation_page():
    page_header("Fault investigation",
                "Why does the model score this observation the way it does, and what should be checked?")

    mode = st.segmented_control("Input", ["From loaded data", "Manual entry"], default="From loaded data",
                                key="investigation_mode", required=True)
    if mode == "Manual entry":
        results = manual_entry_form()
        if results is None:
            return
        row = results.iloc[0]
    else:
        results = current_results()
        if results is None:
            return
        row = select_observation(results, key="investigation_select")
        results = results.loc[[row.name]]

    contributions, base_value = explain(explainer, parts, results)
    contributions = contributions.iloc[0]
    comparison = compare_with_reference(row, metadata)
    status = reference_status(results, metadata).iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Model failure score", f"{row['failure_score']:.2f}", border=True,
              help="Random Forest probability of failure (0–1). Not a calibrated guarantee.")
    k2.metric("Predicted class", "Failure" if row["predicted_failure"] else "No failure", border=True,
              help=f"Failure when the score is at least the decision threshold ({metadata['threshold']}).")
    k3.metric("Risk category", row["risk"], border=True,
              help=f"Demonstration bands: elevated ≥ {thresholds()['elevated']}, high ≥ {thresholds()['high']}.")
    k4.metric("Inspection priority", f"#{row['priority_rank']}" if mode != "Manual entry" else "–", border=True)

    for warning in plausibility_warnings(row, metadata):
        st.warning(warning, icon=":material/warning:")
    if row[sensor_columns + ["Type"]].isna().any():
        st.warning("Some readings are missing or were invalid. The model filled them in with training medians "
                   "(or the most common type), so this score is less reliable.", icon=":material/warning:")

    left, right = st.columns(2)
    with left:
        show_chart(reference_chart(comparison), 330)
    with right:
        show_chart(contribution_chart(contributions, row, "What drives this score (SHAP)"), 330)
        st.caption(f"Average model score {base_value:.3f} + contributions = this score "
                   f"{base_value + contributions.sum():.3f}. Red bars raise the failure score, teal bars lower it. "
                   "This explains the *model*, not the physical cause.")

    st.subheader("Sensor readings")
    table = comparison.assign(**{
        "healthy reference range": [f"{lo:,.1f} – {hi:,.1f}" for lo, hi in
                                    zip(comparison["reference low"], comparison["reference high"])],
    })[["condition", "value", "healthy median", "healthy reference range", "percentile", "status"]]
    st.dataframe(table.style.map(lambda s: "color: #B45309; font-weight: 600" if s.startswith("Unusually") else "",
                                 subset=["status"]).format({"value": "{:,.1f}", "healthy median": "{:,.1f}",
                                                            "percentile": "{:.0f}"}, na_rep="missing"),
                 hide_index=True)
    st.caption(f"Healthy reference range = {config['reference_band'][0]}th–{config['reference_band'][1]}th "
               "percentile of training machines that did not fail. It describes normal operation in this synthetic "
               "dataset. It is a **statistical reference, not an engineering safety limit**. Temperature difference "
               "and power are calculated from the readings.")

    st.subheader("Suggested investigations")
    suggestions = suggest_investigations(status, contributions)
    if suggestions:
        for item in suggestions:
            st.markdown(f"- {item['suggestion']}  \n  <small style='color:#64748B'>Based on: {item['basis']}</small>",
                        unsafe_allow_html=True)
    else:
        st.markdown("- No specific investigation suggested. Continue routine monitoring.")
    st.caption("Suggestions point to what to inspect. They are **not confirmed failure causes**: they come from "
               "simple rules applied to unusual readings and to the model's explanation.")

    scores = failure_mode_scores(mode_models, parts, metadata, results)
    if not scores.empty:
        with st.expander("Failure-mode indications (supporting models)", expanded=bool(row["predicted_failure"])):
            fig = px.bar(scores, x="probability", y="description", orientation="h", text_auto=".2f",
                         color_discrete_sequence=[colors["navy"]], range_x=[0, 1],
                         hover_data=["mode", "test PR-AUC"], title="Probability of each failure mode")
            fig.update_layout(yaxis_title=None, xaxis_title="Probability")
            show_chart(fig, 220)
            st.caption("Separate models for heat dissipation (HDF), power (PWF) and overstrain (OSF) failures. "
                       "Their test PR-AUC is 0.80–0.98, but the test set has only 13–29 examples of each mode. "
                       "Tool wear and random failures cannot be predicted from these inputs, so they are not shown.")


# ---------------------------------------------------------------------------
# Page 3: What-if analysis
# ---------------------------------------------------------------------------
slider_steps = {"Air temperature [K]": 0.1, "Process temperature [K]": 0.1, "Rotational speed [rpm]": 1.0,
                "Torque [Nm]": 0.1, "Tool wear [min]": 1.0}


def base_values(row):
    """Starting values for the controls; a missing reading starts at the training median."""
    values = {"Type": row["Type"] if pd.notna(row["Type"]) else "L"}
    for col in sensor_columns:
        values[col] = float(row[col]) if pd.notna(row[col]) else metadata["training_ranges"][col]["median"]
    return values


def reset_what_if(values):
    for col, value in values.items():
        st.session_state[f"what_if_{col}"] = value


def slider_range(col, value):
    limits = metadata["training_ranges"][col]
    span = limits["max"] - limits["min"]
    low = max(config["valid_ranges"][col][0], min(value, limits["min"] - 0.2 * span))
    high = min(config["valid_ranges"][col][1], max(value, limits["max"] + 0.2 * span))
    return float(round(low, 1)), float(round(high, 1))


def what_if_page():
    page_header("What-if analysis",
                "Change an observation's operating conditions and see how the trained model's score responds.")
    results = current_results()
    if results is None:
        return
    row = select_observation(results, key="what_if_select")
    original = base_values(row)

    if st.session_state.get("what_if_base") != row["Observation"]:
        reset_what_if(original)
        st.session_state.what_if_base = row["Observation"]

    controls, output = st.columns([1, 2], gap="large")
    with controls:
        with st.container(border=True):
            st.markdown("**Modified operating conditions**")
            modified = {"Type": st.segmented_control("Type", config["allowed_types"], key="what_if_Type",
                                                     required=True)}
            for col in sensor_columns:
                low, high = slider_range(col, original[col])
                modified[col] = st.slider(col, low, high, step=slider_steps[col], key=f"what_if_{col}")
            st.button("Reset to original", on_click=reset_what_if, args=(original,), icon=":material/restart_alt:")

    both = add_risk(score(pd.DataFrame([original, modified])), thresholds())
    both["Observation"] = ["Original", "Modified"]
    before, after = both.iloc[0], both.iloc[1]
    change = (after["failure_score"] - before["failure_score"]) * 100

    with output:
        k1, k2, k3 = st.columns(3)
        k1.metric("Original failure score", f"{before['failure_score']:.2f}", border=True)
        k2.metric("Modified failure score", f"{after['failure_score']:.2f}", border=True)
        k3.metric("Difference", f"{change:+.1f} pp", border=True,
                  delta=f"{change:+.1f} pp" if abs(change) >= 0.05 else None, delta_color="inverse",
                  help="Percentage points: modified score minus original score, × 100.")
        st.markdown(f"Original: {badge(before['risk'])} &nbsp;→&nbsp; Modified: {badge(after['risk'])}",
                    unsafe_allow_html=True)

        for warning in plausibility_warnings(after, metadata):
            st.warning(warning, icon=":material/warning:")

        contributions = explain(explainer, parts, both)[0]
        contributions.index = ["Original", "Modified"]
        long = contributions.T.reset_index(names="feature").melt(id_vars="feature", var_name="scenario",
                                                                  value_name="contribution")
        long["contribution"] *= 100
        fig = px.bar(long, x="contribution", y="feature", color="scenario", barmode="group", orientation="h",
                     color_discrete_map={"Original": "#94A3B8", "Modified": colors["teal"]},
                     title="SHAP contribution per feature: original vs modified")
        fig.update_layout(xaxis_title="Contribution to failure score (percentage points)", yaxis_title=None,
                          legend_title=None)
        show_chart(fig, 320)

    table = pd.DataFrame({"Original": pd.Series(original), "Modified": pd.Series(modified)})
    table["Changed"] = ["yes" if str(a) != str(b) else "" for a, b in zip(table["Original"], table["Modified"])]
    st.dataframe(table.astype(str), width="content")
    st.caption("This is **model sensitivity analysis**: it shows how the trained model's score reacts to changed "
               "inputs. It is not a validated physical simulation of the machine, and a lower score does not prove "
               "that making that change in the plant would prevent a failure.")


# ---------------------------------------------------------------------------
# Page 4: Maintenance report
# ---------------------------------------------------------------------------
def report_page():
    page_header("Maintenance report", "Export an inspection report for the loaded observations.")
    results = current_results()
    if results is None:
        return
    report = get_report(results)

    scope = st.segmented_control("Include", ["All observations", "Elevated and high risk", "High risk only"],
                                 default="All observations", key="report_scope", required=True)
    if scope == "High risk only":
        report = report[report["Risk"] == "High"]
    elif scope == "Elevated and high risk":
        report = report[report["Risk"] != "Low"]

    k1, k2, k3 = st.columns(3)
    k1.metric("Rows in report", f"{len(report):,}", border=True)
    k2.metric("Predicted failures", f"{(report['Predicted class'] == 'Failure').sum():,}", border=True)
    k3.metric("With unusual conditions", f"{(report['Unusual operating conditions'] != '').sum():,}", border=True)

    if report.empty:
        st.info("No observations in this category.")
        return

    st.dataframe(report, hide_index=True, height=420, column_config={
        "Failure score": st.column_config.NumberColumn(format="%.3f"),
        "Unusual operating conditions": st.column_config.TextColumn(width="large"),
        "Suggested investigation": st.column_config.TextColumn(width="large"),
    })
    _, name = current_raw()
    file_name = f"faultlens_report_{name.replace('.csv', '')}_{date.today()}.csv"
    st.download_button("Download report (CSV)", report.to_csv(index=False), file_name=file_name,
                       mime="text/csv", type="primary", icon=":material/download:")
    st.caption(f"Risk bands are demonstration thresholds (elevated ≥ {thresholds()['elevated']}, "
               f"high ≥ {thresholds()['high']}), not validated industrial safety limits. Suggested investigations "
               "are not confirmed failure causes. The model was trained on synthetic data.")


# ---------------------------------------------------------------------------
# Page 5: Data explorer
# ---------------------------------------------------------------------------
def data_explorer_page():
    page_header("Data explorer", "Validate a dataset and explore its quality and distributions.")
    source = st.segmented_control("Dataset", ["Raw training data", "Upload a CSV"], default="Raw training data",
                                  key="explorer_source", required=True)
    if source == "Upload a CSV":
        uploaded = st.file_uploader("CSV file", type="csv", key="explorer_file")
        if uploaded is None:
            st.info("Upload a CSV to explore it.")
            return
        try:
            df = load_csv(uploaded)
        except DataLoadError as error:
            st.error(f"Could not read the file: {error}")
            return
    else:
        df = read_file(get_path("raw_data_path"))

    errors, warnings = validate_data(df)
    for message in errors:
        st.error(message)
    if errors:
        return
    for message in warnings:
        st.warning(message)
    if not warnings:
        st.success("Validation passed: all required columns present, no data quality issues.")

    target = config["target"]
    labelled = target in df.columns
    clean_df = score(df)
    st.caption(f"**{'Labelled' if labelled else 'Unlabelled'} dataset**: "
               f"{'contains' if labelled else 'no'} `{target}` column. {len(df):,} rows, {df.shape[1]} columns.")

    tab_preview, tab_quality, tab_charts, tab_download = st.tabs(["Preview", "Data quality", "Charts", "Download"])
    with tab_preview:
        rows = st.slider("Rows to show", 5, 100, 10)
        st.dataframe(df.head(rows))
        st.dataframe(clean_df[sensor_columns].describe().round(2))
    with tab_quality:
        st.dataframe(data_quality_report(df), hide_index=True)
        st.caption("Outliers are counted with the 1.5 × IQR rule. They are not removed, because extreme readings "
                   "are often the ones that come before a failure.")
    with tab_charts:
        c1, c2 = st.columns([1, 3])
        feature = c1.selectbox("Sensor", sensor_columns)
        bins = c1.slider("Bins", 10, 80, 40)
        with c2:
            if labelled:
                plot_df = clean_df.assign(Outcome=clean_df[target].map({0: "No failure", 1: "Failure"}))
                fig = px.histogram(plot_df, x=feature, color="Outcome", nbins=bins, histnorm="probability density",
                                   barmode="overlay", opacity=0.6,
                                   color_discrete_map={"No failure": colors["teal"], "Failure": colors["High"]},
                                   title=f"{feature} by outcome (density within each group)")
            else:
                fig = px.histogram(clean_df, x=feature, nbins=bins, title=f"Distribution of {feature}")
            show_chart(fig, 320)
        c1, c2 = st.columns(2)
        with c1:
            columns = sensor_columns + ([target] if labelled else [])
            fig = px.imshow(clean_df[columns].corr().round(2), text_auto=True, zmin=-1, zmax=1,
                            color_continuous_scale=["#2a78d6", "#f0efec", "#B91C1C"],
                            title="Correlation between numerical variables")
            show_chart(fig, 420)
            st.caption("Correlation measures straight-line association only. It does not show cause and effect.")
        with c2:
            type_counts = clean_df["Type"].value_counts().reindex(config["allowed_types"]).fillna(0)
            fig = px.bar(x=type_counts.index, y=type_counts.values, title="Observations per machine type",
                         labels={"x": "Machine type", "y": "Observations"})
            show_chart(fig, 200)
            if labelled:
                rates = clean_df.groupby("Type")[target].mean().reindex(config["allowed_types"]) * 100
                fig = px.bar(x=rates.index, y=rates.values, title="Failure rate by machine type",
                             labels={"x": "Machine type", "y": "Failure rate (%)"})
                show_chart(fig, 200)
    with tab_download:
        st.write("The data after the cleaning steps: types tidied, text and impossible numbers replaced by empty cells.")
        cleaned = clean_df.drop(columns=["Observation", "failure_score", "predicted_failure",
                                         "Temperature difference [K]", "Power [W]"])
        st.download_button("Download cleaned CSV", cleaned.to_csv(index=False), file_name="cleaned_data.csv",
                           mime="text/csv")


# ---------------------------------------------------------------------------
# Page 6: Model insights
# ---------------------------------------------------------------------------
def insights_page():
    page_header("Model insights", "How the model was chosen and how well it performs on the held-out test set.")

    final = [r for r in metadata["test_results"]
             if r["model"] == metadata["model_name"] and r["threshold"] == metadata["threshold"]][0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recall (test)", f"{final['recall']:.1%}", border=True, help="Share of real failures caught.")
    k2.metric("Precision (test)", f"{final['precision']:.1%}", border=True, help="Share of alarms that were real.")
    k3.metric("PR-AUC (test)", f"{final['pr_auc']:.3f}", border=True)
    k4.metric("ROC-AUC (test)", f"{final['roc_auc']:.3f}", border=True)
    st.caption(f"Final model: {metadata['model_name']}, decision threshold {metadata['threshold']} "
               f"(maximum F2 on training data), trained {metadata['trained_at']}.")

    st.subheader("Baseline vs final model")
    st.dataframe(pd.DataFrame(metadata["test_results"]).round(3), hide_index=True)
    with st.expander("Cross-validation on the training set"):
        st.dataframe(pd.DataFrame(metadata["cv_results"]).round(3))

    c1, c2, c3 = st.columns([1, 1.2, 1.2])
    with c1:
        model_name = st.selectbox("Confusion matrix for", list(metadata["confusion_matrices"]))
        fig = px.imshow(metadata["confusion_matrices"][model_name], text_auto=True,
                        x=["No failure", "Failure"], y=["No failure", "Failure"],
                        labels={"x": "Predicted", "y": "Actual", "color": "Machines"},
                        color_continuous_scale=["#EDF1F5", colors["navy"]], title=f"{model_name} (tuned threshold)")
        fig.update_layout(coloraxis_showscale=False)
        show_chart(fig, 300)
    with c2:
        fig = go.Figure()
        for name, curve in metadata["curves"].items():
            fig.add_trace(go.Scatter(x=curve["fpr"], y=curve["tpr"], name=name, mode="lines"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random guess", mode="lines",
                                 line=dict(dash="dash", color=colors["slate"])))
        fig.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
        show_chart(fig, 360)
    with c3:
        fig = go.Figure()
        for name, curve in metadata["curves"].items():
            fig.add_trace(go.Scatter(x=curve["recall"], y=curve["precision"], name=name, mode="lines"))
        fig.add_hline(y=metadata["test_failure_rate"], line=dict(dash="dash", color=colors["slate"]))
        fig.update_layout(title="Precision-recall curve (dashed: no skill)", xaxis_title="Recall",
                          yaxis_title="Precision")
        show_chart(fig, 360)

    c1, c2 = st.columns([1.2, 1])
    with c1:
        importance = pd.Series(metadata["permutation_importance"]).sort_values()
        fig = px.bar(x=importance.values, y=importance.index, orientation="h",
                     title="Global feature importance (permutation, test set)",
                     labels={"x": "Drop in PR-AUC when shuffled", "y": ""})
        show_chart(fig, 300)
    with c2:
        st.markdown(
            "**Global vs individual explanations.** Permutation importance describes how much the model relies "
            "on each input *on average*. For a single machine, use the SHAP chart on the **Fault investigation** "
            "page. Neither shows that a feature *causes* failures.\n\n"
            "**False negatives vs false positives.** A missed failure can mean downtime or damage. A false alarm "
            "costs an inspection. The threshold favours catching failures (F2)."
        )

    modes = metadata.get("failure_modes")
    if modes:
        st.subheader("Optional failure-mode models")
        table = pd.DataFrame(modes["results"]).T
        table["shown in app"] = ["yes" if m in modes["shown"] else "no" for m in table.index]
        st.dataframe(table, column_config={"_index": "mode"})
        st.caption("A failure mode is shown only if its model reaches PR-AUC ≥ 0.5 in cross-validation and on the "
                   "test set. Random failures (RNF) were not modelled because they do not depend on the inputs.")




# ---------------------------------------------------------------------------
# Navigation and sidebar
# ---------------------------------------------------------------------------
pages = {
    "dashboard": st.Page(dashboard_page, title="Equipment health", icon=":material/monitor_heart:", default=True),
    "investigation": st.Page(investigation_page, title="Fault investigation", icon=":material/troubleshoot:"),
    "what_if": st.Page(what_if_page, title="What-if analysis", icon=":material/tune:"),
    "report": st.Page(report_page, title="Maintenance report", icon=":material/summarize:"),
    "explorer": st.Page(data_explorer_page, title="Data explorer", icon=":material/table_view:"),
    "insights": st.Page(insights_page, title="Model insights", icon=":material/insights:"),
}
navigation = st.navigation({
    "Operations": [pages["dashboard"], pages["investigation"], pages["what_if"], pages["report"]],
    "Model and data": [pages["explorer"], pages["insights"]],
})

with st.sidebar:
    st.markdown("### FaultLens")
    st.caption("Explainable AI maintenance decision support")
    st.caption("Prototype trained on the synthetic AI4I 2020 dataset (UCI, CC BY 4.0). "
               "Decision support only, not a validated industrial system.")

navigation.run()
