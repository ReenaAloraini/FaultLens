"""Scoring machines with the saved model, and explaining the scores.

Contents:
1. Loading the model files saved by the notebook.
2. Scoring: failure score, predicted class, risk category and inspection priority.
3. Comparing readings with healthy reference machines (statistical, not engineering limits).
4. SHAP explanations of single predictions.
5. Rule-based inspection suggestions and plausibility warnings.
6. Optional failure-mode indications and the maintenance report.
"""

import json
import logging

import joblib
import numpy as np
import pandas as pd
import shap

from src.preprocessing import clean, config, get_path

logger = logging.getLogger(__name__)

sensor_columns = config["numeric_features"]
derived_columns = ["Temperature difference [K]", "Power [W]"]
condition_columns = sensor_columns + derived_columns


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def load_model():
    """Load the fitted preprocessing objects + Random Forest, and the metadata."""
    model_path = get_path("model_path")
    metadata_path = get_path("metadata_path")
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "No trained model found. Run model_development.ipynb first to create the models/ folder."
        )
    parts = joblib.load(model_path)
    with open(metadata_path, encoding="utf-8") as file:
        metadata = json.load(file)
    logger.info("Loaded %s (trained %s)", metadata["model_name"], metadata["trained_at"])
    return parts, metadata


def load_failure_mode_models():
    """Load the optional failure-mode classifiers. Returns {} if the file does not exist."""
    path = get_path("failure_modes_path")
    return joblib.load(path) if path.exists() else {}


# ---------------------------------------------------------------------------
# 2. Scoring
# ---------------------------------------------------------------------------
def prepare_features(df, parts):
    """Turn cleaned data into model inputs, exactly like prepare() in the notebook."""
    numbers = parts["scaler"].transform(parts["numeric_imputer"].transform(df[sensor_columns]))
    types = parts["encoder"].transform(parts["type_imputer"].transform(df[["Type"]]))
    return np.hstack([numbers, types])


def add_derived_conditions(df):
    """Add temperature difference and mechanical power (as defined in notebook section 7.1)."""
    df = df.copy()
    df["Temperature difference [K]"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["Power [W]"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60
    return df


def observation_ids(df):
    """Use UDI as the observation identifier if it is present and unique, otherwise the row number."""
    if "UDI" in df.columns and df["UDI"].notna().all() and df["UDI"].is_unique:
        return df["UDI"].astype(int).astype(str).tolist()
    return [str(i + 1) for i in range(len(df))]


def score_observations(df, parts, metadata):
    """Clean the data and add the failure score and the predicted class.

    The failure score is the Random Forest's probability of failure (0-1). A machine is
    predicted to fail when its score is at or above the decision threshold from the notebook.
    """
    results = clean(df).reset_index(drop=True)
    results.insert(0, "Observation", observation_ids(results))
    scores = parts["model"].predict_proba(prepare_features(results, parts))[:, 1]
    results["failure_score"] = scores.round(3)
    results["predicted_failure"] = (scores >= metadata["threshold"]).astype(int)
    return add_derived_conditions(results)


def risk_category(score, thresholds):
    if score >= thresholds["high"]:
        return "High"
    if score >= thresholds["elevated"]:
        return "Elevated"
    return "Low"


def add_risk(results, thresholds):
    """Add the risk category and a priority rank (1 = inspect first)."""
    results = results.copy()
    results["risk"] = [risk_category(score, thresholds) for score in results["failure_score"]]
    results["priority_rank"] = results["failure_score"].rank(ascending=False, method="first").astype(int)
    return results


# ---------------------------------------------------------------------------
# 3. Comparison with healthy reference machines
# ---------------------------------------------------------------------------
def reference_range(col, metadata):
    """Lower and upper edge of the reference band for one condition (healthy training machines)."""
    low_pct, high_pct = config["reference_band"]
    percentiles = metadata["reference_percentiles"][col]
    return np.interp(low_pct, range(101), percentiles), np.interp(high_pct, range(101), percentiles)


def reference_status(results, metadata):
    """For every row and condition: "Normal", "Unusually low", "Unusually high" or "Missing"."""
    statuses = pd.DataFrame(index=results.index)
    for col in condition_columns:
        low, high = reference_range(col, metadata)
        values = results[col]
        statuses[col] = np.select([values.isna(), values < low, values > high],
                                  ["Missing", "Unusually low", "Unusually high"], "Normal")
    return statuses


def compare_with_reference(row, metadata):
    """Table for one machine: value, healthy reference range, percentile and status per condition."""
    rows = []
    for col in condition_columns:
        value = row[col]
        low, high = reference_range(col, metadata)
        percentiles = metadata["reference_percentiles"][col]
        if pd.isna(value):
            status, percentile = "Missing", np.nan
        else:
            percentile = float(np.interp(value, percentiles, range(101)))
            status = "Unusually low" if value < low else "Unusually high" if value > high else "Normal"
        rows.append({
            "condition": col,
            "value": value,
            "healthy median": percentiles[50],
            "reference low": low,
            "reference high": high,
            "percentile": percentile,
            "status": status,
        })
    return pd.DataFrame(rows)


def unusual_conditions(row, status):
    """Short text for each unusual reading, e.g. 'Tool wear [min] unusually high (221.0)'."""
    return [f"{col} {status[col].lower()} ({row[col]:.1f})"
            for col in condition_columns if status[col].startswith("Unusually")]


# ---------------------------------------------------------------------------
# 4. SHAP explanations
# ---------------------------------------------------------------------------
def make_explainer(parts):
    return shap.TreeExplainer(parts["model"])


def explain(explainer, parts, results):
    """SHAP contributions to the failure score for each row, per input feature.

    Positive values push the failure score up, negative values push it down. The three
    one-hot Type columns are added together into one "Type" contribution. For every row,
    base value + sum of contributions = failure score.
    """
    values = explainer.shap_values(prepare_features(results, parts))
    values = values[1] if isinstance(values, list) else values[..., 1]  # contributions to "failure"
    contributions = pd.DataFrame(values[:, :len(sensor_columns)], columns=sensor_columns, index=results.index)
    contributions["Type"] = values[:, len(sensor_columns):].sum(axis=1)
    base_value = float(np.ravel(explainer.expected_value)[-1])
    return contributions, base_value


# ---------------------------------------------------------------------------
# 5. Suggestions and warnings
# ---------------------------------------------------------------------------
model_based_suggestions = {
    "Tool wear [min]": "Inspect the cutting tool: tool wear is within the usual range but raises the model score.",
    "Torque [Nm]": "Check the load on spindle and drive: torque is within the usual range but raises the model score.",
    "Rotational speed [rpm]": "Check the spindle speed setting: speed is within the usual range but raises the model score.",
    "Air temperature [K]": "Check ambient cooling: air temperature is within the usual range but raises the model score.",
    "Process temperature [K]": "Check process cooling: process temperature is within the usual range but raises the model score.",
}


def suggest_investigations(status, contributions=None, min_contribution=0.05):
    """Rule-based inspection suggestions. Each one says what it is based on.

    status: the status of each condition for one machine (from reference_status).
    contributions: the machine's SHAP contributions (optional).

    These are suggestions about what to look at, not confirmed failure causes.
    - "Unusual reading": a reading outside the healthy reference band.
    - "Model explanation": a reading inside the usual range that still raises this machine's
      score by at least 5 percentage points (SHAP).
    """
    high = lambda col: status[col] == "Unusually high"
    low = lambda col: status[col] == "Unusually low"
    suggestions = []

    def add(text, basis):
        suggestions.append({"suggestion": text, "basis": basis})

    if high("Tool wear [min]"):
        add("Inspect the cutting tool for wear and check its replacement schedule.", "Unusual reading")
    if high("Torque [Nm]") and low("Rotational speed [rpm]"):
        add("Investigate mechanical loading: high torque at low speed (spindle load, feed rate, workpiece).", "Unusual reading")
    elif high("Torque [Nm]"):
        add("Check the mechanical load on spindle and drive.", "Unusual reading")
    elif low("Rotational speed [rpm]"):
        add("Check the spindle drive: rotational speed is unusually low.", "Unusual reading")
    if high("Tool wear [min]") and high("Torque [Nm]"):
        add("Check for overstrain: a worn tool combined with high torque.", "Unusual reading")
    if high("Rotational speed [rpm]") and low("Torque [Nm]"):
        add("Check the spindle speed setting: high speed with very low load.", "Unusual reading")
    if high("Power [W]") or low("Power [W]"):
        add("Check the drive and power supply: mechanical power is outside the usual range.", "Unusual reading")
    if low("Temperature difference [K]"):
        add("Check cooling and heat dissipation: process temperature is unusually close to air temperature.",
            "Unusual reading")
    if high("Air temperature [K]") or high("Process temperature [K]"):
        add("Check ambient and process cooling: temperature is unusually high.", "Unusual reading")

    if contributions is not None:
        for feature, value in contributions.sort_values(ascending=False).items():
            if value >= min_contribution and feature in model_based_suggestions and status[feature] == "Normal":
                add(model_based_suggestions[feature], "Model explanation")

    return suggestions


def plausibility_warnings(row, metadata):
    """Warn about inputs the model has never seen and physically odd combinations."""
    warnings = []
    ranges = metadata["training_ranges"]
    for col in sensor_columns:
        value = row[col]
        if pd.notna(value) and not ranges[col]["min"] <= value <= ranges[col]["max"]:
            warnings.append(f"{col} = {value:g} is outside the training range "
                            f"({ranges[col]['min']:g} – {ranges[col]['max']:g}). The model is extrapolating.")

    difference = row["Process temperature [K]"] - row["Air temperature [K]"]
    if pd.notna(difference):
        if difference <= 0:
            warnings.append("Process temperature is not above air temperature. This never happens in the training data "
                            "and is physically implausible for a running machine.")
        elif not ranges["Temperature difference [K]"]["min"] <= difference <= ranges["Temperature difference [K]"]["max"]:
            warnings.append(f"The process–air temperature difference ({difference:.1f} K) is outside the training range "
                            f"({ranges['Temperature difference [K]']['min']:.1f} – "
                            f"{ranges['Temperature difference [K]']['max']:.1f} K).")

    power = row["Torque [Nm]"] * row["Rotational speed [rpm]"] * 2 * np.pi / 60
    if pd.notna(power) and not ranges["Power [W]"]["min"] <= power <= ranges["Power [W]"]["max"]:
        warnings.append(f"This torque and speed combination means {power:,.0f} W of mechanical power, outside the "
                        f"training range ({ranges['Power [W]']['min']:,.0f} – {ranges['Power [W]']['max']:,.0f} W). "
                        "Torque and speed may not fit together for this machine.")
    return warnings


# ---------------------------------------------------------------------------
# 6. Failure modes and report
# ---------------------------------------------------------------------------
def failure_mode_scores(mode_models, parts, metadata, results):
    """Probability of each credible failure mode (HDF, PWF, OSF) for the given rows."""
    info = metadata.get("failure_modes", {})
    X = prepare_features(results, parts)
    rows = []
    for mode in info.get("shown", []):
        if mode in mode_models:
            rows.append({
                "mode": mode,
                "description": info["results"][mode]["description"],
                "probability": float(mode_models[mode].predict_proba(X)[:, 1][0]),
                "test PR-AUC": info["results"][mode]["test PR-AUC"],
            })
    return pd.DataFrame(rows)


priority_labels = {"High": "1 - Inspect now", "Elevated": "2 - Schedule inspection", "Low": "3 - Routine monitoring"}


def build_report(results, explainer, parts, metadata):
    """Inspection report: one row per observation, sorted by priority.

    SHAP-based suggestions are only computed for Elevated and High risk rows, to keep it fast.
    """
    at_risk = results[results["risk"] != "Low"]
    contributions = explain(explainer, parts, at_risk)[0] if len(at_risk) else pd.DataFrame()
    statuses = reference_status(results, metadata)

    unusual_text, suggestion_text = [], []
    for index, row in results.iterrows():
        status = statuses.loc[index]
        row_contributions = contributions.loc[index] if index in contributions.index else None
        suggestions = suggest_investigations(status, row_contributions)
        unusual_text.append("; ".join(unusual_conditions(row, status)))
        if suggestions:
            suggestion_text.append("; ".join(s["suggestion"] for s in suggestions))
        else:
            suggestion_text.append("Routine monitoring" if row["risk"] == "Low" else "General inspection")

    report = pd.DataFrame({
        "Priority rank": results["priority_rank"],
        "Observation": results["Observation"],
        "Equipment type": results["Type"].fillna("Unknown"),
        **{col: results[col] for col in sensor_columns},
        "Predicted class": results["predicted_failure"].map({1: "Failure", 0: "No failure"}),
        "Failure score": results["failure_score"],
        "Risk": results["risk"],
        "Inspection priority": results["risk"].map(priority_labels),
        "Unusual operating conditions": unusual_text,
        "Suggested investigation": suggestion_text,
    })
    return report.sort_values("Priority rank").reset_index(drop=True)
