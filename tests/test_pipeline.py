"""Tests for FaultLens. Run from the FaultLens folder with:   pytest -v

Most prediction tests use the model saved by model_development.ipynb (models/ folder).
"""

import numpy as np
import pandas as pd
import pytest

from src.prediction import (
    add_risk,
    build_report,
    explain,
    failure_mode_scores,
    load_failure_mode_models,
    load_model,
    make_explainer,
    plausibility_warnings,
    prepare_features,
    reference_status,
    risk_category,
    score_observations,
    suggest_investigations,
)
from src.preprocessing import DataLoadError, clean, config, feature_columns, get_path, load_csv, validate_data


@pytest.fixture
def data():
    """The first 300 rows of the AI4I dataset (includes some failures)."""
    return load_csv(get_path("raw_data_path")).head(300)


@pytest.fixture(scope="module")
def model():
    if not get_path("model_path").exists():
        pytest.skip("Run model_development.ipynb first to create the models/ folder.")
    return load_model()


def one_machine(**changes):
    """A typical machine (training medians), with some readings changed."""
    machine = {"Type": "L", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0,
               "Rotational speed [rpm]": 1500.0, "Torque [Nm]": 40.0, "Tool wear [min]": 100.0}
    machine.update(changes)
    return pd.DataFrame([machine])


# 1. Valid CSV loading
def test_load_valid_csv():
    df = load_csv(get_path("raw_data_path"))
    assert df.shape == (10000, 14)
    assert df.columns[0] == "UDI"  # the hidden byte-order mark was removed


# 2. Missing required columns
def test_missing_required_column(data):
    errors, warnings = validate_data(data.drop(columns=["Torque [Nm]"]))
    assert len(errors) == 1
    assert "Torque [Nm]" in errors[0]


# 3. Invalid data types
def test_text_in_numeric_column(data):
    data["Torque [Nm]"] = data["Torque [Nm]"].astype(object)
    data.loc[0, "Torque [Nm]"] = "abc"

    errors, warnings = validate_data(data)
    assert errors == []
    assert any("non-numeric" in w for w in warnings)
    assert np.isnan(clean(data).loc[0, "Torque [Nm]"])


def test_column_with_no_numbers_is_an_error(data):
    data["Tool wear [min]"] = "high"
    errors, warnings = validate_data(data)
    assert any("no numbers" in e for e in errors)


# 4. Empty files
def test_empty_file(tmp_path):
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("")
    with pytest.raises(DataLoadError):
        load_csv(empty_file)


def test_file_with_header_only(tmp_path):
    header_only = tmp_path / "header.csv"
    header_only.write_text("Type,Torque [Nm]\n")
    with pytest.raises(DataLoadError):
        load_csv(header_only)


# 5. Unexpected categorical values
def test_unexpected_machine_type(data):
    data.loc[0, "Type"] = "X"
    data.loc[1, "Type"] = " m "  # just badly formatted, should become "M"

    errors, warnings = validate_data(data)
    assert any("unexpected" in w for w in warnings)

    cleaned = clean(data)
    assert pd.isna(cleaned.loc[0, "Type"])
    assert cleaned.loc[1, "Type"] == "M"


# 6. Correct prediction output shape
def test_prediction_output_shape(model, data):
    parts, metadata = model
    results = score_observations(data.drop(columns=["Machine failure"]), parts, metadata)
    assert len(results) == len(data)
    assert {"Observation", "failure_score", "predicted_failure"} <= set(results.columns)


# 7. Probabilities between 0 and 1
def test_scores_between_0_and_1(model, data):
    parts, metadata = model
    results = score_observations(data, parts, metadata)
    assert results["failure_score"].between(0, 1).all()
    assert set(results["predicted_failure"]) <= {0, 1}


# 8. Consistent preprocessing between training and inference
def test_same_preprocessing_for_training_and_inference(model, data):
    parts, _ = model
    training_style = clean(data)

    # The same machines as a messy inference file: no label, columns in a different
    # order, an extra column and lower-case types with spaces.
    inference_style = data.drop(columns=["Machine failure"])
    inference_style["Type"] = " " + inference_style["Type"].str.lower()
    inference_style["notes"] = "extra column"
    inference_style = clean(inference_style[inference_style.columns[::-1]])

    assert np.allclose(prepare_features(training_style, parts), prepare_features(inference_style, parts))


def test_leakage_columns_are_not_model_inputs(model):
    _, metadata = model
    for column in ["UDI", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]:
        assert column not in feature_columns()
        assert column not in metadata["features"]


def test_src_cleaning_matches_the_notebook():
    """The notebook saved data/clean/new_machines.csv. The src cleaning must give the same result."""
    raw = load_csv(get_path("raw_new_machines_path"))
    cleaned_by_notebook = load_csv(get_path("clean_new_machines_path"))
    pd.testing.assert_frame_equal(clean(raw), cleaned_by_notebook, check_dtype=False)


# Decision-support features
def test_risk_categories():
    thresholds = {"elevated": 0.25, "high": 0.5}
    assert risk_category(0.10, thresholds) == "Low"
    assert risk_category(0.25, thresholds) == "Elevated"
    assert risk_category(0.50, thresholds) == "High"


def test_shap_contributions_add_up_to_the_score(model):
    parts, metadata = model
    results = score_observations(load_csv(get_path("raw_new_machines_path")), parts, metadata)
    contributions, base_value = explain(make_explainer(parts), parts, results)
    total = base_value + contributions.sum(axis=1)
    assert np.allclose(total, parts["model"].predict_proba(prepare_features(results, parts))[:, 1])


def test_suggestions_follow_unusual_readings(model):
    parts, metadata = model
    worn = score_observations(one_machine(**{"Tool wear [min]": 240.0}), parts, metadata)
    status = reference_status(worn, metadata).iloc[0]
    assert status["Tool wear [min]"] == "Unusually high"
    assert any("cutting tool" in s["suggestion"] for s in suggest_investigations(status))

    normal = score_observations(one_machine(), parts, metadata)
    assert suggest_investigations(reference_status(normal, metadata).iloc[0]) == []


def test_plausibility_warnings(model):
    parts, metadata = model
    cold_process = score_observations(one_machine(**{"Process temperature [K]": 295.0}), parts, metadata)
    assert any("not above air temperature" in w for w in plausibility_warnings(cold_process.iloc[0], metadata))

    too_much_power = score_observations(one_machine(**{"Rotational speed [rpm]": 2800.0, "Torque [Nm]": 70.0}),
                                        parts, metadata)
    assert any("mechanical power" in w for w in plausibility_warnings(too_much_power.iloc[0], metadata))

    normal = score_observations(one_machine(), parts, metadata)
    assert plausibility_warnings(normal.iloc[0], metadata) == []


def test_report(model):
    parts, metadata = model
    results = add_risk(score_observations(load_csv(get_path("raw_new_machines_path")), parts, metadata),
                       config["risk_thresholds"])
    report = build_report(results, make_explainer(parts), parts, metadata)
    assert len(report) == len(results)
    assert list(report["Priority rank"]) == sorted(report["Priority rank"])
    for column in ["Observation", "Equipment type", "Predicted class", "Failure score", "Inspection priority",
                   "Unusual operating conditions", "Suggested investigation"]:
        assert column in report.columns
    assert (report["Failure score"].diff().dropna() <= 0).all()  # highest score first


def test_only_credible_failure_modes_are_shown(model):
    parts, metadata = model
    results = score_observations(one_machine(), parts, metadata)
    scores = failure_mode_scores(load_failure_mode_models(), parts, metadata, results)
    assert set(scores["mode"]) <= {"HDF", "PWF", "OSF"}
    assert "TWF" not in set(scores["mode"]) and "RNF" not in set(scores["mode"])
