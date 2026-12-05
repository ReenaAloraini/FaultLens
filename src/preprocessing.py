"""Loading, validating and cleaning data.

This code was taken from model_development.ipynb, so the app treats data exactly like the
notebook did. The fixed values (feature names, valid ranges, machine types) come from config.yaml.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

project_folder = Path(__file__).resolve().parent.parent
with open(project_folder / "config.yaml", encoding="utf-8") as file:
    config = yaml.safe_load(file)


def get_path(name):
    """Return the full path of a file listed in config.yaml (e.g. "model_path")."""
    return project_folder / config[name]


def feature_columns():
    """The six columns the model uses as inputs."""
    return config["categorical_features"] + config["numeric_features"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
class DataLoadError(Exception):
    """Raised when a CSV file cannot be read."""


def load_csv(file):
    """Read a CSV file (a path or an uploaded file) into a DataFrame."""
    try:
        # utf-8-sig removes the invisible byte-order mark at the start of the AI4I file
        df = pd.read_csv(file, encoding="utf-8-sig")
    except FileNotFoundError:
        raise DataLoadError(f"File not found: {file}")
    except pd.errors.EmptyDataError:
        raise DataLoadError("The file is empty.")
    except (pd.errors.ParserError, UnicodeDecodeError):
        raise DataLoadError("The file could not be read as a CSV file.")

    if len(df) == 0:
        raise DataLoadError("The file has column names but no rows.")

    logger.info("Loaded %d rows and %d columns", len(df), len(df.columns))
    return df


# ---------------------------------------------------------------------------
# Validation (the checks from section 2 of the notebook)
# ---------------------------------------------------------------------------
def validate_data(df, require_target=False):
    """Check the data and return two lists of messages: (errors, warnings).

    Errors mean the data cannot be used. Warnings describe problems that the
    cleaning pipeline will handle. Use require_target=True for training data.
    """
    errors = []
    warnings = []
    columns = df.columns.str.strip()

    missing_columns = [col for col in feature_columns() if col not in columns]
    if missing_columns:
        errors.append(f"Missing required columns: {missing_columns}")

    target = config["target"]
    if require_target and target not in columns:
        errors.append(f"Training data must contain the '{target}' column.")

    df = df.set_axis(columns, axis=1)
    for col in config["numeric_features"]:
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        not_numeric = df[col].notna() & values.isna()
        if not_numeric.all():
            errors.append(f"'{col}' contains no numbers.")
        elif not_numeric.any():
            warnings.append(f"'{col}' has {not_numeric.sum()} non-numeric value(s).")

        low, high = config["valid_ranges"][col]
        impossible = (values < low) | (values > high)
        if impossible.any():
            warnings.append(f"'{col}' has {impossible.sum()} value(s) outside the valid range [{low}, {high}].")

    if "Type" in df.columns:
        types = df["Type"].astype(str).str.strip().str.upper()
        unexpected = df["Type"].notna() & ~types.isin(config["allowed_types"])
        if unexpected.any():
            warnings.append(
                f"'Type' has {unexpected.sum()} unexpected value(s): {sorted(df.loc[unexpected, 'Type'].unique())}. "
                f"Allowed values are {config['allowed_types']}."
            )

    present = [col for col in feature_columns() if col in df.columns]
    missing_values = df[present].isna().sum().sum()
    if missing_values > 0:
        warnings.append(f"{missing_values} missing value(s) in the input columns.")

    duplicates = df.duplicated().sum()
    if duplicates > 0:
        warnings.append(f"{duplicates} duplicated row(s).")

    return errors, warnings


def data_quality_report(df):
    """One row per column: type, missing values, unique values and outlier count.

    Outliers use the 1.5 x IQR rule. They are only counted, never removed.
    """
    rows = []
    for col in df.columns:
        row = {
            "column": col,
            "type": str(df[col].dtype),
            "missing": df[col].isna().sum(),
            "unique values": df[col].nunique(),
            "outliers (IQR)": None,
        }
        if col in config["numeric_features"]:
            values = pd.to_numeric(df[col], errors="coerce")
            q1, q3 = values.quantile(0.25), values.quantile(0.75)
            iqr = q3 - q1
            row["outliers (IQR)"] = ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cleaning (section 3 of the notebook)
# ---------------------------------------------------------------------------
def fix_column_names(df):
    df = df.copy()
    df.columns = df.columns.str.strip()
    return df


def tidy_machine_type(df):
    df = df.copy()
    df["Type"] = df["Type"].astype(str).str.strip().str.upper()
    df.loc[~df["Type"].isin(config["allowed_types"]), "Type"] = np.nan
    return df


def convert_to_numbers(df):
    df = df.copy()
    for col in config["numeric_features"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def remove_impossible_values(df):
    df = df.copy()
    for col, (low, high) in config["valid_ranges"].items():
        df.loc[(df[col] < low) | (df[col] > high), col] = np.nan
    return df


def drop_rows_without_valid_target(df):
    target = config["target"]
    if target not in df.columns:  # new machines have no label
        return df
    df = df.copy()
    df[target] = pd.to_numeric(df[target], errors="coerce")
    df = df[df[target].isin([0, 1])]
    df[target] = df[target].astype(int)
    return df


def clean(df):
    """Apply the five cleaning steps from the notebook, in the same order."""
    df = fix_column_names(df)
    df = tidy_machine_type(df)
    df = convert_to_numbers(df)
    df = remove_impossible_values(df)
    df = drop_rows_without_valid_target(df)
    return df
