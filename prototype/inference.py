"""CPU inference backend extracted from 07_inference_pipeline.ipynb.
Place this file in prototype/ within the existing project repository.
No model training or official test evaluation is performed here.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
INFERENCE_DIR = RESULTS_DIR / "inference"
SAMPLE_DIR = INFERENCE_DIR / "samples"

with open(MODELS_DIR / "model_config.json") as f:
    model_config = json.load(f)

with open(PROC_DIR / "final_feature_config.json") as f:
    feature_config = json.load(f)


FEATURE_COLUMNS = model_config["feature_columns"]

RAW_SENSORS = feature_config["raw_sensors"]

SLOPE_WINDOW = feature_config["slope_window"]

INITIAL_SLOPE_FILL = feature_config["initial_slope_fill"]


model = XGBRegressor()

model.load_model(
    MODELS_DIR / "xgb_final.json"
)

# CPU inference for portability
model.set_params(device="cpu")


assert len(RAW_SENSORS) == 14
assert len(FEATURE_COLUMNS) == 29
assert SLOPE_WINDOW == 80

assert model.n_features_in_ == 29

assert FEATURE_COLUMNS == feature_config["feature_columns"]

assert model.get_booster().feature_names == FEATURE_COLUMNS

assert model.get_booster().num_boosted_rounds() == 400

REQUIRED_COLUMNS = ["unit", "cycle"] + RAW_SENSORS


def validate_input(data: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and prepare incoming engine sensor data.

    Returns a sorted DataFrame containing the required
    input columns.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Input dataset is empty.")

    if data.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    # Check required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Select required columns without modifying original data
    validated = data[REQUIRED_COLUMNS].copy()

    # Convert all required columns to numeric
    for col in REQUIRED_COLUMNS:

        try:
            validated[col] = pd.to_numeric(
                validated[col],
                errors="raise"
            )

        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Column '{col}' contains non-numeric values."
            ) from exc

    # Missing values
    if validated.isna().any().any():
        raise ValueError("Input contains missing values.")

    # Infinite values
    if not np.isfinite(
        validated.to_numpy(dtype=float)
    ).all():
        raise ValueError("Input contains non-finite values.")

    # Validate engine identifiers and operating cycles
    for col in ["unit", "cycle"]:

        values = validated[col].to_numpy()

        if not np.equal(values, np.floor(values)).all():
            raise ValueError(
                f"Column '{col}' must contain integers."
            )

        if (values <= 0).any():
            raise ValueError(
                f"Column '{col}' must contain positive values."
            )

        validated[col] = validated[col].astype("int64")

    # Duplicate engine-cycle observations
    if validated.duplicated(["unit", "cycle"]).any():
        raise ValueError(
            "Duplicate engine-cycle observations detected."
        )

    # Sort observations chronologically
    validated = validated.sort_values(
        ["unit", "cycle"]
    ).reset_index(drop=True)

    # Verify continuous engine histories
    for unit, engine in validated.groupby("unit"):

        cycles = engine["cycle"].to_numpy()

        expected = np.arange(1, len(cycles) + 1)

        if not np.array_equal(cycles, expected):
            raise ValueError(
                f"Engine {unit} has an incomplete "
                "or non-continuous cycle history."
            )

    return validated


def _slope(a):
    """
    Calculate the least-squares slope of a sequence.
    """

    n = len(a)

    x = np.arange(n)

    xm = x.mean()

    numerator = (
        (x - xm) * (a - a.mean())
    ).sum()

    denominator = (
        (x - xm) ** 2
    ).sum()

    return numerator / denominator


def build_inference_features(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Construct the frozen 29-feature representation
    from incoming engine sensor histories.
    """

    # Validate input
    df = validate_input(data)

    # Group sensor observations by engine
    grouped = df.groupby("unit")[RAW_SENSORS]

    # Calculate trailing least-squares slopes
    slopes = grouped.rolling(
        window=SLOPE_WINDOW,
        min_periods=2
    ).apply(
        _slope,
        raw=True
    )

    slopes = slopes.reset_index(
        level=0,
        drop=True
    )

    slopes = slopes.add_suffix(
        f"_slope{SLOPE_WINDOW}"
    )

    # Join raw observations with slope features
    engineered = df.join(slopes)

    slope_columns = [
        f"{sensor}_slope{SLOPE_WINDOW}"
        for sensor in RAW_SENSORS
    ]

    # Verify undefined slopes occur only at cycle 1
    missing_mask = (
        engineered[slope_columns]
        .isna()
        .any(axis=1)
    )

    if not engineered.loc[
        missing_mask, "cycle"
    ].eq(1).all():

        raise ValueError(
            "Unexpected missing slope values detected."
        )

    # Initialize first-cycle slopes
    engineered[slope_columns] = (
        engineered[slope_columns]
        .fillna(INITIAL_SLOPE_FILL)
    )

    # Preserve the exact trained model feature order
    result = engineered[
        ["unit"] + FEATURE_COLUMNS
    ].copy()

    X_features = result[FEATURE_COLUMNS]

    assert X_features.shape[1] == 29

    assert X_features.columns.tolist() == FEATURE_COLUMNS

    if not np.isfinite(
        X_features.to_numpy()
    ).all():
        raise ValueError(
            "Non-finite engineered features detected."
        )

    return result


def predict_single_engine(
    data: pd.DataFrame
) -> dict:
    """
    Predict RUL at the latest observed cycle
    of a single engine.
    """

    engineered = build_inference_features(data)

    if engineered["unit"].nunique() != 1:
        raise ValueError(
            "Single-engine prediction requires exactly one engine."
        )

    # Select the most recent observation
    latest = engineered.iloc[[-1]]

    # Preserve the trained feature order
    X_latest = latest[FEATURE_COLUMNS]

    # Generate RUL prediction
    prediction = float(
        model.predict(X_latest)[0]
    )

    if not np.isfinite(prediction):
        raise ValueError(
            "Model returned a non-finite prediction."
        )

    return {
        "unit": int(latest["unit"].iloc[0]),
        "observed_cycles": int(
            latest["cycle"].iloc[0]
        ),
        "predicted_RUL": prediction
    }


def predict_batch(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Predict RUL at the latest observed cycle
    of every engine in the input dataset.
    """

    engineered = build_inference_features(data)

    # Select the last observation of each engine
    latest = (
        engineered
        .groupby("unit", sort=True)
        .tail(1)
        .reset_index(drop=True)
    )

    # Prepare model inputs
    X_latest = latest[FEATURE_COLUMNS]

    # Generate predictions
    predictions = model.predict(X_latest)

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Model returned non-finite predictions."
        )

    results = pd.DataFrame({
        "unit": latest["unit"].to_numpy(),

        "observed_cycles":
            latest["cycle"].to_numpy(),

        "predicted_RUL": predictions
    })

    return results.sort_values(
        "unit"
    ).reset_index(drop=True)


def predict_trajectory(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Generate causal RUL predictions for every
    observed operating cycle.
    """

    engineered = build_inference_features(data)

    X_trajectory = engineered[FEATURE_COLUMNS]

    predictions = model.predict(X_trajectory)

    if not np.isfinite(predictions).all():
        raise ValueError("Model returned non-finite predictions.")

    trajectory = engineered[["unit", "cycle"]].copy()

    trajectory["predicted_RUL"] = predictions
    return trajectory.reset_index(drop=True)


def predict_from_csv(
    file_path,
    mode="batch",
    output_path=None
) -> pd.DataFrame:
    """
    Generate RUL predictions from a CSV file.

    Parameters
    ----------
    file_path : str or Path
        Input CSV containing engine sensor histories.

    mode : str
        "single", "batch", or "trajectory".

    output_path : str or Path, optional
        Destination for exported predictions.

    Returns
    -------
    pd.DataFrame
        Generated RUL predictions.
    """

    supported_modes = {
        "single",
        "batch",
        "trajectory"
    }

    if mode not in supported_modes:
        raise ValueError(
            f"Invalid prediction mode: {mode}. "
            f"Supported modes: {sorted(supported_modes)}"
        )

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {file_path}"
        )

    if file_path.suffix.lower() != ".csv":
        raise ValueError(
            "Input file must have a .csv extension."
        )

    # Inspect the original header before pandas can rename duplicates.
    import csv

    try:
        with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle), [])
            if not header:
                raise ValueError("Input CSV is empty or has no header.")
            if len(header) != len(set(header)):
                raise ValueError("Duplicate column names detected.")
            handle.seek(0)
            data = pd.read_csv(handle)

    except (csv.Error, UnicodeError) as exc:
        raise ValueError("Input CSV could not be decoded or parsed.") from exc

    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            "Input CSV is empty."
        ) from exc

    except pd.errors.ParserError as exc:
        raise ValueError(
            "Input CSV could not be parsed."
        ) from exc

    if mode == "single":

        predictions = pd.DataFrame([
            predict_single_engine(data)
        ])

    elif mode == "batch":

        predictions = predict_batch(data)

    else:

        predictions = predict_trajectory(data)

    if output_path is not None:

        output_path = Path(output_path)

        if output_path.resolve() == file_path.resolve():
            raise ValueError(
                "Output path must not overwrite the input file."
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        predictions.to_csv(
            output_path,
            index=False
        )

        print("Predictions exported:", output_path)

    return predictions
