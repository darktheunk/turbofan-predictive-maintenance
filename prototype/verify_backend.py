"""Compare prototype outputs with Notebook 07's saved demonstration CSVs."""
import numpy as np
import pandas as pd

from inference import (
    SAMPLE_DIR, INFERENCE_DIR, FEATURE_COLUMNS, REQUIRED_COLUMNS,
    model, predict_from_csv, validate_input,
)


def check(mode, sample_name, reference_name, key_columns):
    actual = predict_from_csv(SAMPLE_DIR / sample_name, mode=mode)
    expected = pd.read_csv(INFERENCE_DIR / reference_name)
    assert len(actual) == len(expected)
    np.testing.assert_array_equal(
        actual[key_columns].to_numpy(), expected[key_columns].to_numpy()
    )
    np.testing.assert_allclose(
        actual["predicted_RUL"].to_numpy(),
        expected["predicted_RUL"].to_numpy(),
        rtol=1e-6, atol=1e-5,
    )
    print(f"{mode.capitalize()} inference: PASSED ({len(actual)} rows)")
    if mode != "trajectory":
        print(actual.round(3).to_string(index=False))


if __name__ == "__main__":
    print("Model integrity checks: PASSED")
    print("Features:", len(FEATURE_COLUMNS))
    print("Required input columns:", len(REQUIRED_COLUMNS))
    print("Boosting rounds:", model.get_booster().num_boosted_rounds())
    print("Device:", model.get_params()["device"])

    check("single", "single_engine_input.csv", "single_engine_predictions.csv",
          ["unit", "observed_cycles"])
    check("batch", "batch_engine_input.csv", "batch_engine_predictions.csv",
          ["unit", "observed_cycles"])
    check("trajectory", "single_engine_input.csv", "engine_trajectory_predictions.csv",
          ["unit", "cycle"])

    sample = pd.read_csv(SAMPLE_DIR / "single_engine_input.csv")
    validate_input(sample)
    try:
        validate_input(sample.drop(columns=[REQUIRED_COLUMNS[-1]]))
    except ValueError:
        print("Missing sensor rejection: PASSED")
    else:
        raise AssertionError("Invalid input was accepted")
    print("Prototype backend verification: PASSED")
