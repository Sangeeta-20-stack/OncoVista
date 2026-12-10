
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# File paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

PREPROCESSING_DIR = BASE_DIR / "preprocessing_objects"

PREPROCESSOR_PATH = (
    PREPROCESSING_DIR / "multiview_gnn_preprocessor.joblib"
)

LABEL_ENCODER_PATH = (
    PREPROCESSING_DIR / "multiview_gnn_label_encoder.joblib"
)


# --------------------------------------------------
# Input configuration
# --------------------------------------------------

MODALITIES = ("rna", "mut", "mirna", "protein")

RAW_FEATURE_COUNTS = {
    "rna": 19485,
    "mut": 13319,
    "mirna": 1553,
    "protein": 223,
}

PROCESSED_FEATURE_COUNTS = {
    "rna": 100,
    "mut": 50,
    "mirna": 50,
    "protein": 50,
}

TOTAL_RAW_FEATURES = 34580
TOTAL_PROCESSED_FEATURES = 250

STAGE_NAMES = ("Stage I", "Stage II", "Stage III")

MAX_PATIENTS_PER_REQUEST = 1


# --------------------------------------------------
# Custom input validation exception
# --------------------------------------------------

class InputValidationError(ValueError):
    """Raised when molecular input validation fails."""

    pass


# --------------------------------------------------
# Configuration verification
# --------------------------------------------------

def verify_input_configuration():

    if sum(RAW_FEATURE_COUNTS.values()) != TOTAL_RAW_FEATURES:
        raise RuntimeError("Incorrect raw feature configuration")

    if sum(PROCESSED_FEATURE_COUNTS.values()) != TOTAL_PROCESSED_FEATURES:
        raise RuntimeError("Incorrect processed feature configuration")

    if tuple(RAW_FEATURE_COUNTS) != MODALITIES:
        raise RuntimeError("Incorrect raw modality ordering")

    if tuple(PROCESSED_FEATURE_COUNTS) != MODALITIES:
        raise RuntimeError("Incorrect processed modality ordering")

    if not PREPROCESSOR_PATH.is_file():
        raise FileNotFoundError(PREPROCESSOR_PATH)

    if not LABEL_ENCODER_PATH.is_file():
        raise FileNotFoundError(LABEL_ENCODER_PATH)

    return True


# --------------------------------------------------
# Configuration execution test
# --------------------------------------------------

if __name__ == "__main__":

    print("Modalities:", MODALITIES)
    print("Raw feature counts:", RAW_FEATURE_COUNTS)
    print("Processed feature counts:", PROCESSED_FEATURE_COUNTS)
    print("Total raw features:", TOTAL_RAW_FEATURES)
    print("Total processed features:", TOTAL_PROCESSED_FEATURES)
    print("Maximum patients per request:", MAX_PATIENTS_PER_REQUEST)
    print("Preprocessor exists:", PREPROCESSOR_PATH.is_file())
    print("Label encoder exists:", LABEL_ENCODER_PATH.is_file())
    print("Configuration valid:", verify_input_configuration())


# --------------------------------------------------
# Expected molecular feature names
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_expected_feature_names():

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    feature_names = tuple(preprocessor.feature_names_in_)

    if len(feature_names) != TOTAL_RAW_FEATURES:
        raise RuntimeError("Unexpected raw feature count")

    if len(set(feature_names)) != TOTAL_RAW_FEATURES:
        raise RuntimeError("Duplicate expected feature names")

    return feature_names


# --------------------------------------------------
# Molecular feature name validation
# --------------------------------------------------

def validate_feature_names(data):

    if not isinstance(data, pd.DataFrame):
        raise InputValidationError(
            "Molecular input must be a pandas DataFrame"
        )

    if data.columns.duplicated().any():
        raise InputValidationError(
            "Duplicate molecular feature names detected"
        )

    expected = get_expected_feature_names()

    expected_set = set(expected)
    received_set = set(data.columns)

    missing = expected_set - received_set
    unexpected = received_set - expected_set

    if missing or unexpected:
        raise InputValidationError(
            f"Invalid molecular columns. "
            f"Missing: {len(missing)}, "
            f"Unexpected: {len(unexpected)}"
        )

    # Restore the original research feature order
    return data.loc[:, list(expected)].copy()


# --------------------------------------------------
# Numerical value validation
# --------------------------------------------------

def validate_numerical_values(data):

    if not isinstance(data, pd.DataFrame):
        raise InputValidationError(
            "Molecular input must be a pandas DataFrame"
        )

    if len(data) != MAX_PATIENTS_PER_REQUEST:
        raise InputValidationError(
            "Exactly one patient is required per request"
        )

    try:
        numeric_data = data.apply(
            pd.to_numeric,
            errors="raise"
        )

        values = numeric_data.to_numpy(dtype=np.float64)

    except (ValueError, TypeError, OverflowError) as error:
        raise InputValidationError(
            "Molecular features must contain numerical values"
        ) from error

    if np.isinf(values).any():
        raise InputValidationError(
            "Infinite molecular values are not allowed"
        )

    return pd.DataFrame(
        values,
        columns=data.columns,
        index=data.index
    )

# --------------------------------------------------
# Missing-value validation configuration
# --------------------------------------------------

MAX_MISSING_FRACTION = 0.05

MODALITY_PREFIXES = {
    "rna": "RNA_",
    "mut": "MUT_",
    "mirna": "MIRNA_",
    "protein": "PROT_",
}


# --------------------------------------------------
# Missing-value validation
# --------------------------------------------------

def validate_missing_values(data):

    data = validate_feature_names(data)
    data = validate_numerical_values(data)

    missing_report = {}

    for modality in MODALITIES:

        prefix = MODALITY_PREFIXES[modality]

        columns = [
            column for column in data.columns
            if column.startswith(prefix)
        ]

        total_features = len(columns)

        if total_features != RAW_FEATURE_COUNTS[modality]:
            raise RuntimeError(
                f"Incorrect feature count for {modality}"
            )

        missing_count = int(
            data[columns].isna().sum().sum()
        )

        missing_fraction = missing_count / total_features

        if missing_count == total_features:
            raise InputValidationError(
                f"Entire {modality} modality is missing"
            )

        if missing_fraction > MAX_MISSING_FRACTION:
            raise InputValidationError(
                f"Too many missing values in {modality}: "
                f"{missing_fraction:.2%}. "
                f"Maximum allowed: {MAX_MISSING_FRACTION:.2%}"
            )

        missing_report[modality] = {
            "total_features": total_features,
            "missing_features": missing_count,
            "missing_percentage": missing_fraction * 100,
        }

    return missing_report


# --------------------------------------------------
# Selected feature missing-value configuration
# --------------------------------------------------

MAX_SELECTED_MISSING_FRACTION = 0.05


@lru_cache(maxsize=1)
def get_selected_feature_names():

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    output_names = preprocessor.get_feature_names_out()

    selected_features = {}

    for modality in MODALITIES:

        output_slice = preprocessor.output_indices_[modality]

        names = tuple(
            name.split("__", 1)[1]
            for name in output_names[output_slice]
        )

        if len(names) != PROCESSED_FEATURE_COUNTS[modality]:
            raise RuntimeError(
                f"Incorrect selected feature count for {modality}"
            )

        if not set(names).issubset(get_expected_feature_names()):
            raise RuntimeError(
                f"Invalid selected feature names for {modality}"
            )

        selected_features[modality] = names

    return selected_features


# --------------------------------------------------
# Selected feature missing-value validation
# --------------------------------------------------

def validate_selected_missing_values(data):

    data = validate_feature_names(data)
    data = validate_numerical_values(data)

    selected_features = get_selected_feature_names()

    missing_report = {}

    for modality in MODALITIES:

        columns = list(selected_features[modality])

        total_features = len(columns)

        missing_count = int(
            data[columns].isna().sum().sum()
        )

        missing_fraction = missing_count / total_features

        if missing_fraction > MAX_SELECTED_MISSING_FRACTION:
            raise InputValidationError(
                f"Too many missing selected features in {modality}: "
                f"{missing_fraction:.2%}. "
                f"Maximum allowed: "
                f"{MAX_SELECTED_MISSING_FRACTION:.2%}"
            )

        missing_report[modality] = {
            "selected_features": total_features,
            "missing_features": missing_count,
            "missing_percentage": missing_fraction * 100,
        }

    return missing_report


# --------------------------------------------------
# Preprocessed molecular input validation
# --------------------------------------------------

def validate_preprocessed_input(data):

    if not isinstance(data, dict):
        raise InputValidationError(
            "Preprocessed input must be a dictionary"
        )

    if set(data.keys()) != set(MODALITIES):
        raise InputValidationError(
            "Preprocessed input must contain exactly "
            "rna, mut, mirna and protein"
        )

    validated_data = {}

    for modality in MODALITIES:

        values = data[modality]

        expected_count = PROCESSED_FEATURE_COUNTS[modality]

        if not isinstance(values, (list, tuple, np.ndarray)):
            raise InputValidationError(
                f"{modality} must contain an array of values"
            )

        if len(values) != expected_count:
            raise InputValidationError(
                f"{modality} requires exactly "
                f"{expected_count} features"
            )

        for value in values:

            if isinstance(value, (bool, np.bool_)):
                raise InputValidationError(
                    f"Boolean values are not allowed in {modality}"
                )

            if not isinstance(
                value,
                (int, float, np.integer, np.floating)
            ):
                raise InputValidationError(
                    f"Non-numeric value detected in {modality}"
                )

        try:
            array = np.asarray(values, dtype=np.float64)

        except (ValueError, TypeError, OverflowError) as error:
            raise InputValidationError(
                f"Invalid numerical values in {modality}"
            ) from error

        if array.shape != (expected_count,):
            raise InputValidationError(
                f"Incorrect feature dimensions in {modality}"
            )

        if not np.isfinite(array).all():
            raise InputValidationError(
                f"Missing or infinite values in {modality}"
            )

        validated_data[modality] = array

    return validated_data


# --------------------------------------------------
# Saved molecular preprocessor loading
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_preprocessor():

    if not PREPROCESSOR_PATH.is_file():
        raise FileNotFoundError(PREPROCESSOR_PATH)

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    if not callable(getattr(preprocessor, "transform", None)):
        raise RuntimeError(
            "Invalid preprocessing object"
        )

    if not hasattr(preprocessor, "transformers_"):
        raise RuntimeError(
            "Preprocessor has not been fitted"
        )

    if preprocessor.n_features_in_ != TOTAL_RAW_FEATURES:
        raise RuntimeError(
            "Incorrect preprocessor input dimensions"
        )

    output_names = preprocessor.get_feature_names_out()

    if len(output_names) != TOTAL_PROCESSED_FEATURES:
        raise RuntimeError(
            "Incorrect preprocessor output dimensions"
        )

    fitted_modalities = tuple(
        name
        for name, pipeline, columns
        in preprocessor.transformers_
    )

    if fitted_modalities != MODALITIES:
        raise RuntimeError(
            "Incorrect fitted modality ordering"
        )

    for modality in MODALITIES:

        output_slice = preprocessor.output_indices_[modality]

        output_count = (
            output_slice.stop - output_slice.start
        )

        if output_count != PROCESSED_FEATURE_COUNTS[modality]:
            raise RuntimeError(
                f"Incorrect output dimensions for {modality}"
            )

    return preprocessor


# --------------------------------------------------
# Saved label encoder loading
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_label_encoder():

    if not LABEL_ENCODER_PATH.is_file():
        raise FileNotFoundError(LABEL_ENCODER_PATH)

    encoder = joblib.load(LABEL_ENCODER_PATH)

    if not hasattr(encoder, "classes_"):
        raise RuntimeError(
            "Label encoder has not been fitted"
        )

    if not callable(getattr(encoder, "inverse_transform", None)):
        raise RuntimeError(
            "Invalid label encoder"
        )

    if tuple(encoder.classes_) != STAGE_NAMES:
        raise RuntimeError(
            "Incorrect cancer stage mapping"
        )

    encoded = encoder.transform(list(STAGE_NAMES))

    if not np.array_equal(encoded, np.arange(3)):
        raise RuntimeError(
            "Incorrect encoded class values"
        )

    return encoder


# --------------------------------------------------
# Combined raw molecular input validation
# --------------------------------------------------

def validate_raw_input(data):

    # Validate feature names and restore original order
    validated_data = validate_feature_names(data)

    # Validate numerical values and patient count
    validated_data = validate_numerical_values(
        validated_data
    )

    # Validate missing values across original features
    raw_missing_report = validate_missing_values(
        validated_data
    )

    # Validate missing values across selected features
    selected_missing_report = validate_selected_missing_values(
        validated_data
    )

    validation_report = {
        "validation_successful": True,
        "patient_count": len(validated_data),
        "total_features": validated_data.shape[1],
        "total_missing_values": int(
            validated_data.isna().sum().sum()
        ),
        "raw_missing_report": raw_missing_report,
        "selected_missing_report": selected_missing_report,
    }

    return validated_data, validation_report


# --------------------------------------------------
# Molecular feature transformation
# --------------------------------------------------

def transform_molecular_features(data):

    # Validate original molecular input
    validated_data, validation_report = validate_raw_input(
        data
    )

    # Load the original fitted research preprocessor
    preprocessor = load_preprocessor()

    # Apply the saved preprocessing pipeline
    transformed_data = preprocessor.transform(
        validated_data
    )

    transformed_data = np.asarray(
        transformed_data,
        dtype=np.float64
    )

    expected_shape = (
        MAX_PATIENTS_PER_REQUEST,
        TOTAL_PROCESSED_FEATURES
    )

    # Verify transformed dimensions
    if transformed_data.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected transformed shape: "
            f"{transformed_data.shape}"
        )

    # Verify numerical integrity
    if not np.isfinite(transformed_data).all():
        raise InputValidationError(
            "Preprocessing produced non-finite values"
        )

    # Verify compatibility with the GNN's float32 input
    if np.any(
        np.abs(transformed_data) > np.finfo(np.float32).max
    ):
        raise InputValidationError(
            "Transformed features exceed model numerical limits"
        )

    transformation_report = {
        "transformation_successful": True,
        "input_features": validated_data.shape[1],
        "output_features": transformed_data.shape[1],
        "output_dtype": str(transformed_data.dtype),
        "all_values_finite": True,
        "validation_report": validation_report,
    }

    return transformed_data, transformation_report



# --------------------------------------------------
# Molecular modality separation
# --------------------------------------------------

def separate_modalities(transformed_data):

    transformed_data = np.asarray(
        transformed_data,
        dtype=np.float64
    )

    expected_shape = (
        MAX_PATIENTS_PER_REQUEST,
        TOTAL_PROCESSED_FEATURES
    )

    if transformed_data.shape != expected_shape:
        raise InputValidationError(
            f"Expected transformed shape {expected_shape}, "
            f"received {transformed_data.shape}"
        )

    if not np.isfinite(transformed_data).all():
        raise InputValidationError(
            "Transformed data contains non-finite values"
        )

    preprocessor = load_preprocessor()

    patient_features = {}

    for modality in MODALITIES:

        output_slice = preprocessor.output_indices_[modality]

        modality_features = transformed_data[
            0, output_slice
        ].copy()

        expected_count = PROCESSED_FEATURE_COUNTS[modality]

        if modality_features.shape != (expected_count,):
            raise RuntimeError(
                f"Incorrect feature dimensions for {modality}"
            )

        patient_features[modality] = modality_features

    # Verify separated molecular inputs
    patient_features = validate_preprocessed_input(
        patient_features
    )

    return patient_features


# --------------------------------------------------
# Complete molecular preprocessing pipeline
# --------------------------------------------------

def preprocess_patient(data):

    # Validate and transform raw molecular input
    transformed_data, transformation_report = (
        transform_molecular_features(data)
    )

    # Separate transformed features into four modalities
    patient_features = separate_modalities(
        transformed_data
    )

    # Verify total number of processed features
    total_features = sum(
        values.size
        for values in patient_features.values()
    )

    if total_features != TOTAL_PROCESSED_FEATURES:
        raise RuntimeError(
            "Incorrect total processed feature count"
        )

    # Generate modality-level information
    modality_report = {}

    for modality in MODALITIES:

        values = patient_features[modality]

        modality_report[modality] = {
            "feature_count": int(values.size),
            "dtype": str(values.dtype),
            "all_values_finite": bool(
                np.isfinite(values).all()
            ),
        }

    # Generate complete preprocessing report
    preprocessing_report = {
        "preprocessing_successful": True,
        "input_features": TOTAL_RAW_FEATURES,
        "output_features": total_features,
        "patient_count": MAX_PATIENTS_PER_REQUEST,
        "modalities": modality_report,
        "transformation_report": transformation_report,
    }

    return patient_features, preprocessing_report
