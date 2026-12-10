
import numpy as np
import pandas as pd
import pytest

from backend.preprocessing import (
    InputValidationError,
    MODALITIES,
    PROCESSED_FEATURE_COUNTS,
    get_expected_feature_names,
    get_selected_feature_names,
    validate_feature_names,
    validate_numerical_values,
    validate_missing_values,
    validate_selected_missing_values,
    validate_preprocessed_input,
)


# --------------------------------------------------
# Test fixtures
# --------------------------------------------------

@pytest.fixture
def raw_patient():

    names = get_expected_feature_names()

    return pd.DataFrame(
        np.zeros((1, len(names))),
        columns=names
    )


@pytest.fixture
def processed_patient():

    return {
        modality: [0.0] * PROCESSED_FEATURE_COUNTS[modality]
        for modality in MODALITIES
    }


# --------------------------------------------------
# Molecular feature name tests
# --------------------------------------------------

def test_valid_feature_names(raw_patient):

    result = validate_feature_names(raw_patient)

    assert result.shape == (1, 34580)


def test_rearranged_feature_names(raw_patient):

    shuffled = raw_patient.iloc[:, ::-1]

    result = validate_feature_names(shuffled)

    assert tuple(result.columns) == get_expected_feature_names()


def test_missing_feature_name(raw_patient):

    invalid = raw_patient.iloc[:, 1:]

    with pytest.raises(InputValidationError):
        validate_feature_names(invalid)


def test_unexpected_feature_name(raw_patient):

    raw_patient["UNKNOWN_FEATURE"] = 0.0

    with pytest.raises(InputValidationError):
        validate_feature_names(raw_patient)


def test_duplicate_feature_name(raw_patient):

    invalid = pd.concat(
        [raw_patient, raw_patient.iloc[:, :1]],
        axis=1
    )

    with pytest.raises(InputValidationError):
        validate_feature_names(invalid)


# --------------------------------------------------
# Numerical value tests
# --------------------------------------------------

def test_valid_numerical_values(raw_patient):

    result = validate_numerical_values(raw_patient)

    assert result.to_numpy().dtype == np.float64


def test_non_numeric_value(raw_patient):

    raw_patient = raw_patient.astype(object)

    raw_patient.iloc[0, 0] = "invalid"

    with pytest.raises(InputValidationError):
        validate_numerical_values(raw_patient)


def test_infinite_value(raw_patient):

    raw_patient.iloc[0, 0] = np.inf

    with pytest.raises(InputValidationError):
        validate_numerical_values(raw_patient)


def test_empty_patient_input(raw_patient):

    with pytest.raises(InputValidationError):
        validate_numerical_values(raw_patient.iloc[:0])


def test_multiple_patients(raw_patient):

    invalid = pd.concat(
        [raw_patient, raw_patient],
        ignore_index=True
    )

    with pytest.raises(InputValidationError):
        validate_numerical_values(invalid)


# --------------------------------------------------
# Missing-value tests
# --------------------------------------------------

def test_no_missing_values(raw_patient):

    report = validate_missing_values(raw_patient)

    assert all(
        item["missing_features"] == 0
        for item in report.values()
    )


def test_permitted_missing_values(raw_patient):

    columns = [
        name for name in raw_patient.columns
        if name.startswith("PROT_")
    ]

    raw_patient.loc[0, columns[:5]] = np.nan

    report = validate_missing_values(raw_patient)

    assert report["protein"]["missing_features"] == 5


def test_excessive_missing_values(raw_patient):

    columns = [
        name for name in raw_patient.columns
        if name.startswith("PROT_")
    ]

    raw_patient.loc[0, columns[:12]] = np.nan

    with pytest.raises(InputValidationError):
        validate_missing_values(raw_patient)


def test_entire_modality_missing(raw_patient):

    columns = [
        name for name in raw_patient.columns
        if name.startswith("PROT_")
    ]

    raw_patient.loc[0, columns] = np.nan

    with pytest.raises(InputValidationError):
        validate_missing_values(raw_patient)


def test_permitted_selected_missing_values(raw_patient):

    selected = get_selected_feature_names()

    raw_patient.loc[
        0, list(selected["protein"][:2])
    ] = np.nan

    report = validate_selected_missing_values(raw_patient)

    assert report["protein"]["missing_features"] == 2


def test_excessive_selected_missing_values(raw_patient):

    selected = get_selected_feature_names()

    raw_patient.loc[
        0, list(selected["protein"][:3])
    ] = np.nan

    with pytest.raises(InputValidationError):
        validate_selected_missing_values(raw_patient)


# --------------------------------------------------
# Preprocessed input tests
# --------------------------------------------------

def test_valid_preprocessed_input(processed_patient):

    result = validate_preprocessed_input(processed_patient)

    assert sum(v.size for v in result.values()) == 250

    assert all(
        np.isfinite(v).all()
        for v in result.values()
    )


def test_missing_modality(processed_patient):

    del processed_patient["rna"]

    with pytest.raises(InputValidationError):
        validate_preprocessed_input(processed_patient)


def test_unexpected_modality(processed_patient):

    processed_patient["unknown"] = [0.0]

    with pytest.raises(InputValidationError):
        validate_preprocessed_input(processed_patient)


def test_incorrect_feature_count(processed_patient):

    processed_patient["rna"] = [0.0] * 99

    with pytest.raises(InputValidationError):
        validate_preprocessed_input(processed_patient)


@pytest.mark.parametrize(
    "invalid_value",
    [None, np.nan, np.inf, -np.inf, "1.25", True]
)
def test_invalid_preprocessed_values(
    processed_patient,
    invalid_value
):

    processed_patient["rna"][0] = invalid_value

    with pytest.raises(InputValidationError):
        validate_preprocessed_input(processed_patient)
