
import numpy as np
import pandas as pd
import pytest

from backend.preprocessing import (
    MODALITIES,
    PROCESSED_FEATURE_COUNTS,
    InputValidationError,
    get_expected_feature_names,
    get_selected_feature_names,
    load_preprocessor,
    load_label_encoder,
    transform_molecular_features,
    separate_modalities,
    preprocess_patient,
)


# --------------------------------------------------
# Synthetic molecular patient fixture
# --------------------------------------------------

@pytest.fixture
def raw_patient():

    names = get_expected_feature_names()

    rng = np.random.default_rng(42)

    values = rng.random((1, len(names)))

    return pd.DataFrame(values, columns=names)


# --------------------------------------------------
# Saved preprocessing object tests
# --------------------------------------------------

def test_preprocessor_loading():

    p = load_preprocessor()

    assert p.n_features_in_ == 34580

    assert len(p.get_feature_names_out()) == 250

    assert p is load_preprocessor()


def test_label_encoder_loading():

    encoder = load_label_encoder()

    assert encoder.classes_.tolist() == [
        "Stage I",
        "Stage II",
        "Stage III"
    ]

    assert encoder.transform(
        encoder.classes_
    ).tolist() == [0, 1, 2]

    assert encoder is load_label_encoder()


# --------------------------------------------------
# Molecular transformation tests
# --------------------------------------------------

def test_transformed_dimensions(raw_patient):

    transformed, report = transform_molecular_features(
        raw_patient
    )

    assert transformed.shape == (1, 250)

    assert transformed.dtype == np.float64

    assert np.isfinite(transformed).all()

    assert report["transformation_successful"]


def test_original_preprocessor_equivalence(raw_patient):

    original = load_preprocessor().transform(
        raw_patient
    )

    backend, report = transform_molecular_features(
        raw_patient
    )

    maximum_difference = np.max(
        np.abs(original - backend)
    )

    print(
        "Maximum preprocessing difference:",
        maximum_difference
    )

    np.testing.assert_array_equal(
        original,
        backend
    )


def test_reordered_input_equivalence(raw_patient):

    original, _ = transform_molecular_features(
        raw_patient
    )

    reordered, _ = transform_molecular_features(
        raw_patient.iloc[:, ::-1]
    )

    np.testing.assert_array_equal(
        original,
        reordered
    )


def test_missing_value_imputation(raw_patient):

    selected = get_selected_feature_names()

    raw_patient.loc[
        0, list(selected["protein"][:2])
    ] = np.nan

    transformed, report = transform_molecular_features(
        raw_patient
    )

    assert transformed.shape == (1, 250)

    assert np.isfinite(transformed).all()

    assert not np.isnan(transformed).any()

    assert (
        report["validation_report"]["total_missing_values"]
        == 2
    )


# --------------------------------------------------
# Modality separation tests
# --------------------------------------------------

def test_modality_separation():

    transformed = np.arange(
        250, dtype=np.float64
    ).reshape(1, 250)

    features = separate_modalities(transformed)

    assert tuple(features.keys()) == MODALITIES

    for modality in MODALITIES:

        assert features[modality].shape == (
            PROCESSED_FEATURE_COUNTS[modality],
        )

    reconstructed = np.concatenate(
        list(features.values())
    )

    np.testing.assert_array_equal(
        reconstructed,
        transformed[0]
    )


def test_invalid_transformed_dimensions():

    invalid = np.zeros((1, 249))

    with pytest.raises(InputValidationError):

        separate_modalities(invalid)


def test_invalid_transformed_values():

    invalid = np.zeros((1, 250))

    invalid[0, 0] = np.inf

    with pytest.raises(InputValidationError):

        separate_modalities(invalid)


# --------------------------------------------------
# Complete preprocessing pipeline tests
# --------------------------------------------------

def test_complete_preprocessing_pipeline(raw_patient):

    features, report = preprocess_patient(
        raw_patient
    )

    assert report["preprocessing_successful"]

    assert report["input_features"] == 34580

    assert report["output_features"] == 250

    assert report["patient_count"] == 1

    assert sum(
        values.size
        for values in features.values()
    ) == 250

    assert all(
        np.isfinite(values).all()
        for values in features.values()
    )


def test_preprocessing_repeatability(raw_patient):

    first, _ = preprocess_patient(raw_patient)

    second, _ = preprocess_patient(raw_patient)

    for modality in MODALITIES:

        np.testing.assert_array_equal(
            first[modality],
            second[modality]
        )


def test_input_data_preserved(raw_patient):

    original = raw_patient.copy(deep=True)

    preprocess_patient(raw_patient)

    pd.testing.assert_frame_equal(
        raw_patient,
        original
    )
