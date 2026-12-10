
import json
from uuid import UUID

import numpy as np
import pytest

from backend.preprocessing import (
    MODALITIES,
    PROCESSED_FEATURE_COUNTS,
    InputValidationError,
)

from backend.csv_processor import (
    generate_synthetic_csv,
    process_csv_patient,
)

from backend.prediction import predict_new_patient

from backend.prediction_service import (
    predict_from_csv,
    predict_from_preprocessed,
    predict_demo_patient,
)


# ==================================================
# TEST FIXTURES
# ==================================================

@pytest.fixture
def processed_patient():

    return {
        modality: [0.0] * PROCESSED_FEATURE_COUNTS[modality]
        for modality in MODALITIES
    }


@pytest.fixture(scope="module")
def synthetic_csv(tmp_path_factory):

    folder = tmp_path_factory.mktemp("csv_data")

    path = generate_synthetic_csv(
        folder / "synthetic_patient.csv"
    )

    return path.read_bytes()


@pytest.fixture(scope="module")
def demo_report():

    return predict_demo_patient()


@pytest.fixture(scope="module")
def csv_report(synthetic_csv):

    return predict_from_csv(
        "synthetic_patient.csv",
        synthetic_csv
    )


# ==================================================
# SYNTHETIC DEMO TESTS
# ==================================================

def test_demo_prediction(demo_report):

    assert demo_report["status"] == "success"

    assert demo_report["synthetic_demo"] is True

    assert demo_report["input_type"] == "synthetic_demo"

    assert demo_report["prediction"]["predicted_stage"] in (
        "Stage I",
        "Stage II",
        "Stage III",
    )


def test_demo_reference_prediction(demo_report):

    prediction = demo_report["prediction"]

    assert prediction["predicted_class"] == 1

    assert prediction["predicted_stage"] == "Stage II"

    scores = list(
        prediction["stage_scores"].values()
    )

    expected = [
        0.20862458646297455,
        0.48570486903190613,
        0.30567049980163574,
    ]

    np.testing.assert_allclose(
        scores,
        expected,
        rtol=1e-5,
        atol=1e-5
    )


# ==================================================
# PREPROCESSED INPUT TESTS
# ==================================================

def test_preprocessed_prediction(processed_patient):

    report = predict_from_preprocessed(
        processed_patient
    )

    assert report["status"] == "success"

    assert report["input_type"] == "preprocessed_json"

    assert report["synthetic_demo"] is False

    assert report["molecular_summary"]["total_features"] == 250


def test_preprocessed_direct_model_equivalence(
    processed_patient
):

    direct = predict_new_patient(
        processed_patient
    )

    report = predict_from_preprocessed(
        processed_patient
    )

    assert (
        report["prediction"]["predicted_stage"]
        == direct["Predicted Stage"]
    )

    expected = [
        direct["Stage I Probability"],
        direct["Stage II Probability"],
        direct["Stage III Probability"],
    ]

    actual = list(
        report["prediction"]["stage_scores"].values()
    )

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-7
    )


def test_invalid_preprocessed_input(processed_patient):

    processed_patient["rna"] = [0.0] * 99

    with pytest.raises(InputValidationError):

        predict_from_preprocessed(
            processed_patient
        )


# ==================================================
# CSV PREDICTION TESTS
# ==================================================

def test_csv_prediction(csv_report):

    assert csv_report["status"] == "success"

    assert csv_report["input_type"] == "raw_csv"

    assert csv_report["molecular_summary"]["total_features"] == 250

    assert (
        csv_report["processing_report"]["original_features"]
        == 34580
    )


def test_csv_direct_model_equivalence(
    synthetic_csv,
    csv_report
):

    features, _ = process_csv_patient(
        "synthetic_patient.csv",
        synthetic_csv
    )

    direct = predict_new_patient(features)

    assert (
        csv_report["prediction"]["predicted_stage"]
        == direct["Predicted Stage"]
    )

    expected = [
        direct["Stage I Probability"],
        direct["Stage II Probability"],
        direct["Stage III Probability"],
    ]

    actual = list(
        csv_report["prediction"]["stage_scores"].values()
    )

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-7
    )


def test_invalid_csv_prediction():

    with pytest.raises(InputValidationError):

        predict_from_csv(
            "invalid.csv",
            b"invalid,data\n1,2"
        )


def test_filename_not_exposed(csv_report):

    assert "filename" not in csv_report["processing_report"]

    assert "synthetic_patient.csv" not in json.dumps(
        csv_report
    )


# ==================================================
# PREDICTION REPORT TESTS
# ==================================================

def test_report_structure(demo_report):

    required_keys = {
        "report_id",
        "generated_at",
        "application",
        "report_type",
        "status",
        "input_type",
        "synthetic_demo",
        "model",
        "prediction",
        "molecular_summary",
        "processing_report",
        "limitations",
        "disclaimer",
    }

    assert required_keys.issubset(
        demo_report.keys()
    )


def test_prediction_scores(demo_report):

    prediction = demo_report["prediction"]

    scores = np.asarray(
        list(prediction["stage_scores"].values())
    )

    assert np.isfinite(scores).all()

    assert np.all(scores >= 0)

    assert np.all(scores <= 1)

    assert np.isclose(scores.sum(), 1.0)

    assert prediction["predicted_class"] == int(
        np.argmax(scores)
    )

    assert np.isclose(
        prediction["maximum_score"],
        scores.max()
    )


def test_molecular_summary(demo_report):

    summary = demo_report["molecular_summary"]

    assert summary["total_features"] == 250

    for modality in MODALITIES:

        assert (
            summary["modalities"][modality]["feature_count"]
            == PROCESSED_FEATURE_COUNTS[modality]
        )

        assert (
            summary["modalities"][modality]["all_values_finite"]
            is True
        )


def test_report_json_serialization(demo_report):

    serialized = json.dumps(
        demo_report,
        allow_nan=False
    )

    restored = json.loads(serialized)

    assert restored == demo_report


def test_unique_report_identifiers():

    first = predict_demo_patient()

    second = predict_demo_patient()

    UUID(first["report_id"])

    UUID(second["report_id"])

    assert first["report_id"] != second["report_id"]


def test_prediction_repeatability():

    first = predict_demo_patient()

    second = predict_demo_patient()

    assert first["prediction"] == second["prediction"]


def test_research_safety_information(demo_report):

    assert demo_report["model"]["clinical_use"] is False

    assert (
        demo_report["prediction"]["scores_calibrated"]
        is False
    )

    assert "research prototype" in (
        demo_report["disclaimer"].lower()
    )

    assert "Stage IV" in " ".join(
        demo_report["limitations"]
    )
