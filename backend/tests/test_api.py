
import csv
import io
import math
from uuid import UUID
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.preprocessing import get_expected_feature_names
from backend.csv_processor import MAX_CSV_FILE_SIZE_BYTES


# =========================================================
# 1. TEST CONFIGURATION
# =========================================================

EXPECTED_DEMO_SCORES = {
    "Stage I": 0.20862458646297455,
    "Stage II": 0.48570486903190613,
    "Stage III": 0.30567049980163574,
}

EXPECTED_CSV_SCORES = {
    "Stage I": 0.12151607125997543,
    "Stage II": 0.653858482837677,
    "Stage III": 0.2246253788471222,
}

EXPECTED_MODALITIES = {
    "rna": 100,
    "mut": 50,
    "mirna": 50,
    "protein": 50,
}

SUPPORTED_STAGES = [
    "Stage I",
    "Stage II",
    "Stage III",
]


# =========================================================
# 2. TEST FIXTURES
# =========================================================

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_json():
    return {
        modality: [0.0] * count
        for modality, count in EXPECTED_MODALITIES.items()
    }


@pytest.fixture(scope="module")
def valid_csv():
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)

    feature_names = get_expected_feature_names()

    writer.writerow(feature_names)
    writer.writerow([0.0] * len(feature_names))

    return buffer.getvalue().encode("utf-8")


# =========================================================
# 3. SHARED ASSERTION FUNCTIONS
# =========================================================

def assert_error_response(response, expected_status):
    assert response.status_code == expected_status

    body = response.json()

    assert body["status"] == "error"
    assert isinstance(body["message"], str)
    assert len(body["message"]) > 0


def assert_prediction_report(report, expected_input_type):
    assert report["application"] == "OncoVista"
    assert report["status"] == "success"
    assert report["report_type"] == "Research Prediction Report"
    assert report["input_type"] == expected_input_type

    UUID(report["report_id"])

    generated_at = datetime.fromisoformat(
        report["generated_at"]
    )

    assert generated_at.tzinfo is not None

    assert report["model"]["name"] == "MultiViewGCN"
    assert report["model"]["clinical_use"] is False

    assert (
        report["model"]["supported_stages"]
        == SUPPORTED_STAGES
    )

    prediction = report["prediction"]
    scores = prediction["stage_scores"]

    assert set(scores) == set(SUPPORTED_STAGES)

    for score in scores.values():
        assert math.isfinite(score)
        assert 0.0 <= score <= 1.0

    assert sum(scores.values()) == pytest.approx(
        1.0, abs=1e-6
    )

    assert prediction["score_sum"] == pytest.approx(
        sum(scores.values()), abs=1e-6
    )

    assert prediction["maximum_score"] == pytest.approx(
        max(scores.values()), abs=1e-6
    )

    assert prediction["predicted_stage"] == max(
        scores, key=scores.get
    )

    assert prediction["predicted_class"] == (
        SUPPORTED_STAGES.index(
            prediction["predicted_stage"]
        )
    )

    assert prediction["scores_calibrated"] is False

    molecular_summary = report["molecular_summary"]

    assert molecular_summary["total_features"] == 250

    for modality, count in EXPECTED_MODALITIES.items():
        summary = molecular_summary["modalities"][modality]

        assert summary["feature_count"] == count
        assert summary["all_values_finite"] is True

    assert len(report["limitations"]) > 0
    assert "research prototype" in report["disclaimer"]
    assert "not be used" in report["disclaimer"]


def assert_expected_scores(report, expected_scores):
    actual_scores = report["prediction"]["stage_scores"]

    for stage, expected in expected_scores.items():
        assert actual_scores[stage] == pytest.approx(
            expected, abs=1e-6
        )


# =========================================================
# 4. APPLICATION ENDPOINT TESTS
# =========================================================

def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200

    body = response.json()

    assert body["application"] == "OncoVista"
    assert body["api_version"] == "1.0.0"
    assert body["model"] == "MultiViewGCN"
    assert body["status"] == "running"
    assert body["documentation"] == "/docs"
    assert body["clinical_use"] is False


def test_health_endpoint(client):
    response = client.get("/api/health")

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == "healthy"
    assert body["application"] == "OncoVista"
    assert body["model_loaded"] is True
    assert body["preprocessing_loaded"] is True
    assert body["reference_graphs_loaded"] is True
    assert body["device"] == "cpu"


def test_swagger_documentation(client):
    response = client.get("/docs")

    assert response.status_code == 200
    assert "Swagger UI" in response.text


def test_redoc_documentation(client):
    response = client.get("/redoc")

    assert response.status_code == 200


def test_openapi_schema(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert schema["info"]["title"] == "OncoVista API"
    assert schema["info"]["version"] == "1.0.0"

    expected_paths = {
        "/",
        "/api/health",
        "/api/model/info",
        "/api/input/schema",
        "/api/templates/csv",
        "/api/templates/json",
        "/api/predict/csv",
        "/api/predict/json",
        "/api/predict/demo",
    }

    assert expected_paths.issubset(schema["paths"])


# =========================================================
# 5. MODEL INFORMATION TESTS
# =========================================================

def test_model_information(client):
    response = client.get("/api/model/info")

    assert response.status_code == 200

    body = response.json()

    assert body["total_parameters"] == 12419
    assert body["trainable_parameters"] == 0
    assert body["evaluation_mode"] is True
    assert body["weights_loaded"] is True
    assert body["reference_patients"] == 291
    assert body["clinical_use"] is False

    assert body["supported_stages"] == SUPPORTED_STAGES


def test_model_research_metrics(client):
    response = client.get("/api/model/info")

    assert response.status_code == 200

    metrics = response.json()["research_evaluation"]

    assert metrics["test_patients"] == 91
    assert metrics["accuracy"] == pytest.approx(0.4615)
    assert metrics["balanced_accuracy"] == pytest.approx(
        0.2952
    )
    assert metrics["macro_f1"] == pytest.approx(0.2891)
    assert metrics["stage_i_recall"] == 0.0


# =========================================================
# 6. INPUT SCHEMA TESTS
# =========================================================

def test_input_schema(client):
    response = client.get("/api/input/schema")

    assert response.status_code == 200

    body = response.json()

    assert body["patients_per_request"] == 1

    assert set(body["supported_inputs"]) == {
        "raw_csv",
        "preprocessed_json",
        "synthetic_demo",
    }

    assert body["raw_csv"]["total_features"] == 34580

    assert body["preprocessed_json"]["total_features"] == 250

    assert body["raw_csv"]["exact_feature_names_required"] is True

    assert body["preprocessed_json"]["missing_values_allowed"] is False

    assert body["clinical_use"] is False


def test_raw_modality_dimensions(client):
    response = client.get("/api/input/schema")

    assert response.status_code == 200

    dimensions = response.json()["raw_csv"]["modality_features"]

    assert dimensions == {
        "rna": 19485,
        "mut": 13319,
        "mirna": 1553,
        "protein": 223,
    }


def test_processed_modality_dimensions(client):
    response = client.get("/api/input/schema")

    assert response.status_code == 200

    dimensions = response.json()[
        "preprocessed_json"
    ]["modality_features"]

    assert dimensions == EXPECTED_MODALITIES


# =========================================================
# 7. TEMPLATE DOWNLOAD TESTS
# =========================================================

def test_csv_template_download(client):
    response = client.get("/api/templates/csv")

    assert response.status_code == 200

    assert "text/csv" in response.headers["content-type"]

    assert "attachment" in response.headers[
        "content-disposition"
    ]

    rows = list(csv.reader(io.StringIO(response.text)))

    assert len(rows) == 1
    assert len(rows[0]) == 34580
    assert len(set(rows[0])) == 34580

    assert tuple(rows[0]) == tuple(
        get_expected_feature_names()
    )


def test_json_template_download(client):
    response = client.get("/api/templates/json")

    assert response.status_code == 200

    assert "application/json" in response.headers[
        "content-type"
    ]

    assert "attachment" in response.headers[
        "content-disposition"
    ]

    template = response.json()

    assert set(template) == set(EXPECTED_MODALITIES)

    for modality, count in EXPECTED_MODALITIES.items():
        assert len(template[modality]) == count
        assert all(
            value is None
            for value in template[modality]
        )


# =========================================================
# 8. DEMO PREDICTION TESTS
# =========================================================

def test_demo_prediction(client):
    response = client.post("/api/predict/demo")

    assert response.status_code == 200

    report = response.json()

    assert_prediction_report(report, "synthetic_demo")

    assert report["synthetic_demo"] is True

    assert report["prediction"]["predicted_stage"] == "Stage II"

    assert_expected_scores(report, EXPECTED_DEMO_SCORES)


def test_demo_prediction_repeatability(client):
    first = client.post("/api/predict/demo")
    second = client.post("/api/predict/demo")

    assert first.status_code == 200
    assert second.status_code == 200

    first_report = first.json()
    second_report = second.json()

    assert (
        first_report["prediction"]
        == second_report["prediction"]
    )

    assert (
        first_report["report_id"]
        != second_report["report_id"]
    )


# =========================================================
# 9. VALID JSON PREDICTION TESTS
# =========================================================

def test_valid_json_prediction(client, valid_json):
    response = client.post(
        "/api/predict/json",
        json=valid_json,
    )

    assert response.status_code == 200

    report = response.json()

    assert_prediction_report(report, "preprocessed_json")

    assert report["synthetic_demo"] is False

    assert_expected_scores(report, EXPECTED_DEMO_SCORES)


def test_json_integer_values(client, valid_json):
    integer_input = {
        modality: [0] * count
        for modality, count in EXPECTED_MODALITIES.items()
    }

    response = client.post(
        "/api/predict/json",
        json=integer_input,
    )

    assert response.status_code == 200

    assert_expected_scores(
        response.json(),
        EXPECTED_DEMO_SCORES,
    )


def test_json_demo_consistency(client, valid_json):
    json_response = client.post(
        "/api/predict/json",
        json=valid_json,
    )

    demo_response = client.post("/api/predict/demo")

    assert json_response.status_code == 200
    assert demo_response.status_code == 200

    assert (
        json_response.json()["prediction"]
        == demo_response.json()["prediction"]
    )


# =========================================================
# 10. INVALID JSON INPUT TESTS
# =========================================================

@pytest.mark.parametrize(
    "modality",
    ["rna", "mut", "mirna", "protein"],
)
def test_json_missing_modality(
    client, valid_json, modality
):
    del valid_json[modality]

    response = client.post(
        "/api/predict/json",
        json=valid_json,
    )

    assert_error_response(response, 422)


@pytest.mark.parametrize(
    "modality",
    ["rna", "mut", "mirna", "protein"],
)
def test_json_incorrect_dimensions(
    client, valid_json, modality
):
    valid_json[modality].pop()

    response = client.post(
        "/api/predict/json",
        json=valid_json,
    )

    assert_error_response(response, 422)


def test_json_extra_feature(client, valid_json):
    valid_json["rna"].append(0.0)

    response = client.post(
        "/api/predict/json",
        json=valid_json,
    )

    assert_error_response(response, 422)


def test_json_extra_modality(client, valid_json):
    valid_json["unknown_modality"] = [0.0]

    response = client.post(
        "/api/predict/json",
        json=valid_json,
    )

    assert_error_response(response, 422)


@pytest.mark.parametrize(
    "invalid_value",
    [None, True, False, "invalid", "1.0", {}, []],
)
def test_json_invalid_feature_value(
    client, valid_json, invalid_value
):
    valid_json["rna"][0] = invalid_value

    response = client.post(
        "/api/predict/json",
        json=valid_json,
    )

    assert_error_response(response, 422)


def test_json_empty_object(client):
    response = client.post(
        "/api/predict/json",
        json={},
    )

    assert_error_response(response, 422)


def test_json_missing_body(client):
    response = client.post("/api/predict/json")

    assert_error_response(response, 422)


def test_json_malformed_body(client):
    response = client.post(
        "/api/predict/json",
        content="{invalid json",
        headers={"Content-Type": "application/json"},
    )

    assert_error_response(response, 422)


def test_json_error_does_not_echo_input(client, valid_json):
    sensitive_marker = "PRIVATE_TEST_MARKER_12345"

    valid_json["rna"][0] = sensitive_marker

    response = client.post(
        "/api/predict/json",
        json=valid_json,
    )

    assert_error_response(response, 422)

    assert sensitive_marker not in response.text


# =========================================================
# 11. VALID CSV PREDICTION TESTS
# =========================================================

def test_valid_csv_prediction(client, valid_csv):
    response = client.post(
        "/api/predict/csv",
        files={
            "file": (
                "synthetic_patient.csv",
                valid_csv,
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    report = response.json()

    assert_prediction_report(report, "raw_csv")

    assert report["prediction"]["predicted_stage"] == "Stage II"

    assert_expected_scores(report, EXPECTED_CSV_SCORES)

    processing = report["processing_report"]

    assert processing["csv_processing_successful"] is True
    assert processing["patient_count"] == 1
    assert processing["original_features"] == 34580
    assert processing["processed_features"] == 250

    assert processing["preprocessing_report"][
        "preprocessing_successful"
    ] is True


def test_csv_filename_not_exposed(client, valid_csv):
    filename = "private_test_filename.csv"

    response = client.post(
        "/api/predict/csv",
        files={
            "file": (
                filename,
                valid_csv,
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    assert filename not in response.text


# =========================================================
# 12. INVALID CSV INPUT TESTS
# =========================================================

def test_csv_invalid_extension(client):
    response = client.post(
        "/api/predict/csv",
        files={
            "file": (
                "invalid.txt",
                b"feature,value\nx,1",
                "text/plain",
            )
        },
    )

    assert_error_response(response, 422)


def test_csv_empty_file(client):
    response = client.post(
        "/api/predict/csv",
        files={
            "file": (
                "empty.csv",
                b"",
                "text/csv",
            )
        },
    )

    assert_error_response(response, 422)


def test_csv_incorrect_features(client):
    response = client.post(
        "/api/predict/csv",
        files={
            "file": (
                "incorrect.csv",
                b"feature1,feature2\n1,2",
                "text/csv",
            )
        },
    )

    assert_error_response(response, 422)


def test_csv_invalid_encoding(client):
    response = client.post(
        "/api/predict/csv",
        files={
            "file": (
                "invalid_encoding.csv",
                b"\xff\xfe\xff",
                "text/csv",
            )
        },
    )

    assert_error_response(response, 422)


def test_csv_missing_file(client):
    response = client.post("/api/predict/csv")

    assert_error_response(response, 422)


def test_csv_header_only(client):
    header = get_expected_feature_names()

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(header)

    response = client.post(
        "/api/predict/csv",
        files={
            "file": (
                "header_only.csv",
                buffer.getvalue().encode("utf-8"),
                "text/csv",
            )
        },
    )

    assert_error_response(response, 422)


def test_csv_multiple_patients(client):
    header = get_expected_feature_names()

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)

    writer.writerow(header)
    writer.writerow([0.0] * len(header))
    writer.writerow([0.0] * len(header))

    response = client.post(
        "/api/predict/csv",
        files={
            "file": (
                "multiple_patients.csv",
                buffer.getvalue().encode("utf-8"),
                "text/csv",
            )
        },
    )

    assert_error_response(response, 422)


def test_csv_file_size_limit(client):
    oversized_content = b"x" * (
        MAX_CSV_FILE_SIZE_BYTES + 1
    )

    response = client.post(
        "/api/predict/csv",
        files={
            "file": (
                "oversized.csv",
                oversized_content,
                "text/csv",
            )
        },
    )

    assert_error_response(response, 413)


# =========================================================
# 13. FRONTEND COMMUNICATION AND CORS TESTS
# =========================================================

@pytest.mark.parametrize(
    "origin",
    [
        "http://localhost:4200",
        "http://localhost:5173",
        "http://localhost:3000",
    ],
)
def test_allowed_frontend_origins(client, origin):
    response = client.get(
        "/api/health",
        headers={"Origin": origin},
    )

    assert response.status_code == 200

    assert response.headers[
        "access-control-allow-origin"
    ] == origin


def test_cors_preflight(client):
    response = client.options(
        "/api/predict/json",
        headers={
            "Origin": "http://localhost:4200",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200

    assert response.headers[
        "access-control-allow-origin"
    ] == "http://localhost:4200"

    assert "POST" in response.headers[
        "access-control-allow-methods"
    ]


def test_disallowed_origin(client):
    response = client.get(
        "/api/health",
        headers={
            "Origin": "https://untrusted-example.invalid"
        },
    )

    assert "access-control-allow-origin" not in response.headers


# =========================================================
# 14. HTTP RESPONSE AND ERROR HANDLING TESTS
# =========================================================

def test_response_cache_control(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"


def test_prediction_cache_control(client):
    response = client.post("/api/predict/demo")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"


def test_prediction_content_type(client):
    response = client.post("/api/predict/demo")

    assert response.status_code == 200

    assert "application/json" in response.headers[
        "content-type"
    ]


def test_unknown_endpoint(client):
    response = client.get("/api/unknown")

    assert_error_response(response, 404)


def test_incorrect_http_method(client):
    response = client.get("/api/predict/demo")

    assert_error_response(response, 405)
