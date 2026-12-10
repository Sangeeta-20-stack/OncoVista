
import csv
import io

import numpy as np
import pytest

from backend.preprocessing import (
    InputValidationError,
    get_expected_feature_names,
    get_selected_feature_names,
)

from backend.csv_processor import (
    MAX_CSV_FILE_SIZE_BYTES,
    verify_csv_configuration,
    validate_csv_file,
    validate_csv_header,
    read_csv_patient,
    process_csv_patient,
    generate_synthetic_csv,
)


# ==================================================
# TEST HELPERS AND FIXTURES
# ==================================================

def make_csv(header, rows):

    buffer = io.StringIO(newline="")

    writer = csv.writer(buffer)

    writer.writerow(header)
    writer.writerows(rows)

    return buffer.getvalue().encode("utf-8")


@pytest.fixture
def feature_names():

    return list(get_expected_feature_names())


@pytest.fixture
def valid_csv(feature_names):

    return make_csv(
        feature_names,
        [[0.0] * len(feature_names)]
    )


# ==================================================
# CONFIGURATION TEST
# ==================================================

def test_csv_configuration():

    assert verify_csv_configuration()


# ==================================================
# FILE VALIDATION TESTS
# ==================================================

def test_valid_csv_file(valid_csv):

    result = validate_csv_file(
        "patient.csv",
        valid_csv
    )

    assert isinstance(result, str)


def test_invalid_extension(valid_csv):

    with pytest.raises(InputValidationError):

        validate_csv_file("patient.xlsx", valid_csv)


def test_empty_file():

    with pytest.raises(InputValidationError):

        validate_csv_file("patient.csv", b"")


def test_oversized_file():

    content = b"x" * (MAX_CSV_FILE_SIZE_BYTES + 1)

    with pytest.raises(InputValidationError):

        validate_csv_file("patient.csv", content)


def test_invalid_encoding():

    with pytest.raises(InputValidationError):

        validate_csv_file("patient.csv", b"\xff\xfe")


def test_binary_content():

    with pytest.raises(InputValidationError):

        validate_csv_file("patient.csv", b"abc\x00def")


# ==================================================
# HEADER VALIDATION TESTS
# ==================================================

def test_valid_header(feature_names):

    assert validate_csv_header(feature_names)


def test_duplicate_header(feature_names):

    feature_names[1] = feature_names[0]

    with pytest.raises(InputValidationError):

        validate_csv_header(feature_names)


def test_missing_column(feature_names):

    with pytest.raises(InputValidationError):

        validate_csv_header(feature_names[:-1])


def test_unexpected_column(feature_names):

    feature_names.append("UNKNOWN_FEATURE")

    with pytest.raises(InputValidationError):

        validate_csv_header(feature_names)


# ==================================================
# CSV EXTRACTION TESTS
# ==================================================

def test_valid_csv_extraction(valid_csv):

    data = read_csv_patient(
        "patient.csv",
        valid_csv
    )

    assert data.shape == (1, 34580)

    assert np.isfinite(data.to_numpy()).all()


def test_reordered_columns(feature_names):

    values = np.arange(
        len(feature_names),
        dtype=np.float64
    )

    content = make_csv(
        feature_names[::-1],
        [values[::-1]]
    )

    result = read_csv_patient(
        "patient.csv",
        content
    )

    assert list(result.columns) == feature_names

    np.testing.assert_array_equal(
        result.to_numpy()[0],
        values
    )


def test_missing_patient_row(feature_names):

    content = make_csv(feature_names, [])

    with pytest.raises(InputValidationError):

        read_csv_patient("patient.csv", content)


def test_multiple_patient_rows(feature_names):

    row = [0.0] * len(feature_names)

    content = make_csv(
        feature_names,
        [row, row]
    )

    with pytest.raises(InputValidationError):

        read_csv_patient("patient.csv", content)


def test_incorrect_row_width(feature_names):

    content = make_csv(
        feature_names,
        [[0.0] * (len(feature_names) - 1)]
    )

    with pytest.raises(InputValidationError):

        read_csv_patient("patient.csv", content)


def test_non_numeric_value(feature_names):

    row = [0.0] * len(feature_names)

    row[0] = "invalid"

    content = make_csv(feature_names, [row])

    with pytest.raises(InputValidationError):

        read_csv_patient("patient.csv", content)


def test_infinite_value(feature_names):

    row = [0.0] * len(feature_names)

    row[0] = "inf"

    content = make_csv(feature_names, [row])

    with pytest.raises(InputValidationError):

        read_csv_patient("patient.csv", content)


def test_missing_value_extraction(feature_names):

    row = [0.0] * len(feature_names)

    row[0] = ""

    content = make_csv(feature_names, [row])

    result = read_csv_patient(
        "patient.csv",
        content
    )

    assert np.isnan(result.iloc[0, 0])


def test_utf8_bom(valid_csv):

    content = b"\xef\xbb\xbf" + valid_csv

    result = read_csv_patient(
        "patient.csv",
        content
    )

    assert result.shape == (1, 34580)


def test_malformed_csv(feature_names):

    content = make_csv(feature_names, [])

    content += b'"unterminated'

    with pytest.raises(InputValidationError):

        read_csv_patient("patient.csv", content)


# ==================================================
# COMPLETE CSV PROCESSING TESTS
# ==================================================

def test_complete_csv_processing(valid_csv):

    features, report = process_csv_patient(
        "patient.csv",
        valid_csv
    )

    assert report["csv_processing_successful"]

    assert report["original_features"] == 34580

    assert report["processed_features"] == 250

    assert features["rna"].shape == (100,)
    assert features["mut"].shape == (50,)
    assert features["mirna"].shape == (50,)
    assert features["protein"].shape == (50,)

    assert all(
        np.isfinite(values).all()
        for values in features.values()
    )


def test_excessive_selected_missing_values(feature_names):

    selected = get_selected_feature_names()

    row = [0.0] * len(feature_names)

    positions = {
        name: index
        for index, name in enumerate(feature_names)
    }

    for name in selected["protein"][:3]:

        row[positions[name]] = ""

    content = make_csv(feature_names, [row])

    with pytest.raises(InputValidationError):

        process_csv_patient("patient.csv", content)


def test_synthetic_csv_generation(tmp_path):

    output_path = tmp_path / "synthetic_patient.csv"

    result = generate_synthetic_csv(output_path)

    assert result.exists()

    data = read_csv_patient(
        result.name,
        result.read_bytes()
    )

    assert data.shape == (1, 34580)

    assert np.all(data.to_numpy() == 0)
