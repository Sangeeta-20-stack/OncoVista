
import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd

from backend.preprocessing import (
    TOTAL_RAW_FEATURES,
    MAX_PATIENTS_PER_REQUEST,
    InputValidationError,
    get_expected_feature_names,
    preprocess_patient,
)


# ==================================================
# CSV PROCESSING CONFIGURATION
# ==================================================

ALLOWED_FILE_EXTENSION = ".csv"
MAX_CSV_FILE_SIZE_MB = 10
MAX_CSV_FILE_SIZE_BYTES = MAX_CSV_FILE_SIZE_MB * 1024 * 1024

CSV_ENCODING = "utf-8-sig"
CSV_DELIMITER = ","

EXPECTED_CSV_COLUMNS = TOTAL_RAW_FEATURES
EXPECTED_CSV_ROWS = MAX_PATIENTS_PER_REQUEST


# ==================================================
# CONFIGURATION VERIFICATION
# ==================================================

def verify_csv_configuration():

    expected_names = get_expected_feature_names()

    if len(expected_names) != EXPECTED_CSV_COLUMNS:
        raise RuntimeError("Incorrect CSV column configuration")

    if EXPECTED_CSV_ROWS != 1:
        raise RuntimeError("Incorrect CSV patient count")

    if MAX_CSV_FILE_SIZE_BYTES <= 0:
        raise RuntimeError("Invalid CSV size limit")

    return True


# ==================================================
# CSV FILE VALIDATION
# ==================================================

def validate_csv_file(filename, content):

    if not isinstance(filename, str) or not filename.strip():
        raise InputValidationError("CSV filename is required")

    if Path(filename).suffix.lower() != ALLOWED_FILE_EXTENSION:
        raise InputValidationError("Only CSV files are supported")

    if not isinstance(content, bytes):
        raise InputValidationError("Invalid CSV file content")

    if not content:
        raise InputValidationError("CSV file is empty")

    if len(content) > MAX_CSV_FILE_SIZE_BYTES:
        raise InputValidationError(
            f"CSV file exceeds {MAX_CSV_FILE_SIZE_MB} MB limit"
        )

    try:
        decoded_content = content.decode(CSV_ENCODING)

    except UnicodeDecodeError as error:
        raise InputValidationError(
            "CSV must use UTF-8 encoding"
        ) from error

    if not decoded_content.strip():
        raise InputValidationError("CSV file contains no data")

    if "\x00" in decoded_content:
        raise InputValidationError("Invalid binary content in CSV")

    return decoded_content


# ==================================================
# CSV HEADER VALIDATION
# ==================================================

def validate_csv_header(header):

    if not header:
        raise InputValidationError("CSV header is missing")

    if len(header) != len(set(header)):
        raise InputValidationError(
            "Duplicate molecular feature names detected"
        )

    expected_names = get_expected_feature_names()

    expected_set = set(expected_names)
    received_set = set(header)

    missing = expected_set - received_set
    unexpected = received_set - expected_set

    if missing or unexpected:
        raise InputValidationError(
            f"Invalid CSV columns. "
            f"Missing: {len(missing)}, "
            f"Unexpected: {len(unexpected)}"
        )

    if len(header) != EXPECTED_CSV_COLUMNS:
        raise InputValidationError(
            f"CSV must contain exactly "
            f"{EXPECTED_CSV_COLUMNS} columns"
        )

    return True


# ==================================================
# NUMERICAL VALUE EXTRACTION
# ==================================================

def extract_numerical_values(row):

    values = []

    for index, value in enumerate(row):

        value = value.strip()

        # Explicitly permitted missing-value representations
        if value == "" or value.lower() == "nan":
            values.append(np.nan)
            continue

        try:
            number = float(value)

        except (ValueError, OverflowError) as error:
            raise InputValidationError(
                f"Non-numeric value in CSV column {index + 1}"
            ) from error

        if not np.isfinite(number):
            raise InputValidationError(
                f"Invalid numerical value in CSV column {index + 1}"
            )

        values.append(number)

    return np.asarray(values, dtype=np.float64)


# ==================================================
# CSV DATA EXTRACTION
# ==================================================

def read_csv_patient(filename, content):

    decoded_content = validate_csv_file(
        filename,
        content
    )

    try:

        reader = csv.reader(
            io.StringIO(decoded_content, newline=""),
            delimiter=CSV_DELIMITER,
            strict=True
        )

        header = next(reader, None)

        validate_csv_header(header)

        patient_row = next(reader, None)

        if patient_row is None or not patient_row:
            raise InputValidationError(
                "CSV must contain one patient data row"
            )

        if len(patient_row) != len(header):
            raise InputValidationError(
                "Patient row does not match CSV header width"
            )

        # Reject additional nonempty rows
        for extra_row in reader:

            if extra_row:
                raise InputValidationError(
                    "Only one patient per CSV file is supported"
                )

    except csv.Error as error:
        raise InputValidationError(
            "Malformed CSV file"
        ) from error

    values = extract_numerical_values(patient_row)

    data = pd.DataFrame(
        values.reshape(1, -1),
        columns=header
    )

    # Restore original research feature ordering
    data = data.loc[
        :, list(get_expected_feature_names())
    ].copy()

    return data


# ==================================================
# CSV PREPROCESSING INTEGRATION
# ==================================================

def process_csv_patient(filename, content):

    raw_data = read_csv_patient(
        filename,
        content
    )

    patient_features, preprocessing_report = (
        preprocess_patient(raw_data)
    )

    csv_report = {
        "csv_processing_successful": True,
        "filename": filename,
        "file_size_bytes": len(content),
        "patient_count": len(raw_data),
        "original_features": raw_data.shape[1],
        "processed_features": sum(
            int(values.size)
            for values in patient_features.values()
        ),
        "preprocessing_report": preprocessing_report,
    }

    return patient_features, csv_report


# ==================================================
# SYNTHETIC CSV GENERATION
# ==================================================

def generate_synthetic_csv(output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    feature_names = get_expected_feature_names()

    data = pd.DataFrame(
        np.zeros((1, len(feature_names))),
        columns=feature_names
    )

    data.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    return output_path


# ==================================================
# MODULE EXECUTION
# ==================================================

if __name__ == "__main__":

    print("ONCOVISTA CSV PROCESSOR")
    print("-" * 45)

    print("Configuration valid:", verify_csv_configuration())
    print("Allowed extension:", ALLOWED_FILE_EXTENSION)
    print("Maximum file size:", MAX_CSV_FILE_SIZE_MB, "MB")
    print("Expected columns:", EXPECTED_CSV_COLUMNS)
    print("Expected patient rows:", EXPECTED_CSV_ROWS)

    print("CSV processor configuration successful")
