
import csv
import io
import json
import logging

from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    File,
    Request,
    UploadFile,
)

from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from backend.schemas import (
    MolecularInput,
    PredictionReport,
    HealthResponse,
)

from backend.model_loader import (
    load_model,
    get_model_info,
)

from backend.graph_loader import (
    load_reference_graphs,
    load_reference_features,
    verify_reference_consistency,
)

from backend.preprocessing import (
    MODALITIES,
    RAW_FEATURE_COUNTS,
    PROCESSED_FEATURE_COUNTS,
    TOTAL_RAW_FEATURES,
    TOTAL_PROCESSED_FEATURES,
    MAX_MISSING_FRACTION,
    MAX_SELECTED_MISSING_FRACTION,
    InputValidationError,
    load_preprocessor,
    load_label_encoder,
    get_expected_feature_names,
)

from backend.csv_processor import (
    MAX_CSV_FILE_SIZE_MB,
    MAX_CSV_FILE_SIZE_BYTES,
)

from backend.prediction_service import (
    APPLICATION_NAME,
    MODEL_NAME,
    MODEL_VERSION,
    SUPPORTED_STAGES,
    MODEL_LIMITATIONS,
    RESEARCH_DISCLAIMER,
    predict_from_csv,
    predict_from_preprocessed,
    predict_demo_patient,
)


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

API_VERSION = "1.0.0"

API_PREFIX = "/api"

ALLOWED_ORIGINS = [
    "http://localhost:4200",
    "http://127.0.0.1:4200",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

logger = logging.getLogger("oncovista")


# ==================================================
# STARTUP AND SHUTDOWN
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\n" + "=" * 55)
    print("ONCOVISTA BACKEND STARTING")
    print("=" * 55)

    app.state.ready = False

    # Load frozen trained model
    load_model()
    print("[OK] Trained GNN model loaded")

    # Load reference patient resources
    load_reference_graphs()
    load_reference_features()
    verify_reference_consistency()

    print("[OK] Reference patient graphs loaded")

    # Load original fitted preprocessing objects
    load_preprocessor()
    load_label_encoder()

    print("[OK] Molecular preprocessing objects loaded")

    # Verify inference before accepting requests
    demo_report = predict_demo_patient()

    print(
        "[OK] Startup inference:",
        demo_report["prediction"]["predicted_stage"]
    )

    app.state.ready = True

    print("[OK] Backend ready")
    print("=" * 55 + "\n")

    try:
        yield

    finally:
        app.state.ready = False
        print("OncoVista backend shutting down")


# ==================================================
# FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="OncoVista API",
    description=(
        "Research prototype for breast cancer stage "
        "prediction using integrated multi-omics data "
        "and graph neural networks. "
        "Not intended for clinical use."
    ),
    version=API_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


# ==================================================
# CORS CONFIGURATION
# ==================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Accept"],
)


# ==================================================
# RESPONSE PRIVACY
# ==================================================

@app.middleware("http")
async def disable_response_caching(
    request: Request,
    call_next
):

    response = await call_next(request)

    response.headers["Cache-Control"] = "no-store"

    return response


# ==================================================
# ERROR HANDLING
# ==================================================

@app.exception_handler(InputValidationError)
async def input_validation_handler(
    request: Request,
    exc: InputValidationError
):

    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "message": str(exc),
        }
    )


@app.exception_handler(RequestValidationError)
async def request_validation_handler(
    request: Request,
    exc: RequestValidationError
):

    # Do not expose submitted molecular values
    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "message": (
                "Invalid request. Check the required "
                "molecular input format and dimensions."
            ),
        }
    )


@app.exception_handler(HTTPException)
async def http_error_handler(
    request: Request,
    exc: HTTPException
):

    message = (
        exc.detail
        if isinstance(exc.detail, str)
        else "Request could not be processed"
    )

    return JSONResponse(
        status_code=exc.status_code,
        headers=exc.headers,
        content={
            "status": "error",
            "message": message,
        }
    )


@app.exception_handler(Exception)
async def unexpected_error_handler(
    request: Request,
    exc: Exception
):

    # Avoid logging raw patient inputs
    logger.error(
        "Backend failure: %s",
        type(exc).__name__
    )

    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": (
                "An internal prediction service error "
                "occurred."
            ),
        }
    )


# ==================================================
# ROOT ENDPOINT
# ==================================================

@app.get("/", tags=["Application"])
def root():

    return {
        "application": APPLICATION_NAME,
        "api_version": API_VERSION,
        "model": MODEL_NAME,
        "status": "running",
        "documentation": "/docs",
        "clinical_use": False,
        "disclaimer": RESEARCH_DISCLAIMER,
    }


# ==================================================
# HEALTH ENDPOINT
# ==================================================

@app.get(
    f"{API_PREFIX}/health",
    response_model=HealthResponse,
    tags=["Application"]
)
def health(request: Request):

    ready = getattr(
        request.app.state,
        "ready",
        False
    )

    if not ready:
        raise HTTPException(
            status_code=503,
            detail="Prediction service is not ready"
        )

    return {
        "status": "healthy",
        "application": APPLICATION_NAME,
        "model_loaded": True,
        "preprocessing_loaded": True,
        "reference_graphs_loaded": True,
        "device": "cpu",
    }


# ==================================================
# MODEL INFORMATION ENDPOINT
# ==================================================

@app.get(
    f"{API_PREFIX}/model/info",
    tags=["Model"]
)
def model_information():

    information = get_model_info()

    return {
        **information,
        "model_version": MODEL_VERSION,
        "supported_stages": list(SUPPORTED_STAGES),
        "reference_patients": 291,
        "clinical_use": False,

        "research_evaluation": {
            "evaluation_type": "Held-out batch test",
            "test_patients": 91,
            "accuracy": 0.4615,
            "balanced_accuracy": 0.2952,
            "macro_f1": 0.2891,
            "stage_i_recall": 0.0,
        },

        "limitations": list(MODEL_LIMITATIONS),
        "disclaimer": RESEARCH_DISCLAIMER,
    }


# ==================================================
# INPUT REQUIREMENTS ENDPOINT
# ==================================================

@app.get(
    f"{API_PREFIX}/input/schema",
    tags=["Input"]
)
def input_schema():

    return {
        "supported_inputs": [
            "raw_csv",
            "preprocessed_json",
            "synthetic_demo",
        ],

        "patients_per_request": 1,

        "raw_csv": {
            "total_features": TOTAL_RAW_FEATURES,
            "modality_features": RAW_FEATURE_COUNTS,
            "maximum_file_size_mib": MAX_CSV_FILE_SIZE_MB,
            "encoding": "UTF-8",
            "exact_feature_names_required": True,
            "maximum_missing_fraction": (
                MAX_MISSING_FRACTION
            ),
            "maximum_selected_missing_fraction": (
                MAX_SELECTED_MISSING_FRACTION
            ),
            "template": "/api/templates/csv",
        },

        "preprocessed_json": {
            "total_features": TOTAL_PROCESSED_FEATURES,
            "modality_features": PROCESSED_FEATURE_COUNTS,
            "missing_values_allowed": False,
            "template": "/api/templates/json",
        },

        "supported_stages": list(SUPPORTED_STAGES),

        "clinical_use": False,

        "disclaimer": RESEARCH_DISCLAIMER,
    }


# ==================================================
# CSV TEMPLATE DOWNLOAD
# ==================================================

@app.get(
    f"{API_PREFIX}/templates/csv",
    tags=["Templates"]
)
def download_csv_template():

    buffer = io.StringIO(newline="")

    writer = csv.writer(buffer)

    writer.writerow(
        get_expected_feature_names()
    )

    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={
            "Content-Disposition": (
                'attachment; '
                'filename="oncovista_molecular_template.csv"'
            )
        }
    )


# ==================================================
# JSON TEMPLATE DOWNLOAD
# ==================================================

@app.get(
    f"{API_PREFIX}/templates/json",
    tags=["Templates"]
)
def download_json_template():

    template = {
        modality: [None] * PROCESSED_FEATURE_COUNTS[modality]
        for modality in MODALITIES
    }

    return Response(
        content=json.dumps(
            template,
            indent=4
        ),
        media_type="application/json",
        headers={
            "Content-Disposition": (
                'attachment; '
                'filename="oncovista_preprocessed_template.json"'
            )
        }
    )


# ==================================================
# RAW CSV PREDICTION ENDPOINT
# ==================================================

@app.post(
    f"{API_PREFIX}/predict/csv",
    response_model=PredictionReport,
    tags=["Prediction"]
)
async def csv_prediction(
    file: UploadFile = File(...)
):

    try:

        content = await file.read(
            MAX_CSV_FILE_SIZE_BYTES + 1
        )

        if len(content) > MAX_CSV_FILE_SIZE_BYTES:

            raise HTTPException(
                status_code=413,
                detail="CSV file exceeds the 10 MiB limit"
            )

        return await run_in_threadpool(
            predict_from_csv,
            file.filename,
            content
        )

    finally:
        await file.close()


# ==================================================
# PREPROCESSED JSON PREDICTION ENDPOINT
# ==================================================

@app.post(
    f"{API_PREFIX}/predict/json",
    response_model=PredictionReport,
    tags=["Prediction"]
)
def json_prediction(data: MolecularInput):

    return predict_from_preprocessed(
        data.model_dump()
    )


# ==================================================
# SYNTHETIC DEMO PREDICTION ENDPOINT
# ==================================================

@app.post(
    f"{API_PREFIX}/predict/demo",
    response_model=PredictionReport,
    tags=["Prediction"]
)
def demo_prediction():

    return predict_demo_patient()
