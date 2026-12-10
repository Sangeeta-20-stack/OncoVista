
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
)


# ==================================================
# PREPROCESSED MOLECULAR INPUT SCHEMA
# ==================================================

class MolecularInput(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    rna: list[StrictFloat | StrictInt] = Field(
        min_length=100,
        max_length=100,
        description="100 preprocessed RNA features"
    )

    mut: list[StrictFloat | StrictInt] = Field(
        min_length=50,
        max_length=50,
        description="50 preprocessed mutation features"
    )

    mirna: list[StrictFloat | StrictInt] = Field(
        min_length=50,
        max_length=50,
        description="50 preprocessed miRNA features"
    )

    protein: list[StrictFloat | StrictInt] = Field(
        min_length=50,
        max_length=50,
        description="50 preprocessed protein features"
    )


# ==================================================
# PREDICTION RESULT SCHEMA
# ==================================================

class PredictionResult(BaseModel):

    predicted_class: int = Field(ge=0, le=2)

    predicted_stage: Literal[
        "Stage I",
        "Stage II",
        "Stage III"
    ]

    stage_scores: dict[str, float]

    maximum_score: float = Field(ge=0, le=1)

    score_sum: float

    scores_calibrated: Literal[False]


# ==================================================
# MOLECULAR SUMMARY SCHEMA
# ==================================================

class ModalitySummary(BaseModel):

    feature_count: int

    all_values_finite: bool


class MolecularSummary(BaseModel):

    total_features: int

    modalities: dict[str, ModalitySummary]


# ==================================================
# MODEL INFORMATION SCHEMA
# ==================================================

class ModelSummary(BaseModel):

    name: str

    version: str

    supported_stages: list[str]

    clinical_use: Literal[False]


# ==================================================
# COMPLETE PREDICTION REPORT SCHEMA
# ==================================================

class PredictionReport(BaseModel):

    report_id: str

    generated_at: str

    application: str

    report_type: str

    status: Literal["success"]

    input_type: Literal[
        "raw_csv",
        "preprocessed_json",
        "synthetic_demo"
    ]

    synthetic_demo: bool

    model: ModelSummary

    prediction: PredictionResult

    molecular_summary: MolecularSummary

    processing_report: dict[str, Any] | None = None

    limitations: list[str]

    disclaimer: str


# ==================================================
# HEALTH RESPONSE SCHEMA
# ==================================================

class HealthResponse(BaseModel):

    status: str

    application: str

    model_loaded: bool

    preprocessing_loaded: bool

    reference_graphs_loaded: bool

    device: str


# ==================================================
# ERROR RESPONSE SCHEMA
# ==================================================

class ErrorResponse(BaseModel):

    status: Literal["error"] = "error"

    message: str
