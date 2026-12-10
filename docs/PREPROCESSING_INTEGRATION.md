# OncoVista — Preprocessing and Prediction Integration

## Implementation Status

The molecular preprocessing and prediction service have been successfully implemented and tested.

## Supported Input Methods

- Raw molecular CSV containing 34,580 features.
- Preprocessed JSON containing 250 features.
- Synthetic demonstration patient.

## Molecular Feature Distribution

| Modality | Original Features | Selected Features |
| -------- | ----------------: | ----------------: |
| RNA      |            19,485 |               100 |
| Mutation |            13,319 |                50 |
| miRNA    |             1,553 |                50 |
| Protein  |               223 |                50 |
| Total    |            34,580 |               250 |

## Preprocessing Pipeline

- Median imputation
- Variance threshold filtering
- SelectKBest feature selection
- StandardScaler transformation
- Modality separation

The original fitted research preprocessing objects are reused without retraining.

## Input Validation

- Exactly one patient per request
- Molecular feature name verification
- Duplicate column detection
- Numerical value validation
- Missing value validation
- Provisional 5% missing-value limits
- CSV file size limit of 10 MiB
- UTF-8 encoding support

## Prediction Service

The unified prediction service supports CSV, preprocessed JSON and synthetic demonstration inputs.

Structured reports contain predicted stage, stage scores, molecular summaries, report identifiers, timestamps and research limitations.

## Automated Testing

| Test Module             | Passed |
| ----------------------- | -----: |
| Model architecture      |      1 |
| Model loader            |      8 |
| Prediction engine       |     12 |
| Colab comparison        |      3 |
| Input validation        |     26 |
| Molecular preprocessing |     12 |
| CSV processing          |     24 |
| Prediction service      |     16 |
| Total                   |    102 |

Complete regression test result: 102 passed, 179 warnings, zero failures.

## Synthetic Prediction Results

| Stage     | Preprocessed Demo Score | Raw CSV Score |
| --------- | ----------------------: | ------------: |
| Stage I   |                  20.86% |        12.15% |
| Stage II  |                  48.57% |        65.39% |
| Stage III |                  30.57% |        22.46% |

Both synthetic inputs produced Stage II predictions.

## Pending Research Verification

Step 5.10: Real-patient preprocessing equivalence verification is deferred because the original merged multi-omics dataset is not currently available in the local project.

Synthetic preprocessing equivalence and saved reference graph comparisons have passed.

Real-patient preprocessing verification must be completed when the original dataset and patient split information become available.

## Model Limitations

- Held-out batch test accuracy: 46.15%.
- Held-out batch macro F1-score: 28.91%.
- Held-out batch Stage I recall: 0%.
- Stage IV is unsupported.
- Model scores are not calibrated clinical probabilities.
- External clinical validation has not been performed.
- Missing-value thresholds are engineering restrictions, not clinically validated thresholds.

## Data Protection

Research datasets, trained model weights, reference graphs, preprocessing objects and molecular sample files are excluded from Git tracking.

## Disclaimer

OncoVista is a research and educational prototype. It must not be used for clinical diagnosis, cancer staging, treatment selection or medical decisions.
