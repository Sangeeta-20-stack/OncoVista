# OncoVista - Trained GNN Model Integration

## 1. Project Overview

OncoVista is a research-oriented breast cancer stage
classification application using integrated multi-omics
data and Graph Neural Networks.

The application integrates the original trained research
model without retraining or modifying its learned weights.

## 2. Model Architecture

- Model: MultiViewGCN
- Graph configuration: G3
- Graph similarity: Cosine distance
- Nearest neighbors: 10
- Hidden dimension: 32
- Embedding dimension: 16
- Fusion dimension: 32
- Dropout: 0.5
- Output classes: 3
- Training seed: 42
- Best training epoch: 43
- Total parameters: 12,419
- Trainable parameters during inference: 0
- Inference device: CPU

## 3. Molecular Input Requirements

| Modality           | Selected Features |
| ------------------ | ----------------: |
| RNA expression     |               100 |
| Mutation           |                50 |
| miRNA expression   |                50 |
| Protein expression |                50 |
| Total              |               250 |

The prediction engine currently accepts preprocessed
molecular features in their original training feature order.

Raw molecular data preprocessing will be integrated
during Phase 5.

## 4. Stage Classification

| Class | Cancer Stage |
| ----- | ------------ |
| 0     | Stage I      |
| 1     | Stage II     |
| 2     | Stage III    |

Stage IV is not supported by the trained model.

## 5. Reference Graph Configuration

| Modality | Reference Nodes | Reference Edges |
| -------- | --------------: | --------------: |
| RNA      |             291 |            4664 |
| Mutation |             291 |            5362 |
| miRNA    |             291 |            4020 |
| Protein  |             291 |            4120 |

Individual patient inference adds one patient node and
ten directed edges per modality.

The original reference graphs remain unchanged.

## 6. Backend Components

- model_loader.py: Loads and freezes trained model weights.
- graph_loader.py: Loads and validates reference graphs.
- prediction.py: Performs individual patient inference.
- models/: Contains architecture and model configuration.
- resources/: Contains local research inference resources.
- preprocessing_objects/: Contains saved preprocessing objects.
- tests/: Contains automated verification tests.

## 7. Automated Testing Results

| Test Category      | Passed | Failed |
| ------------------ | -----: | -----: |
| GNN architecture   |      1 |      0 |
| Model loader       |      8 |      0 |
| Patient prediction |     12 |      0 |
| Colab comparison   |      3 |      0 |
| Total              |     24 |      0 |

Complete test suite execution time: 7.17 seconds.

All 24 automated tests passed in a single execution.

Dependency deprecation warnings were observed but did
not prevent successful execution.

## 8. Original Google Colab Evaluation

Held-out test patients: 91

- Accuracy: 46.1538%
- Balanced accuracy: 29.52%
- Macro F1-score: 28.91%
- Correct predictions: 42/91

Confusion matrix:

    [[ 0, 12,  3],
     [10, 38,  6],
     [ 3, 15,  4]]

## 9. Local Batch Inference Verification

The local Windows implementation reproduced all 91
original Colab batch predictions.

- Prediction agreement: 100%
- Probability comparison: Passed numerical tolerance
- Original model weights: Preserved
- Original model architecture: Preserved

## 10. Individual Patient Inference Evaluation

Held-out test patients: 91

- Accuracy: 45.0549%
- Balanced accuracy: 29.7980%
- Macro F1-score: 29.4616%
- Correct predictions: 41/91
- Matching batch predictions: 88/91
- Batch prediction agreement: 96.7033%
- Maximum probability difference: 0.0336148738861084

Confusion matrix:

    [[ 0, 12,  3],
     [10, 36,  8],
     [ 3, 14,  5]]

Stage-wise recall:

| Stage     | Recall |
| --------- | -----: |
| Stage I   |  0.00% |
| Stage II  | 66.67% |
| Stage III | 22.73% |

Individual inference and original batch inference
are evaluated separately.

The exact cause of the three prediction disagreements
has not been independently established.

## 11. Software Environment

- Operating system: Windows
- Python: 3.13.1
- Testing framework: pytest 9.2.0
- Deep learning framework: PyTorch
- Graph learning framework: PyTorch Geometric
- Inference device: CPU

Installed dependency versions are recorded in
backend/requirements.txt.

## 12. Data Protection

Patient-level molecular data, reference graphs,
trained model weights, evaluation arrays and saved
preprocessing objects must remain protected.

Sensitive research artifacts must not be committed
to the GitHub repository.

## 13. Research Limitations

- Limited dataset size.
- Imbalanced cancer-stage distribution.
- Stage IV classification is unsupported.
- Low held-out classification accuracy.
- Zero Stage I recall.
- Model probabilities are not clinically calibrated.
- No external clinical validation.
- Individual inference differs slightly from batch inference.
- Raw molecular preprocessing integration remains pending.

## 14. Medical Disclaimer

OncoVista is an academic research and educational
prototype.

It is not a clinically validated diagnostic system
and must not be used for medical diagnosis, cancer
staging decisions or treatment recommendations.

## 15. Integration Status

- Model architecture integration: Completed
- Trained weights verification: Completed
- Reference graph integration: Completed
- Prediction engine implementation: Completed
- Automated backend testing: Completed
- Colab batch reproduction: Completed
- Individual inference evaluation: Completed
- Raw molecular preprocessing: Pending
- FastAPI backend development: Pending
- Frontend development: Pending
- Full-stack integration: Pending
