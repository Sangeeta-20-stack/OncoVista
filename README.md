# OncoVista

## Breast Cancer Stage Prediction Using Multi-Omics Data and Graph Neural Networks

### Project Overview

OncoVista is a research-oriented full-stack machine learning application designed to predict breast cancer stages using integrated multi-omics molecular data and Graph Neural Networks (GNNs).

### Molecular Data

- RNA Gene Expression
- DNA Mutation
- MicroRNA Expression
- Reverse Phase Protein Array (RPPA)

### Prediction Classes

- Stage I
- Stage II
- Stage III

### Technology Stack

- Python
- PyTorch
- PyTorch Geometric
- FastAPI
- JavaScript-based frontend
- Git and GitHub

### Planned Features

- Molecular data upload
- Input validation and preprocessing
- Trained GNN model integration
- Breast cancer stage prediction
- Prediction probability visualization
- Interactive user interface

### Project Structure

- `backend/` — Model integration and API development
- `frontend/` — User interface
- `docs/` — Project documentation
- `sample_data/` — Local sample molecular data
- `research_outputs/` — Local research results

### Model Performance

Held-out test set results:

| Metric            |  Score |
| ----------------- | -----: |
| Accuracy          | 46.15% |
| Balanced Accuracy | 29.52% |
| Macro F1-score    | 28.91% |

### Data Privacy

Patient-level molecular data, trained model artifacts and sensitive research resources are intended to remain outside the GitHub repository.

### Medical Disclaimer

OncoVista is an academic research prototype. Its current predictive performance is insufficient for clinical use. It must not be used for medical diagnosis, treatment decisions or clinical cancer staging.

### Development Status

Under active development.
