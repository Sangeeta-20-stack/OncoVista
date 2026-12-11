# 🧬 OncoVista

## Breast Cancer Stage Prediction Using Integrated Multi-Omics Data and Graph Neural Networks

OncoVista is a full-stack research application that integrates a trained multi-view graph convolutional neural network with a FastAPI backend and a React frontend for breast cancer stage classification.

## Key Features

- Integrated multi-omics molecular analysis.
- Frozen, pretrained MultiViewGCN model.
- Automated molecular preprocessing.
- CSV-based molecular data submission.
- Preprocessed JSON input.
- Synthetic patient demonstration.
- Stage-wise model score visualization.
- Downloadable JSON prediction reports.
- Printable research reports.
- Molecular feature validation.
- Research performance and limitations dashboard.

## Technology Stack

| Component             | Technology                   |
| --------------------- | ---------------------------- |
| Frontend              | React, Vite, JavaScript, CSS |
| Backend               | Python, FastAPI, Uvicorn     |
| Deep Learning         | PyTorch                      |
| Graph Neural Networks | PyTorch Geometric            |
| Preprocessing         | Scikit-learn                 |
| Data Processing       | NumPy, Pandas                |
| Testing               | Pytest                       |
| Version Control       | Git and GitHub               |

## Dataset

The research uses integrated TCGA-BRCA multi-omics data.

| Molecular modality | Original features | Selected features |
| ------------------ | ----------------: | ----------------: |
| RNA Expression     |            19,485 |               100 |
| Somatic Mutation   |            13,319 |                50 |
| MicroRNA           |             1,553 |                50 |
| Protein Expression |               223 |                50 |
| Total              |            34,580 |               250 |

After excluding Stage IV, 455 patients were retained.

- Training: 291 patients
- Validation: 73 patients
- Testing: 91 patients

## Model Architecture

- Architecture: MultiViewGCN
- Graph construction: K-nearest neighbors
- Distance metric: Cosine distance
- Number of neighbors: 10
- Hidden dimension: 32
- Embedding dimension: 16
- Fusion dimension: 32
- Dropout: 0.5
- Total parameters: 12,419
- Supported classes: Stage I, Stage II and Stage III

The deployed model uses frozen trained weights and CPU-based inference.

## Research Evaluation

Held-out batch test results:

| Metric            | Result |
| ----------------- | -----: |
| Accuracy          | 46.15% |
| Balanced accuracy | 29.52% |
| Macro F1-score    | 28.91% |
| Stage I recall    |  0.00% |
| Test patients     |     91 |

The model's accuracy and balanced accuracy were below the majority-class baseline. These results demonstrate significant limitations in generalization.

## Project Structure

```
OncoVista/
├── backend/
│   ├── models/
│   ├── resources/
│   ├── preprocessing_objects/
│   ├── tests/
│   ├── main.py
│   ├── model_loader.py
│   ├── graph_loader.py
│   ├── prediction.py
│   ├── preprocessing.py
│   ├── csv_processor.py
│   ├── prediction_service.py
│   ├── schemas.py
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── api.js
│   │   ├── index.css
│   │   └── main.jsx
│   ├── index.html
│   └── package.json
├── sample_data/
├── research_outputs/
├── docs/
├── .gitignore
└── README.md
```

## Installation

Requirements:

- Compatible Python 3.13 environment
- Node.js compatible with the project's Vite version
- npm
- Git

Install backend dependencies from the project root:

```bash
python -m pip install -r backend/requirements.txt
```

Install frontend dependencies:

```bash
cd frontend
npm ci
```

### Required Model Resources

The following resources must be restored separately from the original research archive.

**backend/models/**

- final_breast_cancer_gnn.pth

**backend/resources/**

- final_reference_training_graphs.pth
- final_reference_test_graphs.pth
- final_reference_molecular_features.npz
- final_evaluation_arrays.npz
- final_software_environment.json
- final_prediction_function.py

**backend/preprocessing_objects/**

- multiview_gnn_preprocessor.joblib
- multiview_gnn_label_encoder.joblib

These resources are intentionally excluded from GitHub. Use only trusted model and preprocessing artifacts.

## Running the Application

From the project root, start the backend:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In a separate terminal, start the frontend:

```bash
cd frontend
npm run dev
```

Application URLs:

- Frontend: http://localhost:5173
- Backend: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint            | Purpose                 |
| ------ | ------------------- | ----------------------- |
| GET    | /                   | Application information |
| GET    | /api/health         | Backend health          |
| GET    | /api/model/info     | Model information       |
| GET    | /api/input/schema   | Input requirements      |
| GET    | /api/templates/csv  | CSV template            |
| GET    | /api/templates/json | JSON template           |
| POST   | /api/predict/csv    | CSV prediction          |
| POST   | /api/predict/json   | JSON prediction         |
| POST   | /api/predict/demo   | Synthetic demonstration |

## Testing

A total of 160 automated backend tests passed across separate test runs during development.

To run the backend test suite:

```bash
python -m pytest backend/tests
```

To build the frontend:

```bash
cd frontend
npm run build
```

The frontend production build was successfully verified during development.

## Image

<img width="1387" height="752" alt="image" src="https://github.com/user-attachments/assets/c30bd077-d8fa-45a1-9008-7a4c056b434e" />

<img width="1352" height="696" alt="image" src="https://github.com/user-attachments/assets/b1d827ef-a6c8-4de8-8153-80c3e4226489" />


## Research Limitations

- Stage IV classification is unsupported.
- Held-out test performance is limited.
- Stage I recall was zero in the held-out batch evaluation.
- Individual-patient inference can differ from batch inference.
- Model scores are not calibrated clinical probabilities.
- Real-patient preprocessing equivalence requires further verification.
- External clinical validation has not been performed.
- Production security and public deployment require additional work.

## Disclaimer

OncoVista is an academic research prototype. It must not be used for clinical diagnosis, cancer staging, treatment selection or medical decisions.

## Project Status

Core machine learning integration, backend development, frontend development and local application integration have been implemented. Further research validation and deployment preparation remain necessary.
