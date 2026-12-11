# 🧬 OncoVista
### Breast Cancer Stage Prediction Using Integrated Multi-Omics Data and Graph Neural Networks

<p align="center">
  A full-stack research application integrating multi-omics molecular data with a pretrained MultiViewGCN model for breast cancer stage classification.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Research-Academic%20Prototype-7B61FF?style=for-the-badge" alt="Academic Research Prototype" />
  <img src="https://img.shields.io/badge/Deep%20Learning-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Frontend-React-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React" />
</p>

---

## 📌 Project Overview

**OncoVista** is a full-stack academic research application designed to explore breast cancer stage classification using integrated multi-omics data and Graph Neural Networks (GNNs).

The application combines a pretrained **MultiView Graph Convolutional Network (MultiViewGCN)** with a FastAPI backend and React frontend. It supports molecular data submission, automated preprocessing, model inference, and interactive visualization of stage-wise prediction scores.

The deployed application uses frozen, pretrained model weights and CPU-based inference.

> **Research note:** OncoVista is an experimental research prototype. Its current evaluation results demonstrate important limitations in predictive performance and generalization. It is not intended for clinical use.

## 🖥️ Project Preview

<!-- Replace this image with your actual application screenshot -->
<p align="center">
  <img width="1387" height="752" alt="Screenshot 2026-12-11 190647" src="https://github.com/user-attachments/assets/bf7c6a48-3c9e-4828-b74d-bffee0bae007" />

  <img width="1391" height="755" alt="Screenshot 2026-12-11 190241" src="https://github.com/user-attachments/assets/730d3ae9-1592-471f-b9b9-33f2aaebf9b4" />

" alt="OncoVista Application Dashboard" width="90%" />
</p>
<img src="<img width="1387" height="752" alt="Screenshot 2026-12-11 190647" src="![Uploading Screenshot 2026-12-11 190241.png…]()
" />
" alt="OncoVista Application Dashboard" width="90%" />
</p>
<p align="center">
  <i>OncoVista application interface — replace with an actual screenshot.</i>
</p>

## ✨ Key Features

- **Integrated Multi-Omics Analysis** – Combines multiple molecular data modalities for research-oriented classification.
- **Pretrained MultiViewGCN Model** – Uses frozen, trained Graph Neural Network weights for inference.
- **Automated Molecular Preprocessing** – Applies the project's preprocessing pipeline to submitted molecular data.
- **CSV Data Submission** – Supports molecular data input through CSV files.
- **Preprocessed JSON Input** – Accepts structured JSON input for prediction.
- **Synthetic Patient Demonstration** – Provides a demonstration workflow using synthetic patient data.
- **Stage-Wise Score Visualization** – Displays model scores for supported cancer stages.
- **Downloadable Prediction Reports** – Generates downloadable JSON prediction reports.
- **Printable Research Reports** – Supports printable research-oriented prediction summaries.
- **Molecular Feature Validation** – Validates submitted molecular features against expected input requirements.
- **Research Performance Dashboard** – Presents model evaluation results and research limitations.

## 🧰 Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, Vite, JavaScript, CSS |
| Backend | Python, FastAPI, Uvicorn |
| Deep Learning | PyTorch |
| Graph Neural Networks | PyTorch Geometric |
| Preprocessing | Scikit-learn |
| Data Processing | NumPy, Pandas |
| Testing | Pytest |
| Version Control | Git, GitHub |

## 🧪 Dataset

The research uses integrated **TCGA-BRCA multi-omics data**.

### Molecular Data

| Molecular Modality | Original Features | Selected Features |
|---|---:|---:|
| RNA Expression | 19,485 | 100 |
| Somatic Mutation | 13,319 | 50 |
| MicroRNA | 1,553 | 50 |
| Protein Expression | 223 | 50 |
| **Total** | **34,580** | **250** |

After excluding Stage IV, the research dataset retained **455 patients**.

### Dataset Split

| Dataset | Patients |
|---|---:|
| Training | 291 |
| Validation | 73 |
| Testing | 91 |
| **Total** | **455** |

## 🧠 Model Architecture

OncoVista integrates a **MultiViewGCN (Multi-View Graph Convolutional Network)** architecture to process integrated molecular representations.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | MultiViewGCN |
| Graph Construction | K-Nearest Neighbors (KNN) |
| Distance Metric | Cosine Distance |
| Number of Neighbors | 10 |
| Hidden Dimension | 32 |
| Embedding Dimension | 16 |
| Fusion Dimension | 32 |
| Dropout | 0.5 |
| Total Parameters | 12,419 |
| Supported Classes | Stage I, Stage II, Stage III |

### Inference Configuration

- Frozen pretrained model weights.
- CPU-based model inference.
- Automated molecular preprocessing.
- Graph-based molecular representation.

## 📊 Research Evaluation

The model was evaluated on a held-out test batch containing 91 patients.

### Held-Out Test Results

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 46.15% |
| Balanced Accuracy | 29.52% |
| Macro F1-Score | 28.91% |
| Stage I Recall | 0.00% |
| Test Patients | 91 |

### Performance Interpretation

The held-out evaluation results indicate limited predictive performance.

- Accuracy and balanced accuracy were below the majority-class baseline.
- Stage I recall was zero in the held-out batch.
- The results indicate significant limitations in model generalization.

These metrics should be interpreted as research evaluation results, not evidence of clinical effectiveness.

## ⚙️ How It Works

The application follows this general workflow:

1. **Data Submission** – Submit molecular data through CSV or preprocessed JSON input.
2. **Input Validation** – Validate the submitted molecular features.
3. **Preprocessing** – Apply the integrated molecular preprocessing pipeline.
4. **Graph Processing** – Prepare graph-based molecular representations.
5. **Model Inference** – Run the pretrained MultiViewGCN model.
6. **Result Visualization** – Display stage-wise model scores.
7. **Report Generation** – Download JSON prediction reports or print research summaries.

## 📁 Project Structure

```text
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
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── api.js
│   │   ├── index.css
│   │   └── main.jsx
│   ├── index.html
│   └── package.json
│
├── sample_data/
├── research_outputs/
├── docs/
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### Prerequisites

Make sure you have the following installed:

- Python 3.13 compatible environment
- Node.js version compatible with the project's Vite version
- npm
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/OncoVista.git
cd OncoVista
```

Replace `YOUR_USERNAME` with your GitHub username and adjust the repository URL if needed.

### 2. Install Backend Dependencies

From the project root:

```bash
python -m pip install -r backend/requirements.txt
```

### 3. Install Frontend Dependencies

```bash
cd frontend
npm ci
```

### 4. Restore Required Model Resources

The following resources must be restored separately from the original research archive. They are intentionally excluded from GitHub.

**`backend/models/`**

```text
final_breast_cancer_gnn.pth
```

**`backend/resources/`**

```text
final_reference_training_graphs.pth
final_reference_test_graphs.pth
final_reference_molecular_features.npz
final_evaluation_arrays.npz
final_software_environment.json
final_prediction_function.py
```

**`backend/preprocessing_objects/`**

```text
multiview_gnn_preprocessor.joblib
multiview_gnn_label_encoder.joblib
```

Use only trusted model and preprocessing artifacts from the original research archive. The application requires these resources to perform inference.

### 5. Run the Backend

From the project root:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 6. Run the Frontend

Open a separate terminal:

```bash
cd frontend
npm run dev
```

### 7. Access the Application

| Service | URL |
|---|---|
| Frontend | http://localhost:5173 |
| Backend | http://127.0.0.1:8000 |
| API Documentation | http://127.0.0.1:8000/docs |

## 🔌 API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Application information |
| GET | `/api/health` | Backend health check |
| GET | `/api/model/info` | Model information |
| GET | `/api/input/schema` | Input requirements |
| GET | `/api/templates/csv` | CSV template |
| GET | `/api/templates/json` | JSON template |
| POST | `/api/predict/csv` | CSV-based prediction |
| POST | `/api/predict/json` | JSON-based prediction |
| POST | `/api/predict/demo` | Synthetic demonstration |

## 🧪 Testing

A total of **160 automated backend tests** passed across separate test runs during development.

Run the backend test suite:

```bash
python -m pytest backend/tests
```

Build the frontend for production:

```bash
cd frontend
npm run build
```

The frontend production build was successfully verified during development.

## ⚠️ Research Limitations

The current implementation has several important limitations:

- Stage IV classification is not supported.
- Held-out test performance is limited.
- Stage I recall was zero in the held-out batch evaluation.
- Individual-patient inference can differ from batch inference.
- Model scores are not calibrated clinical probabilities.
- Real-patient preprocessing equivalence requires further verification.
- External clinical validation has not been performed.
- Production security and public deployment require additional work.

These limitations are important when interpreting the model's predictions and evaluation results.

## 🔮 Future Scope

Potential areas for further research and development include:

- Improving model generalization and predictive performance.
- Exploring alternative model architectures.
- Further investigating class imbalance and stage-wise performance.
- Strengthening preprocessing consistency and validation.
- Conducting external validation on independent datasets.
- Improving application security and deployment readiness.

These are prospective research directions, not claims about currently implemented functionality.

## ⚕️ Disclaimer

**OncoVista is an academic research prototype.**

It must not be used for clinical diagnosis, cancer staging, treatment selection, or any medical decision-making.

The predictions and model scores are experimental outputs and do not represent validated clinical probabilities. Clinical validation and appropriate regulatory review would be required before any real-world medical application.

## 📌 Project Status

<code>Core research integration implemented — further validation and deployment preparation ongoing.</code>

Core machine learning integration, backend development, frontend development, and local application integration have been implemented. Further research validation and deployment preparation remain necessary.

---

<p align="center">
  Developed as an academic research project exploring the application of Multi-Omics Data and Graph Neural Networks in breast cancer stage classification.
</p>

<p align="center">
  <b>OncoVista | Multi-Omics + Graph Neural Networks</b>
</p>
