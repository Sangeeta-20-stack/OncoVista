
from pathlib import Path

import numpy as np
import torch

from torch_geometric.data import Data

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix
)

from backend.model_loader import (
    load_model,
    load_model_config
)

from backend.graph_loader import (
    load_reference_graphs,
    EXPECTED_PATIENTS
)

from backend.prediction import predict_new_patient


# ==================================================
# 1. Define resource paths
# ==================================================

RESOURCE_DIR = (
    Path(__file__).resolve().parents[1]
    / "resources"
)

TEST_GRAPHS_PATH = (
    RESOURCE_DIR
    / "final_reference_test_graphs.pth"
)

EVALUATION_PATH = (
    RESOURCE_DIR
    / "final_evaluation_arrays.npz"
)

EXPECTED_TEST_PATIENTS = 91


# ==================================================
# 2. Load original test graphs
# ==================================================

def load_test_graphs():

    config = load_model_config()

    saved_graphs = torch.load(
        TEST_GRAPHS_PATH,
        map_location="cpu",
        weights_only=True
    )

    reference_graphs = load_reference_graphs()

    graphs = {}

    expected_nodes = (
        EXPECTED_PATIENTS
        + EXPECTED_TEST_PATIENTS
    )

    for modality in config["modalities"]:

        x = saved_graphs[modality]["x"]

        edge_index = (
            saved_graphs[modality]["edge_index"]
        )

        assert x.shape == (
            expected_nodes,
            config["input_dimensions"][modality]
        )

        assert torch.isfinite(x).all()

        assert torch.equal(
            x[:EXPECTED_PATIENTS],
            reference_graphs[modality].x
        )

        assert edge_index.dtype == torch.long
        assert edge_index.shape[0] == 2
        assert edge_index.min().item() >= 0
        assert edge_index.max().item() < expected_nodes

        graphs[modality] = Data(
            x=x,
            edge_index=edge_index
        )

    return graphs


# ==================================================
# 3. Load saved Colab evaluation results
# ==================================================

def load_evaluation_results():

    with np.load(
        EVALUATION_PATH,
        allow_pickle=False
    ) as saved:

        labels = saved["test_labels"]

        predictions = saved["test_predictions"]

        probabilities = saved["test_probabilities"]

    assert labels.shape == (91,)
    assert predictions.shape == (91,)
    assert probabilities.shape == (91, 3)

    return labels, predictions, probabilities


# ==================================================
# 4. Calculate evaluation metrics
# ==================================================

def calculate_metrics(labels, predictions):

    return {

        "Accuracy":
            accuracy_score(
                labels,
                predictions
            ),

        "Balanced Accuracy":
            balanced_accuracy_score(
                labels,
                predictions
            ),

        "Macro F1":
            f1_score(
                labels,
                predictions,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
    }


def print_metrics(title, labels, predictions):

    print(f"\n{title}")

    metrics = calculate_metrics(
        labels,
        predictions
    )

    for name, value in metrics.items():

        print(f"{name}: {value * 100:.4f}%")

    correct = np.sum(labels == predictions)

    print(f"Correct predictions: {correct}/91")

    print("Confusion matrix:")

    print(
        confusion_matrix(
            labels,
            predictions,
            labels=[0, 1, 2]
        )
    )


# ==================================================
# TEST 1: Original test graph integrity
# ==================================================

def test_original_test_graphs():

    graphs = load_test_graphs()

    print("\nOriginal held-out test graphs:")

    for modality, graph in graphs.items():

        assert graph.num_nodes == 382

        print(
            f"{modality}: "
            f"{graph.num_nodes} nodes, "
            f"{graph.num_edges} edges"
        )


# ==================================================
# TEST 2: Reproduce original Colab batch inference
# ==================================================

def test_colab_batch_reproduction():

    model = load_model()

    graphs = load_test_graphs()

    labels, saved_predictions, saved_probs = (
        load_evaluation_results()
    )

    with torch.inference_mode():

        logits = model(graphs)

        test_logits = logits[
            EXPECTED_PATIENTS:
        ]

        local_probs = torch.softmax(
            test_logits,
            dim=1
        ).cpu().numpy()

    local_predictions = np.argmax(
        local_probs,
        axis=1
    )

    assert local_probs.shape == (91, 3)

    matching_predictions = np.sum(
        local_predictions == saved_predictions
    )

    maximum_difference = np.max(
        np.abs(local_probs - saved_probs)
    )

    print("\nCOLAB BATCH REPRODUCTION")

    print(
        f"Matching predictions: "
        f"{matching_predictions}/91"
    )

    print(
        "Maximum probability difference:",
        maximum_difference
    )

    print_metrics(
        "Original Colab results",
        labels,
        saved_predictions
    )

    print_metrics(
        "Local batch inference results",
        labels,
        local_predictions
    )

    # Require identical predicted classes
    assert np.array_equal(
        local_predictions,
        saved_predictions
    )

    # Allow small cross-platform numerical differences
    np.testing.assert_allclose(
        local_probs,
        saved_probs,
        atol=1e-5,
        rtol=1e-5
    )


# ==================================================
# TEST 3: Individual patient inference comparison
# ==================================================

def test_individual_patient_inference():

    graphs = load_test_graphs()

    labels, saved_predictions, saved_probs = (
        load_evaluation_results()
    )

    individual_predictions = []

    individual_probabilities = []

    print("\nRunning individual inference for 91 patients")

    for patient_index in range(
        EXPECTED_TEST_PATIENTS
    ):

        node_index = (
            EXPECTED_PATIENTS
            + patient_index
        )

        patient_features = {

            modality:
                graph.x[node_index]
                .cpu()
                .numpy()
                .copy()

            for modality, graph in graphs.items()
        }

        result = predict_new_patient(
            patient_features
        )

        individual_predictions.append(
            result["Predicted Class"]
        )

        individual_probabilities.append([

            result["Stage I Probability"],

            result["Stage II Probability"],

            result["Stage III Probability"]
        ])

    individual_predictions = np.asarray(
        individual_predictions
    )

    individual_probabilities = np.asarray(
        individual_probabilities
    )

    matching_predictions = np.sum(
        individual_predictions
        == saved_predictions
    )

    agreement = (
        matching_predictions
        / EXPECTED_TEST_PATIENTS
    )

    maximum_difference = np.max(
        np.abs(
            individual_probabilities
            - saved_probs
        )
    )

    print("\nINDIVIDUAL INFERENCE COMPARISON")

    print(
        f"Matching batch predictions: "
        f"{matching_predictions}/91"
    )

    print(
        f"Prediction agreement: "
        f"{agreement * 100:.4f}%"
    )

    print(
        "Maximum probability difference:",
        maximum_difference
    )

    print_metrics(
        "Individual inference results",
        labels,
        individual_predictions
    )

    # Verify valid outputs, not exact batch equivalence
    assert individual_predictions.shape == (91,)

    assert individual_probabilities.shape == (91, 3)

    assert np.isfinite(
        individual_probabilities
    ).all()

    assert np.all(
        individual_probabilities >= 0
    )

    assert np.all(
        individual_probabilities <= 1
    )

    np.testing.assert_allclose(
        individual_probabilities.sum(axis=1),
        np.ones(91),
        atol=1e-6
    )

    assert np.array_equal(
        individual_predictions,
        individual_probabilities.argmax(axis=1)
    )
