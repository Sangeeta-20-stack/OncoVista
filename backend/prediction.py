
import numpy as np
import torch

from torch_geometric.data import Data
from sklearn.metrics.pairwise import cosine_distances

from backend.model_loader import (
    load_model,
    load_model_config
)

from backend.graph_loader import (
    load_reference_graphs,
    load_reference_features,
    verify_reference_consistency
)


# ==================================================
# 1. Prediction configuration
# ==================================================

STAGE_NAMES = {
    0: "Stage I",
    1: "Stage II",
    2: "Stage III"
}

K_NEIGHBORS = 10


# ==================================================
# 2. Validate patient molecular features
# ==================================================

def validate_patient_features(patient_features):

    config = load_model_config()

    if not isinstance(patient_features, dict):
        raise ValueError(
            "Patient features must be a dictionary"
        )

    expected_modalities = config["modalities"]

    if set(patient_features.keys()) != set(
        expected_modalities
    ):
        raise ValueError(
            "Patient must contain RNA, mutation, "
            "miRNA and protein features"
        )

    validated_features = {}

    for modality in expected_modalities:

        expected_dimension = (
            config["input_dimensions"][modality]
        )

        try:

            patient_x = np.asarray(
                patient_features[modality],
                dtype=np.float64
            )

        except (TypeError, ValueError) as error:

            raise ValueError(
                f"Non-numeric features: {modality}"
            ) from error

        if patient_x.shape not in (
            (expected_dimension,),
            (1, expected_dimension)
        ):

            raise ValueError(
                f"{modality} requires exactly "
                f"{expected_dimension} features"
            )

        patient_x = patient_x.reshape(1, -1)

        if not np.isfinite(patient_x).all():

            raise ValueError(
                f"NaN or infinite values in {modality}"
            )

        validated_features[modality] = patient_x

    return validated_features


# ==================================================
# 3. Find nearest reference patients
# ==================================================

def find_nearest_neighbors(
    patient_x,
    reference_features
):

    X_train = np.asarray(
        reference_features,
        dtype=np.float64
    )

    patient_x = np.asarray(
        patient_x,
        dtype=np.float64
    ).reshape(1, -1)

    distances = cosine_distances(
        patient_x,
        X_train
    )[0]

    training_indices = np.arange(
        len(X_train)
    )

    # Preserve original deterministic tie-breaking
    neighbors = np.lexsort(
        (
            training_indices,
            distances
        )
    )[:K_NEIGHBORS]

    return neighbors


# ==================================================
# 4. Construct patient-specific graphs
# ==================================================

def build_patient_graphs(patient_features):

    config = load_model_config()

    validated_features = (
        validate_patient_features(
            patient_features
        )
    )

    reference_graphs = load_reference_graphs()

    reference_features = load_reference_features()

    verify_reference_consistency()

    patient_graphs = {}

    for modality in config["modalities"]:

        # Clone the original graph to avoid modification
        train_graph = (
            reference_graphs[modality]
            .clone()
            .cpu()
        )

        X_train = reference_features[modality]

        patient_x = validated_features[modality]

        neighbors = find_nearest_neighbors(
            patient_x,
            X_train
        )

        n_reference = len(X_train)

        # Directed edges: reference -> new patient
        new_edges = torch.tensor(
            np.vstack([
                neighbors,
                np.full(
                    K_NEIGHBORS,
                    n_reference
                )
            ]),
            dtype=torch.long
        )

        new_patient_tensor = torch.tensor(
            patient_x,
            dtype=train_graph.x.dtype
        )

        if not torch.isfinite(
            new_patient_tensor
        ).all():

            raise ValueError(
                f"Feature overflow in {modality}"
            )

        patient_graphs[modality] = Data(

            x=torch.cat(
                [
                    train_graph.x,
                    new_patient_tensor
                ],
                dim=0
            ),

            edge_index=torch.cat(
                [
                    train_graph.edge_index,
                    new_edges
                ],
                dim=1
            )
        )

    return patient_graphs


# ==================================================
# 5. Predict breast cancer stage
# ==================================================

def predict_new_patient(patient_features):

    model = load_model()

    patient_graphs = build_patient_graphs(
        patient_features
    )

    model.eval()

    with torch.inference_mode():

        # Last node represents the new patient
        logits = model(patient_graphs)[-1]

        if not torch.isfinite(logits).all():
            raise RuntimeError(
                "Invalid model prediction"
            )

        probabilities = torch.softmax(
            logits,
            dim=0
        ).cpu().numpy()

    predicted_class = int(
        np.argmax(probabilities)
    )

    return {

        "Predicted Class":
            predicted_class,

        "Predicted Stage":
            STAGE_NAMES[predicted_class],

        "Stage I Probability":
            float(probabilities[0]),

        "Stage II Probability":
            float(probabilities[1]),

        "Stage III Probability":
            float(probabilities[2]),

        "Maximum Probability":
            float(probabilities.max())
    }


# ==================================================
# 6. Standalone demonstration
# ==================================================

if __name__ == "__main__":

    print("=" * 60)
    print("ONCOVISTA - PATIENT PREDICTION ENGINE")
    print("=" * 60)

    config = load_model_config()

    # Synthetic molecular input for software testing
    sample_patient = {

        modality: np.zeros(
            config["input_dimensions"][modality],
            dtype=np.float64
        )

        for modality in config["modalities"]
    }

    result = predict_new_patient(
        sample_patient
    )

    print("\nSynthetic patient prediction:")

    for key, value in result.items():

        if isinstance(value, float):

            print(f"{key}: {value:.6f}")

        else:

            print(f"{key}: {value}")

    probability_sum = (
        result["Stage I Probability"]
        + result["Stage II Probability"]
        + result["Stage III Probability"]
    )

    print(
        f"\nProbability sum: {probability_sum:.6f}"
    )

    print("=" * 60)
    print("Prediction engine executed successfully")
    print("Research demonstration only")
    print("=" * 60)
