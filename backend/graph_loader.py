
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch

from torch_geometric.data import Data

from backend.model_loader import (
    load_model,
    load_model_config
)


# ==================================================
# 1. Define resource paths
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

RESOURCE_DIR = BASE_DIR / "resources"

TRAIN_GRAPHS_PATH = (
    RESOURCE_DIR / "final_reference_training_graphs.pth"
)

MOLECULAR_FEATURES_PATH = (
    RESOURCE_DIR / "final_reference_molecular_features.npz"
)

EXPECTED_PATIENTS = 291

EXPECTED_EDGES = {
    "rna": 4664,
    "mut": 5362,
    "mirna": 4020,
    "protein": 4120
}


# ==================================================
# 2. Load reference training graphs
# ==================================================

@lru_cache(maxsize=1)
def load_reference_graphs():

    if not TRAIN_GRAPHS_PATH.is_file():
        raise FileNotFoundError(TRAIN_GRAPHS_PATH)

    config = load_model_config()

    saved_graphs = torch.load(
        TRAIN_GRAPHS_PATH,
        map_location="cpu",
        weights_only=True
    )

    graphs = {}

    for modality in config["modalities"]:

        graph_data = saved_graphs[modality]

        x = graph_data["x"]
        edge_index = graph_data["edge_index"]

        expected_features = (
            config["input_dimensions"][modality]
        )

        if x.shape != (
            EXPECTED_PATIENTS,
            expected_features
        ):
            raise ValueError(
                f"Invalid feature shape: {modality}"
            )

        if not torch.isfinite(x).all():
            raise ValueError(
                f"Invalid molecular values: {modality}"
            )

        if edge_index.shape != (
            2,
            EXPECTED_EDGES[modality]
        ):
            raise ValueError(
                f"Invalid edge shape: {modality}"
            )

        if edge_index.dtype != torch.long:
            raise ValueError(
                f"Invalid edge data type: {modality}"
            )

        if (
            edge_index.min().item() < 0
            or edge_index.max().item()
            >= EXPECTED_PATIENTS
        ):
            raise ValueError(
                f"Invalid graph node index: {modality}"
            )

        graphs[modality] = Data(
            x=x,
            edge_index=edge_index
        )

    return graphs


# ==================================================
# 3. Load reference molecular features
# ==================================================

@lru_cache(maxsize=1)
def load_reference_features():

    if not MOLECULAR_FEATURES_PATH.is_file():
        raise FileNotFoundError(
            MOLECULAR_FEATURES_PATH
        )

    config = load_model_config()

    features = {}

    with np.load(
        MOLECULAR_FEATURES_PATH,
        allow_pickle=False
    ) as saved_features:

        for modality in config["modalities"]:

            array = saved_features[modality]

            expected_shape = (
                EXPECTED_PATIENTS,
                config["input_dimensions"][modality]
            )

            if array.shape != expected_shape:
                raise ValueError(
                    f"Invalid feature shape: {modality}"
                )

            if not np.isfinite(array).all():
                raise ValueError(
                    f"Invalid feature values: {modality}"
                )

            array.setflags(write=False)

            features[modality] = array

    return features


# ==================================================
# 4. Verify graph-feature consistency
# ==================================================

def verify_reference_consistency():

    graphs = load_reference_graphs()
    features = load_reference_features()

    for modality in graphs:

        graph_features = (
            graphs[modality].x.cpu().numpy()
        )

        if not np.array_equal(
            graph_features,
            features[modality]
        ):
            raise ValueError(
                f"Graph-feature mismatch: {modality}"
            )

    return True


# ==================================================
# 5. Retrieve reference graph information
# ==================================================

def get_reference_graph_info():

    graphs = load_reference_graphs()

    information = {}

    for modality, graph in graphs.items():

        information[modality] = {
            "patients": int(graph.num_nodes),
            "features": int(graph.x.shape[1]),
            "edges": int(graph.num_edges)
        }

    return information


# ==================================================
# 6. Verify trained model with reference graphs
# ==================================================

def verify_reference_forward_pass():

    model = load_model()
    graphs = load_reference_graphs()

    with torch.inference_mode():

        logits = model(graphs)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    if logits.shape != (EXPECTED_PATIENTS, 3):
        raise RuntimeError(
            "Unexpected reference output shape"
        )

    if not torch.isfinite(logits).all():
        raise RuntimeError("Invalid model outputs")

    if not torch.isfinite(probabilities).all():
        raise RuntimeError("Invalid probabilities")

    if not torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(EXPECTED_PATIENTS),
        atol=1e-6
    ):
        raise RuntimeError("Invalid probability sums")

    return logits, probabilities


# ==================================================
# 7. Standalone verification
# ==================================================

if __name__ == "__main__":

    print("=" * 60)
    print("ONCOVISTA - REFERENCE GRAPH LOADER")
    print("=" * 60)

    information = get_reference_graph_info()

    for modality, details in information.items():

        print(f"\nModality: {modality}")

        for key, value in details.items():
            print(f"  {key}: {value}")

    print("\nReference feature consistency:",
          verify_reference_consistency())

    logits, probabilities = (
        verify_reference_forward_pass()
    )

    print("Logits shape:", logits.shape)
    print("Probabilities shape:", probabilities.shape)

    print("=" * 60)
    print("Reference graphs loaded successfully")
    print("Reference model forward pass successful")
    print("=" * 60)
