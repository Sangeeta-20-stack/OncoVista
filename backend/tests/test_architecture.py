
import json
from pathlib import Path

import torch
from torch_geometric.data import Data

from backend.models.final_gnn_architecture import MultiViewGCN


CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "final_gnn_configuration.json"
)


def test_gnn_architecture():

    # Load the original model configuration
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    # Preserve the original modality order
    input_dims = {
        name: config["input_dimensions"][name]
        for name in config["modalities"]
    }

    # Initialize the original GNN architecture
    model = MultiViewGCN(
        input_dims=input_dims,
        hidden_dim=32,
        embedding_dim=16,
        fusion_dim=32,
        num_classes=3,
        dropout=0.5
    )

    model.eval()

    # Calculate the total number of parameters
    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("\nModel initialized successfully")
    print("Modalities:", model.modalities)
    print("Input dimensions:", input_dims)
    print("Total parameters:", total_params)

    assert total_params == 12419

    # Create synthetic graphs for testing
    graphs = {}

    for modality, input_dim in input_dims.items():

        x = torch.zeros((5, input_dim))

        edge_index = torch.tensor(
            [
                [0, 1, 2, 3, 4],
                [1, 2, 3, 4, 0]
            ],
            dtype=torch.long
        )

        graphs[modality] = Data(
            x=x,
            edge_index=edge_index
        )

    # Test the forward pass
    with torch.no_grad():
        logits = model(graphs)

    print("Output shape:", logits.shape)

    assert logits.shape == (5, 3)
    assert torch.isfinite(logits).all()

    print("Forward pass successful")
    print("Architecture verification completed")
