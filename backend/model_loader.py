
import json
from pathlib import Path
from functools import lru_cache

import torch

from backend.models.final_gnn_architecture import MultiViewGCN


# ==================================================
# 1. Define model artifact paths
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"

CONFIG_PATH = MODEL_DIR / "final_gnn_configuration.json"

WEIGHTS_PATH = MODEL_DIR / "final_breast_cancer_gnn.pth"

DEVICE = torch.device("cpu")


# ==================================================
# 2. Load model configuration
# ==================================================

def load_model_config():

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Model configuration not found: {CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    return config


# ==================================================
# 3. Reconstruct and load the trained GNN
# ==================================================

@lru_cache(maxsize=1)
def load_model():

    config = load_model_config()

    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(
            f"Model weights not found: {WEIGHTS_PATH}"
        )

    # Preserve the original modality order
    input_dims = {
        modality: config["input_dimensions"][modality]
        for modality in config["modalities"]
    }

    # Reconstruct the original architecture
    model = MultiViewGCN(
        input_dims=input_dims,
        hidden_dim=config["hidden_dim"],
        embedding_dim=config["embedding_dim"],
        fusion_dim=config["fusion_dim"],
        num_classes=config["num_classes"],
        dropout=config["dropout"]
    )

    # Load the original trained weights
    state_dict = torch.load(
        WEIGHTS_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    # Move the model to CPU
    model = model.to(DEVICE)

    # Disable training behavior
    model.eval()

    # Freeze all model parameters
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    # Verify parameter count
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    if total_parameters != 12419:
        raise RuntimeError(
            f"Unexpected parameter count: {total_parameters}"
        )

    return model


# ==================================================
# 4. Retrieve model information
# ==================================================

def get_model_info():

    model = load_model()
    config = load_model_config()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "model_name": "MultiViewGCN",
        "device": str(DEVICE),
        "modalities": model.modalities,
        "input_dimensions": config["input_dimensions"],
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "evaluation_mode": not model.training,
        "weights_loaded": True
    }


# ==================================================
# 5. Standalone verification
# ==================================================

if __name__ == "__main__":

    print("=" * 50)
    print("ONCOVISTA - GNN MODEL LOADER")
    print("=" * 50)

    model_info = get_model_info()

    for key, value in model_info.items():
        print(f"{key}: {value}")

    print("=" * 50)
    print("Trained GNN loaded successfully")
    print("=" * 50)
