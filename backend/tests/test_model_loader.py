
import torch
from torch_geometric.data import Data

from backend.model_loader import (
    load_model,
    load_model_config,
    get_model_info,
    WEIGHTS_PATH
)


# ==================================================
# TEST 1: Model loading
# ==================================================

def test_model_loading():

    model = load_model()

    assert model is not None
    assert not model.training

    print("\nModel loading: PASSED")


# ==================================================
# TEST 2: Exact trained weights verification
# ==================================================

def test_trained_weights():

    model = load_model()

    saved_weights = torch.load(
        WEIGHTS_PATH,
        map_location="cpu",
        weights_only=True
    )

    loaded_weights = model.state_dict()

    assert set(saved_weights.keys()) == set(
        loaded_weights.keys()
    )

    maximum_difference = 0.0

    for name in saved_weights:

        assert torch.equal(
            saved_weights[name],
            loaded_weights[name]
        ), f"Weight mismatch: {name}"

        difference = (
            saved_weights[name] - loaded_weights[name]
        ).abs().max().item()

        maximum_difference = max(
            maximum_difference,
            difference
        )

    print("\nMaximum weight difference:",
          maximum_difference)

    print("Exact trained weights verification: PASSED")


# ==================================================
# TEST 3: Parameter integrity
# ==================================================

def test_parameter_integrity():

    model = load_model()

    for name, parameter in model.named_parameters():

        assert torch.isfinite(parameter).all(), (
            f"Invalid parameter values: {name}"
        )

    print("\nAll model parameters are finite")


# ==================================================
# TEST 4: Frozen parameters
# ==================================================

def test_frozen_parameters():

    model = load_model()

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert total_parameters == 12419
    assert trainable_parameters == 0

    print("\nTotal parameters:", total_parameters)
    print("Trainable parameters:", trainable_parameters)


# ==================================================
# TEST 5: Trained model forward pass
# ==================================================

def test_trained_model_forward_pass():

    model = load_model()
    config = load_model_config()

    graphs = {}

    generator = torch.Generator().manual_seed(42)

    for modality in config["modalities"]:

        input_dim = config["input_dimensions"][modality]

        x = torch.randn(
            5,
            input_dim,
            generator=generator
        )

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

    with torch.no_grad():

        logits = model(graphs)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    assert logits.shape == (5, 3)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(probabilities).all()

    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(5),
        atol=1e-6
    )

    print("\nOutput shape:", logits.shape)
    print("Probability sums:", probabilities.sum(dim=1))
    print("Trained model forward pass: PASSED")


# ==================================================
# TEST 6: Prediction repeatability
# ==================================================

def test_prediction_repeatability():

    model = load_model()
    config = load_model_config()

    graphs = {}

    generator = torch.Generator().manual_seed(42)

    for modality in config["modalities"]:

        input_dim = config["input_dimensions"][modality]

        graphs[modality] = Data(

            x=torch.randn(
                5,
                input_dim,
                generator=generator
            ),

            edge_index=torch.tensor(
                [
                    [0, 1, 2, 3, 4],
                    [1, 2, 3, 4, 0]
                ],
                dtype=torch.long
            )
        )

    with torch.no_grad():

        output_1 = model(graphs)
        output_2 = model(graphs)

    maximum_difference = (
        output_1 - output_2
    ).abs().max().item()

    assert torch.equal(output_1, output_2)

    print("\nMaximum prediction difference:",
          maximum_difference)

    print("Prediction repeatability: PASSED")


# ==================================================
# TEST 7: Model caching
# ==================================================

def test_model_caching():

    model_1 = load_model()
    model_2 = load_model()

    assert model_1 is model_2

    print("\nModel caching: PASSED")


# ==================================================
# TEST 8: Model information
# ==================================================

def test_model_information():

    info = get_model_info()

    assert info["weights_loaded"] is True
    assert info["evaluation_mode"] is True
    assert info["total_parameters"] == 12419
    assert info["trainable_parameters"] == 0
    assert info["device"] == "cpu"

    print("\nModel information: PASSED")
