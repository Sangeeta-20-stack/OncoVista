
import numpy as np
import torch
import pytest

from backend.model_loader import load_model_config

from backend.graph_loader import (
    load_reference_graphs,
    load_reference_features,
    verify_reference_consistency
)

from backend.prediction import (
    predict_new_patient,
    validate_patient_features,
    find_nearest_neighbors,
    build_patient_graphs,
    K_NEIGHBORS,
    STAGE_NAMES
)


# ==================================================
# Create synthetic patient input
# ==================================================

@pytest.fixture
def sample_patient():

    config = load_model_config()

    return {
        modality: np.zeros(
            config["input_dimensions"][modality],
            dtype=np.float64
        )
        for modality in config["modalities"]
    }


# ==================================================
# TEST 1: Valid patient prediction
# ==================================================

def test_valid_patient_prediction(sample_patient):

    result = predict_new_patient(sample_patient)

    expected_keys = {
        "Predicted Class",
        "Predicted Stage",
        "Stage I Probability",
        "Stage II Probability",
        "Stage III Probability",
        "Maximum Probability"
    }

    assert set(result.keys()) == expected_keys

    assert result["Predicted Class"] in [0, 1, 2]

    assert result["Predicted Stage"] == (
        STAGE_NAMES[result["Predicted Class"]]
    )

    print("\nPredicted stage:",
          result["Predicted Stage"])

    print("Valid patient prediction: PASSED")


# ==================================================
# TEST 2: Probability validation
# ==================================================

def test_probability_validation(sample_patient):

    result = predict_new_patient(sample_patient)

    probabilities = np.array([
        result["Stage I Probability"],
        result["Stage II Probability"],
        result["Stage III Probability"]
    ])

    assert np.isfinite(probabilities).all()

    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    assert np.isclose(
        probabilities.sum(),
        1.0,
        atol=1e-6
    )

    assert np.isclose(
        result["Maximum Probability"],
        probabilities.max()
    )

    assert result["Predicted Class"] == int(
        probabilities.argmax()
    )

    print("\nProbability sum:",
          probabilities.sum())

    print("Probability validation: PASSED")


# ==================================================
# TEST 3: Prediction repeatability
# ==================================================

def test_prediction_repeatability(sample_patient):

    result_1 = predict_new_patient(sample_patient)

    result_2 = predict_new_patient(sample_patient)

    assert result_1 == result_2

    print("\nRepeated predictions are identical")


# ==================================================
# TEST 4: Missing modality
# ==================================================

def test_missing_modality(sample_patient):

    del sample_patient["rna"]

    with pytest.raises(ValueError):

        predict_new_patient(sample_patient)

    print("\nMissing modality correctly rejected")


# ==================================================
# TEST 5: Incorrect feature count
# ==================================================

def test_incorrect_feature_count(sample_patient):

    sample_patient["rna"] = np.zeros(99)

    with pytest.raises(ValueError):

        predict_new_patient(sample_patient)

    print("\nIncorrect feature count rejected")


# ==================================================
# TEST 6: NaN values
# ==================================================

def test_nan_values(sample_patient):

    sample_patient["rna"][0] = np.nan

    with pytest.raises(ValueError):

        predict_new_patient(sample_patient)

    print("\nNaN values correctly rejected")


# ==================================================
# TEST 7: Infinite values
# ==================================================

def test_infinite_values(sample_patient):

    sample_patient["protein"][0] = np.inf

    with pytest.raises(ValueError):

        predict_new_patient(sample_patient)

    print("\nInfinite values correctly rejected")


# ==================================================
# TEST 8: Non-numeric input
# ==================================================

def test_non_numeric_input(sample_patient):

    sample_patient["mut"] = ["invalid"] * 50

    with pytest.raises(ValueError):

        predict_new_patient(sample_patient)

    print("\nNon-numeric input correctly rejected")


# ==================================================
# TEST 9: Nearest-neighbor verification
# ==================================================

def test_nearest_neighbors(sample_patient):

    reference_features = load_reference_features()

    validated = validate_patient_features(
        sample_patient
    )

    for modality in validated:

        neighbors_1 = find_nearest_neighbors(
            validated[modality],
            reference_features[modality]
        )

        neighbors_2 = find_nearest_neighbors(
            validated[modality],
            reference_features[modality]
        )

        assert len(neighbors_1) == K_NEIGHBORS

        assert len(np.unique(neighbors_1)) == (
            K_NEIGHBORS
        )

        assert np.all(neighbors_1 >= 0)

        assert np.all(
            neighbors_1 <
            len(reference_features[modality])
        )

        assert np.array_equal(
            neighbors_1,
            neighbors_2
        )

        print(
            f"\n{modality}: "
            f"{len(neighbors_1)} valid neighbors"
        )


# ==================================================
# TEST 10: Extended graph verification
# ==================================================

def test_extended_graphs(sample_patient):

    original_graphs = load_reference_graphs()

    reference_features = load_reference_features()

    validated = validate_patient_features(
        sample_patient
    )

    patient_graphs = build_patient_graphs(
        sample_patient
    )

    for modality in patient_graphs:

        original = original_graphs[modality]
        extended = patient_graphs[modality]

        n_reference = original.num_nodes

        assert extended.num_nodes == (
            n_reference + 1
        )

        assert extended.num_edges == (
            original.num_edges + K_NEIGHBORS
        )

        # Original features remain unchanged
        assert torch.equal(
            extended.x[:-1],
            original.x
        )

        # New node contains the supplied features
        expected_patient = torch.tensor(
            validated[modality][0],
            dtype=original.x.dtype
        )

        assert torch.equal(
            extended.x[-1],
            expected_patient
        )

        # Original edges remain unchanged
        assert torch.equal(
            extended.edge_index[:, :-K_NEIGHBORS],
            original.edge_index
        )

        new_edges = (
            extended.edge_index[:, -K_NEIGHBORS:]
        )

        expected_neighbors = find_nearest_neighbors(
            validated[modality],
            reference_features[modality]
        )

        assert np.array_equal(
            new_edges[0].cpu().numpy(),
            expected_neighbors
        )

        # All new edges point to the new patient
        assert torch.all(
            new_edges[1] == n_reference
        )

        print(
            f"\n{modality}: "
            f"{extended.num_nodes} nodes, "
            f"{extended.num_edges} edges"
        )


# ==================================================
# TEST 11: Reference graph integrity
# ==================================================

def test_reference_graph_integrity(sample_patient):

    graphs = load_reference_graphs()

    original_graphs = {
        modality: graph.clone()
        for modality, graph in graphs.items()
    }

    predict_new_patient(sample_patient)

    for modality in graphs:

        assert torch.equal(
            graphs[modality].x,
            original_graphs[modality].x
        )

        assert torch.equal(
            graphs[modality].edge_index,
            original_graphs[modality].edge_index
        )

    assert verify_reference_consistency()

    print("\nReference graphs remain unchanged")


# ==================================================
# TEST 12: Unexpected modality
# ==================================================

def test_unexpected_modality(sample_patient):

    sample_patient["unknown"] = np.zeros(10)

    with pytest.raises(ValueError):

        predict_new_patient(sample_patient)

    print("\nUnexpected modality correctly rejected")
