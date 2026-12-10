import torch
import numpy as np
from torch_geometric.data import Data
from sklearn.metrics.pairwise import cosine_distances

# Requires initialized model and reference graph objects.

def predict_new_patient(patient_features):

    patient_graphs = {}

    for modality in final_modalities:

        train_graph = (
            selected_train_graphs[modality]
            .clone()
            .cpu()
        )

        X_train = np.asarray(
            mv_train_modalities[modality],
            dtype=np.float64
        )

        patient_x = np.asarray(
            patient_features[modality],
            dtype=np.float64
        ).reshape(1, -1)

        assert patient_x.shape[1] == X_train.shape[1]
        assert np.isfinite(patient_x).all()

        # Calculate distances to training patients

        distances = cosine_distances(
            patient_x,
            X_train
        )[0]

        training_indices = np.arange(len(X_train))

        # Sort by distance, then patient index
        # This resolves exact distance ties consistently

        neighbors = np.lexsort((
            training_indices,
            distances
        ))[:10]

        n_reference = len(X_train)

        new_edges = torch.tensor(
            np.vstack([
                neighbors,
                np.full(10, n_reference)
            ]),
            dtype=torch.long
        )

        patient_graphs[modality] = Data(
            x=torch.cat([
                train_graph.x,
                torch.tensor(
                    patient_x,
                    dtype=train_graph.x.dtype
                )
            ], dim=0),

            edge_index=torch.cat([
                train_graph.edge_index,
                new_edges
            ], dim=1)
        )

    final_model.eval()

    with torch.no_grad():

        logits = final_model(patient_graphs)[-1]

        probabilities = torch.softmax(
            logits,
            dim=0
        ).cpu().numpy()

    predicted_class = int(np.argmax(probabilities))

    return {
        "Predicted Class": predicted_class,
        "Predicted Stage":
            final_stage_names[predicted_class],
        "Stage I Probability":
            float(probabilities[0]),
        "Stage II Probability":
            float(probabilities[1]),
        "Stage III Probability":
            float(probabilities[2]),
        "Maximum Probability":
            float(probabilities.max())
    }
