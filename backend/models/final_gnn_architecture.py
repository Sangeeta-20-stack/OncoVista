import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class OmicsGCNEncoder(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim=32,
        embedding_dim=16,
        dropout=0.5
    ):

        super().__init__()

        self.conv1 = GCNConv(
            input_dim,
            hidden_dim
        )

        self.conv2 = GCNConv(
            hidden_dim,
            embedding_dim
        )

        self.dropout = dropout

    def forward(self, x, edge_index):

        x = self.conv1(x, edge_index)

        x = F.relu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        x = self.conv2(x, edge_index)

        x = F.relu(x)

        return x

class MultiViewGCN(nn.Module):

    def __init__(
        self,
        input_dims,
        hidden_dim=32,
        embedding_dim=16,
        fusion_dim=32,
        num_classes=3,
        dropout=0.5
    ):

        super().__init__()

        self.modalities = list(input_dims.keys())

        self.encoders = nn.ModuleDict({

            name: OmicsGCNEncoder(
                input_dim=input_dims[name],
                hidden_dim=hidden_dim,
                embedding_dim=embedding_dim,
                dropout=dropout
            )

            for name in self.modalities

        })

        total_embedding_dim = (
            embedding_dim * len(self.modalities)
        )

        self.fusion = nn.Sequential(

            nn.Linear(
                total_embedding_dim,
                fusion_dim
            ),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(
                fusion_dim,
                num_classes
            )

        )

    def forward(self, graphs):

        embeddings = []

        for name in self.modalities:

            graph = graphs[name]

            embedding = self.encoders[name](
                graph.x,
                graph.edge_index
            )

            embeddings.append(embedding)

        fused_embedding = torch.cat(
            embeddings,
            dim=1
        )

        logits = self.fusion(
            fused_embedding
        )

        return logits
