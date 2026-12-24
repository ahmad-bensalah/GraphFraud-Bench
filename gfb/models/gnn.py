"""Models 4 to 6: GCN, GraphSAGE and GAT. Two layers, full batch, early stopping."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_geometric.utils import to_undirected

from gfb.data import Graph, set_seed


class Net(nn.Module):
    def __init__(self, kind: str, n_in: int, hidden: int, dropout: float):
        super().__init__()
        self.dropout = dropout
        if kind == "gcn":
            self.a, self.b = GCNConv(n_in, hidden), GCNConv(hidden, 1)
        elif kind == "sage":
            self.a, self.b = SAGEConv(n_in, hidden), SAGEConv(hidden, 1)
        elif kind == "gat":
            self.a, self.b = GATConv(n_in, hidden // 4, heads=4), GATConv(hidden, 1)
        else:
            raise ValueError(kind)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.a(x, edge_index))
        h = F.dropout(h, self.dropout, self.training)
        return self.b(h, edge_index).squeeze(-1)


class GNN:
    def __init__(
        self,
        seed: int,
        kind: str,
        hidden: int = 64,
        lr: float = 0.01,
        dropout: float = 0.3,
        max_epochs: int = 200,
        patience: int = 30,
    ):
        self.seed, self.kind, self.hidden, self.lr = seed, kind, hidden, lr
        self.dropout, self.max_epochs, self.patience = dropout, max_epochs, patience

    def _tensors(self, graph: Graph) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.from_numpy((graph.x - self.mean) / self.std)
        # Money flows one way, but a payer and a payee inform each other: use both ways.
        edges = to_undirected(torch.from_numpy(graph.edge_index), num_nodes=len(x))
        return x, edges, torch.from_numpy(graph.labelled)

    def fit(self, train: Graph, val: Graph) -> GNN:
        set_seed(self.seed)
        self.mean = train.x.mean(0)  # scaling is fitted on the train window only
        self.std = np.where((s := train.x.std(0)) > 1e-6, s, 1.0).astype(np.float32)
        x, edges, idx = self._tensors(train)
        y = torch.from_numpy(train.y)[idx].float()
        x_val, edges_val, idx_val = self._tensors(val)
        y_val = val.y[val.labelled]

        self.net = Net(self.kind, x.shape[1], self.hidden, self.dropout)
        optimiser = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=5e-4)
        # Class-weighted loss: licit and illicit nodes weigh the same in total.
        pos_weight = (y == 0).sum() / (y == 1).sum()

        best, best_state, self.best_epoch = -1.0, None, 0
        for epoch in range(1, self.max_epochs + 1):
            self.net.train()
            optimiser.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                self.net(x, edges)[idx], y, pos_weight=pos_weight
            )
            loss.backward()
            optimiser.step()

            self.net.eval()
            with torch.no_grad():
                val_scores = self.net(x_val, edges_val)[idx_val].numpy()
            auprc = average_precision_score(y_val, val_scores)
            if auprc > best:
                best, self.best_epoch = auprc, epoch
                best_state = copy.deepcopy(self.net.state_dict())
            elif epoch - self.best_epoch >= self.patience:
                break
        self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    @torch.no_grad()
    def score(self, graph: Graph) -> np.ndarray:
        x, edges, idx = self._tensors(graph)
        return self.net(x, edges)[idx].numpy()
