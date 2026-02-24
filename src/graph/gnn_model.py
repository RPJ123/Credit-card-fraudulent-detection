"""Graph Attention Network (GAT) for node-level fraud classification."""

from typing import Optional

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

from src.utils.logger import get_logger

log = get_logger(__name__)


class FraudGAT(torch.nn.Module):
    """Graph Attention Network for fraud node classification."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.dropout = dropout
        self.convs = torch.nn.ModuleList()

        self.convs.append(GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout))
        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout)
            )
        self.convs.append(GATConv(hidden_channels * heads, 2, heads=1, concat=False, dropout=dropout))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return F.log_softmax(x, dim=1)


def train_gnn(
    model: FraudGAT,
    data: Data,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    epochs: int = 100,
    lr: float = 0.001,
    device: str = "cpu",
) -> FraudGAT:
    model = model.to(device)
    data = data.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    # Handle class imbalance with weighted loss
    n_classes = data.y.max().item() + 1
    class_counts = torch.bincount(data.y, minlength=n_classes).float()
    weights = (1.0 / class_counts.clamp(min=1)).to(device)

    best_val_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.nll_loss(out[train_mask], data.y[train_mask], weight=weights)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                logits = model(data.x, data.edge_index)
                val_pred = logits[val_mask].argmax(dim=1)
                val_acc = (val_pred == data.y[val_mask]).float().mean().item()
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
            log.info(
                f"Epoch {epoch:>3d}  loss={loss.item():.4f}  val_acc={val_acc:.4f}"
            )

    log.info(f"GNN training complete – best val_acc={best_val_acc:.4f}")
    return model


@torch.no_grad()
def predict_gnn(model: FraudGAT, data: Data, device: str = "cpu"):
    model.eval()
    data = data.to(device)
    logits = model(data.x, data.edge_index)
    probs = torch.exp(logits)[:, 1].cpu().numpy()
    preds = logits.argmax(dim=1).cpu().numpy()
    return preds, probs
