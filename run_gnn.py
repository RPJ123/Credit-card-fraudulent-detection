"""
FraudShield AI - GNN Graph Model Training & Evaluation
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.preprocessing import handle_missing
from src.graph.builder import build_transaction_graph, graph_to_pyg, detect_communities
from src.graph.gnn_model import FraudGAT, train_gnn, predict_gnn
from src.monitoring.metrics import compute_fraud_metrics
from src.utils.config_loader import load_config

cfg = load_config("config/config.yaml")
device = "cuda" if torch.cuda.is_available() else "cpu"

SEP = "=" * 70

print(f"\n{SEP}")
print("  GNN GRAPH MODEL - FRAUD RING DETECTION")
print(SEP)
print(f"\nDevice: {device}")
print(f"PyTorch: {torch.__version__}")

# Load data
print("\n[1/5] Loading dataset...")
df = pd.read_csv(cfg["paths"]["raw_data"])
df = handle_missing(df)

# Subsample: all fraud + random legitimate
fraud_df = df[df["Class"] == 1]
legit_sample = df[df["Class"] == 0].sample(n=5000, random_state=42)
graph_df = pd.concat([fraud_df, legit_sample]).reset_index(drop=True)
print(f"  Graph dataset: {len(graph_df)} transactions "
      f"({len(fraud_df)} fraud + {len(legit_sample)} legit)")

# Build graph
print("\n[2/5] Building transaction similarity graph...")
G = build_transaction_graph(graph_df, similarity_threshold=0.92, max_edges=50000)
print(f"  Nodes: {G.number_of_nodes()}")
print(f"  Edges: {G.number_of_edges()}")
if G.number_of_nodes() > 0:
    print(f"  Avg degree: {2 * G.number_of_edges() / G.number_of_nodes():.1f}")

# Community detection
print("\n[3/5] Running community detection (fraud rings)...")
communities = detect_communities(G, min_size=3)
print(f"  Found {len(communities)} communities with 3+ members")

if communities:
    print("\n  Top 10 communities:")
    print(f"  {'#':<5} {'Size':>6} {'Fraud':>6} {'Rate':>8}")
    print(f"  {'-'*30}")
    for i, comm in enumerate(communities[:10]):
        labels = [G.nodes[n].get("Class", 0) for n in comm]
        fraud_rate = sum(labels) / len(labels) if labels else 0
        print(f"  {i:<5} {len(comm):>6} {sum(labels):>6} {fraud_rate:>8.2%}")

# Convert to PyG
print("\n[4/5] Training Graph Attention Network (GAT)...")
feature_cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
data = graph_to_pyg(G, feature_cols=feature_cols, label_col="Class")

# Train/val/test masks
n = data.num_nodes
perm = torch.randperm(n)
train_mask = torch.zeros(n, dtype=torch.bool)
val_mask = torch.zeros(n, dtype=torch.bool)
test_mask = torch.zeros(n, dtype=torch.bool)

train_mask[perm[: int(0.6 * n)]] = True
val_mask[perm[int(0.6 * n) : int(0.8 * n)]] = True
test_mask[perm[int(0.8 * n) :]] = True

data.train_mask = train_mask
data.val_mask = val_mask
data.test_mask = test_mask

print(f"  Nodes: {n}  Features: {data.num_node_features}  Edges: {data.edge_index.shape[1]}")
print(f"  Train: {train_mask.sum().item()}  Val: {val_mask.sum().item()}  Test: {test_mask.sum().item()}")
print(f"  Fraud in train: {data.y[train_mask].sum().item()}  "
      f"Fraud in test: {data.y[test_mask].sum().item()}")

gnn_cfg = cfg["models"]["gnn"]["params"]
model = FraudGAT(
    in_channels=data.num_node_features,
    hidden_channels=gnn_cfg["hidden_channels"],
    heads=gnn_cfg["heads"],
    num_layers=gnn_cfg["num_layers"],
    dropout=gnn_cfg["dropout"],
)
total_params = sum(p.numel() for p in model.parameters())
print(f"  Model parameters: {total_params:,}")

model = train_gnn(
    model, data,
    train_mask=train_mask,
    val_mask=val_mask,
    epochs=gnn_cfg["epochs"],
    lr=gnn_cfg["learning_rate"],
    device=device,
)

# Evaluate
print("\n[5/5] Evaluating on test set...")
preds, probs = predict_gnn(model, data, device=device)
test_preds = preds[test_mask.numpy()]
test_probs = probs[test_mask.numpy()]
test_labels = data.y[test_mask].numpy()

gnn_metrics = compute_fraud_metrics(test_labels, test_preds, test_probs)

print(f"\n{'='*50}")
print("  GNN TEST RESULTS")
print(f"{'='*50}")
print(f"  Precision:        {gnn_metrics['precision']:.4f}")
print(f"  Recall:           {gnn_metrics['recall']:.4f}")
print(f"  F1:               {gnn_metrics['f1']:.4f}")
print(f"  ROC-AUC:          {gnn_metrics['roc_auc']:.4f}")
print(f"  AUC-PR:           {gnn_metrics['avg_precision']:.4f}")
print(f"  True Positives:   {gnn_metrics['true_positives']}")
print(f"  False Positives:  {gnn_metrics['false_positives']}")
print(f"  True Negatives:   {gnn_metrics['true_negatives']}")
print(f"  False Negatives:  {gnn_metrics['false_negatives']}")
print(f"  FPR:              {gnn_metrics['false_positive_rate']:.4f}")

print(f"\n  Confusion Matrix:")
print(f"                Predicted")
print(f"                Legit   Fraud")
print(f"  Actual Legit  {gnn_metrics['true_negatives']:>6}  {gnn_metrics['false_positives']:>6}")
print(f"  Actual Fraud  {gnn_metrics['false_negatives']:>6}  {gnn_metrics['true_positives']:>6}")

# Save model
torch.save(model.state_dict(), "models/gnn_model.pt")
print(f"\n  GNN model saved to models/gnn_model.pt")

print(f"\n{SEP}")
print("  GNN TRAINING COMPLETE")
print(SEP)
