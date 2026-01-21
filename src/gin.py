"""
GIN (Graph Isomorphism Network) implementation for graph classification.

Reference:
    Xu et al., "How Powerful are Graph Neural Networks?" ICLR 2019
    
This is the main GNN baseline used in the GraphHD paper.
"""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool
from torch_geometric.loader import DataLoader
from torch_geometric.datasets import TUDataset
import numpy as np
from typing import List
import networkx as nx


class GINModel(nn.Module):
    """Graph Isomorphism Network for graph classification."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 3, num_classes: int = 2):
        super().__init__()
        
        self.num_layers = num_layers
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        # First layer
        mlp1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.convs.append(GINConv(mlp1))
        self.bns.append(nn.BatchNorm1d(hidden_dim))
        
        # Hidden layers
        for _ in range(num_layers - 1):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            self.convs.append(GINConv(mlp))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, x, edge_index, batch):
        # GIN convolutions
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
        
        # Global pooling (sum)
        x = global_add_pool(x, batch)
        
        # Classification
        return self.classifier(x)


class GIN:
    """
    GIN classifier wrapper compatible with our evaluation framework.
    """
    
    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 3,
        epochs: int = 100,
        lr: float = 0.01,
        batch_size: int = 32,
        device: str = None
    ):
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = None
        self.num_classes = None
        self.input_dim = None
        
        # Store training data for inference kernel computation
        self._train_dataset = None
    
    def _prepare_data(self, pyg_data_list):
        """Prepare PyG data for training."""
        # Ensure all data has node features
        for data in pyg_data_list:
            if data.x is None:
                # Use degree as node feature
                num_nodes = data.num_nodes
                edge_index = data.edge_index
                degree = torch.zeros(num_nodes, dtype=torch.float)
                if edge_index.numel() > 0:
                    for i in range(edge_index.size(1)):
                        degree[edge_index[0, i]] += 1
                data.x = degree.unsqueeze(1)
        
        return pyg_data_list
    
    def _nx_to_pyg(self, G: nx.Graph, label: int = None):
        """Convert NetworkX graph to PyG Data with proper node remapping."""
        from torch_geometric.data import Data
        
        # Remap nodes to consecutive integers starting from 0
        nodes = list(G.nodes())
        node_map = {old: new for new, old in enumerate(nodes)}
        num_nodes = len(nodes)
        
        # Create edge index with remapped nodes
        edges = list(G.edges())
        if len(edges) > 0:
            remapped_edges = [(node_map[u], node_map[v]) for u, v in edges]
            edge_index = torch.tensor(remapped_edges, dtype=torch.long).t().contiguous()
            # Make undirected
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        
        # Node features: use degree (with remapped nodes)
        degrees = torch.tensor([G.degree(node) for node in nodes], dtype=torch.float)
        x = degrees.unsqueeze(1)
        
        if label is not None:
            data = Data(x=x, edge_index=edge_index, y=torch.tensor([label]))
        else:
            data = Data(x=x, edge_index=edge_index)
        data.num_nodes = num_nodes
        
        return data
    
    def train(self, graphs: List[nx.Graph], labels: np.ndarray, verbose: bool = False):
        """
        Train GIN model.
        
        Note: This method expects NetworkX graphs but internally converts to PyG format.
        """
        # Store labels for later
        self.num_classes = len(np.unique(labels))
        
        # Convert NetworkX to PyG data with proper node remapping
        pyg_data_list = [self._nx_to_pyg(G, label) for G, label in zip(graphs, labels)]
        
        self._train_pyg_data = pyg_data_list
        self.input_dim = 1  # degree feature
        
        # Create model
        self.model = GINModel(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            num_classes=self.num_classes
        ).to(self.device)
        
        # Training
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loader = DataLoader(pyg_data_list, batch_size=self.batch_size, shuffle=True)
        
        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for batch in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                out = self.model(batch.x, batch.edge_index, batch.batch)
                loss = F.cross_entropy(out, batch.y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
    
    def predict(self, graphs: List[nx.Graph], verbose: bool = False) -> np.ndarray:
        """Predict labels for graphs."""
        # Convert to PyG format with proper node remapping
        pyg_data_list = [self._nx_to_pyg(G) for G in graphs]
        
        # Predict
        loader = DataLoader(pyg_data_list, batch_size=self.batch_size, shuffle=False)
        
        self.model.eval()
        predictions = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                out = self.model(batch.x, batch.edge_index, batch.batch)
                pred = out.argmax(dim=1)
                predictions.extend(pred.cpu().numpy())
        
        return np.array(predictions)


if __name__ == "__main__":
    from data_loader import load_dataset
    
    print("Loading MUTAG dataset...")
    graphs, labels = load_dataset("MUTAG")
    
    # Simple train/test split
    n_train = int(0.8 * len(graphs))
    train_graphs, test_graphs = graphs[:n_train], graphs[n_train:]
    train_labels, test_labels = labels[:n_train], labels[n_train:]
    
    print(f"Train: {len(train_graphs)}, Test: {len(test_graphs)}")
    
    # Train GIN
    print("\nTraining GIN...")
    model = GIN(hidden_dim=64, num_layers=3, epochs=100)
    
    start = time.time()
    model.train(train_graphs, train_labels)
    train_time = time.time() - start
    
    start = time.time()
    predictions = model.predict(test_graphs)
    inference_time = time.time() - start
    
    accuracy = np.mean(predictions == test_labels)
    
    print(f"\nResults:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Train time: {train_time:.2f}s")
    print(f"  Inference time: {inference_time:.3f}s ({inference_time/len(test_graphs)*1000:.2f}ms/graph)")
