"""
Data loader for TUDataset graph classification benchmarks.
Converts PyG graphs to NetworkX format for GraphHD processing.
"""
import os
import networkx as nx
import numpy as np
from typing import List, Tuple
from torch_geometric.datasets import TUDataset
from torch_geometric.utils import to_networkx


def load_dataset(name: str = "MUTAG", root: str = "./data") -> Tuple[List[nx.Graph], np.ndarray]:
    """
    Load a TUDataset and convert to NetworkX graphs.
    
    Args:
        name: Dataset name (MUTAG, ENZYMES, PROTEINS, PTC_FM, NCI1, DD)
        root: Root directory for data storage
        
    Returns:
        graphs: List of NetworkX graphs
        labels: NumPy array of graph labels
    """
    # Load dataset using PyG
    dataset = TUDataset(root=root, name=name)
    
    graphs = []
    labels = []
    
    for data in dataset:
        # Convert PyG Data to NetworkX graph
        G = to_networkx(data, to_undirected=True)
        
        # Handle disconnected graphs by taking largest component
        if not nx.is_connected(G):
            # Get the largest connected component
            largest_cc = max(nx.connected_components(G), key=len)
            G = G.subgraph(largest_cc).copy()
        
        # Ensure graph has at least one edge
        if G.number_of_edges() > 0:
            graphs.append(G)
            labels.append(data.y.item())
    
    return graphs, np.array(labels)


def get_dataset_info(name: str = "MUTAG", root: str = "./data") -> dict:
    """
    Get basic information about a dataset.
    
    Args:
        name: Dataset name
        root: Root directory
        
    Returns:
        Dictionary with dataset statistics
    """
    graphs, labels = load_dataset(name, root)
    
    num_nodes = [G.number_of_nodes() for G in graphs]
    num_edges = [G.number_of_edges() for G in graphs]
    
    return {
        "name": name,
        "num_graphs": len(graphs),
        "num_classes": len(np.unique(labels)),
        "avg_nodes": np.mean(num_nodes),
        "std_nodes": np.std(num_nodes),
        "avg_edges": np.mean(num_edges),
        "std_edges": np.std(num_edges),
        "class_distribution": {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
    }


if __name__ == "__main__":
    # Test data loading
    print("Loading MUTAG dataset...")
    graphs, labels = load_dataset("MUTAG")
    info = get_dataset_info("MUTAG")
    
    print(f"\nDataset: {info['name']}")
    print(f"Number of graphs: {info['num_graphs']}")
    print(f"Number of classes: {info['num_classes']}")
    print(f"Avg nodes: {info['avg_nodes']:.1f} ± {info['std_nodes']:.1f}")
    print(f"Avg edges: {info['avg_edges']:.1f} ± {info['std_edges']:.1f}")
    print(f"Class distribution: {info['class_distribution']}")
    
    # Test first graph
    G = graphs[0]
    print(f"\nFirst graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
