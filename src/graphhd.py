"""
GraphHD: Efficient Graph Classification using Hyperdimensional Computing

Implementation based on:
    Nunes et al., "GraphHD: Efficient graph classification using hyperdimensional computing"
    DATE 2022

Algorithm:
1. Compute PageRank centrality for each node
2. Rank nodes by PageRank and assign basis hypervectors
3. Encode edges using XOR binding: hv(u) XOR hv(v)
4. Aggregate edge hypervectors using majority bundling
5. Train: majority of same-class graph hypervectors = class prototype
6. Inference: find nearest class prototype by Hamming distance
"""
import networkx as nx
import numpy as np
from typing import List, Dict, Optional
from tqdm import tqdm

from bhv.vanilla import VanillaBHV as BHV


class GraphHD:
    """GraphHD encoder and classifier for graph classification."""
    
    def __init__(self, n_basis: int = 1000, pagerank_iter: int = 10):
        """
        Initialize GraphHD.
        
        Args:
            n_basis: Number of basis hypervectors (should be >= max nodes in any graph)
            pagerank_iter: Max iterations for PageRank computation
        """
        self.n_basis = n_basis
        self.pagerank_iter = pagerank_iter
        self.basis_hvs: List[BHV] = []
        self.class_hvs: Dict[int, BHV] = {}
        self._initialized = False
    
    def _init_basis(self):
        """Generate random basis hypervectors."""
        if not self._initialized:
            self.basis_hvs = [BHV.rand() for _ in range(self.n_basis)]
            self._initialized = True
    
    def _get_vertex_hv(self, rank: int) -> BHV:
        """
        Get hypervector for a vertex based on its PageRank rank.
        
        Args:
            rank: PageRank rank (0 = highest centrality)
            
        Returns:
            Hypervector for this vertex
        """
        self._init_basis()
        return self.basis_hvs[rank % self.n_basis]
    
    def encode_graph(self, G: nx.Graph) -> BHV:
        """
        Encode a graph into a hypervector using GraphHD algorithm.
        
        Algorithm:
        1. Compute PageRank centrality
        2. Rank vertices by PageRank (descending)
        3. Assign basis HV to each vertex based on rank
        4. Encode each edge as XOR of endpoint HVs
        5. Bundle all edge HVs using majority
        
        Args:
            G: NetworkX graph
            
        Returns:
            Graph hypervector
        """
        self._init_basis()
        
        # Step 1: Compute PageRank centrality
        try:
            pagerank = nx.pagerank(G, max_iter=self.pagerank_iter)
        except nx.PowerIterationFailedConvergence:
            # Fallback for non-converging graphs
            pagerank = {node: 1.0 / G.number_of_nodes() for node in G.nodes()}
        
        # Step 2: Rank vertices by PageRank (highest first)
        sorted_nodes = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)
        node_to_rank = {node: rank for rank, (node, _) in enumerate(sorted_nodes)}
        
        # Step 3: Assign vertex hypervectors based on rank
        vertex_hvs = {node: self._get_vertex_hv(node_to_rank[node]) for node in G.nodes()}
        
        # Step 4: Encode edges using XOR binding
        edge_hvs = []
        for u, v in G.edges():
            edge_hv = vertex_hvs[u] ^ vertex_hvs[v]  # XOR binding
            edge_hvs.append(edge_hv)
        
        # Step 5: Bundle edges using majority
        if len(edge_hvs) == 0:
            return BHV.rand()  # Empty graph -> random HV
        elif len(edge_hvs) == 1:
            return edge_hvs[0]
        else:
            return BHV.majority(edge_hvs)
    
    def train(self, graphs: List[nx.Graph], labels: np.ndarray, verbose: bool = True):
        """
        Train GraphHD classifier (one-shot learning).
        
        For each class, compute the majority of all graph hypervectors
        in that class to form a class prototype.
        
        Args:
            graphs: List of NetworkX graphs
            labels: Array of class labels
            verbose: Show progress bar
        """
        self._init_basis()
        self.class_hvs = {}
        
        # Encode all graphs
        iterator = tqdm(graphs, desc="Encoding graphs") if verbose else graphs
        graph_hvs = [self.encode_graph(G) for G in iterator]
        
        # Group by class and compute class prototypes
        unique_labels = np.unique(labels)
        for label in unique_labels:
            # Get all graph HVs for this class
            class_mask = labels == label
            class_graph_hvs = [hv for hv, m in zip(graph_hvs, class_mask) if m]
            
            # Compute class prototype as majority
            if len(class_graph_hvs) == 1:
                self.class_hvs[int(label)] = class_graph_hvs[0]
            else:
                self.class_hvs[int(label)] = BHV.majority(class_graph_hvs)
    
    def predict(self, graphs: List[nx.Graph], verbose: bool = False) -> np.ndarray:
        """
        Predict class labels for graphs.
        
        Args:
            graphs: List of NetworkX graphs
            verbose: Show progress bar
            
        Returns:
            Predicted labels
        """
        if not self.class_hvs:
            raise RuntimeError("Model not trained. Call train() first.")
        
        predictions = []
        iterator = tqdm(graphs, desc="Predicting") if verbose else graphs
        
        class_labels = list(self.class_hvs.keys())
        class_hvs_list = [self.class_hvs[label] for label in class_labels]
        
        for G in iterator:
            graph_hv = self.encode_graph(G)
            
            # Find nearest class prototype by Hamming distance
            distances = [graph_hv.hamming(class_hv) for class_hv in class_hvs_list]
            nearest_idx = np.argmin(distances)
            predictions.append(class_labels[nearest_idx])
        
        return np.array(predictions)
    
    def predict_single(self, G: nx.Graph) -> int:
        """Predict class label for a single graph."""
        return self.predict([G], verbose=False)[0]


if __name__ == "__main__":
    # Quick test
    from data_loader import load_dataset
    
    print("Loading MUTAG dataset...")
    graphs, labels = load_dataset("MUTAG")
    
    # Simple train/test split
    n_train = int(0.8 * len(graphs))
    train_graphs, test_graphs = graphs[:n_train], graphs[n_train:]
    train_labels, test_labels = labels[:n_train], labels[n_train:]
    
    print(f"\nTrain: {len(train_graphs)} graphs, Test: {len(test_graphs)} graphs")
    
    # Train and evaluate
    model = GraphHD(n_basis=1000)
    
    import time
    start = time.time()
    model.train(train_graphs, train_labels)
    train_time = time.time() - start
    
    start = time.time()
    predictions = model.predict(test_graphs)
    inference_time = time.time() - start
    
    accuracy = np.mean(predictions == test_labels)
    
    print(f"\nResults:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Train time: {train_time:.3f}s")
    print(f"  Inference time: {inference_time:.3f}s ({inference_time/len(test_graphs)*1000:.2f}ms/graph)")
