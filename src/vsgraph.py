"""
VS-Graph: Vector Symbolic Graph Classification

A improved hyperdimensional computing approach for graph classification
that uses Spike Diffusion and Associative Message Passing.

Key improvements over GraphHD:
1. Spike Diffusion: Multi-hop propagation for node ranking (replaces PageRank)
2. Associative Message Passing: L-layer OR aggregation with residual connections
3. Mean Pooling: Graph-level readout (replaces Majority bundling)
"""
import numpy as np
import networkx as nx
from typing import List
from tqdm import tqdm


class VSGraph:
    """
    VS-Graph encoder and classifier for graph classification.
    """
    
    def __init__(self, d: int = 8192, k_hops: int = 3, l_layers: int = 2, alpha: float = 0.5):
        """
        Initialize VS-Graph.
        
        Args:
            d: Hypervector dimensionality
            k_hops: Number of spike diffusion hops
            l_layers: Number of message passing layers
            alpha: Residual blend factor (0-1)
        """
        self.d = d
        self.k_hops = k_hops
        self.l_layers = l_layers
        self.alpha = alpha
        self.basis_memory = None
        self.prototypes = {}
    
    def _init_basis_memory(self, max_rank: int):
        """Create random binary hypervectors for each rank."""
        if self.basis_memory is None or len(self.basis_memory) < max_rank:
            self.basis_memory = (np.random.rand(max(max_rank, 1000), self.d) > 0.5).astype(np.float32)
    
    def spike_diffusion(self, G: nx.Graph) -> np.ndarray:
        """
        Spike Diffusion: Multi-hop propagation for node ranking.
        
        Replaces PageRank with a simpler propagation mechanism:
        1. Initialize unit spikes at all nodes
        2. Propagate spikes for K hops
        3. Rank nodes by accumulated spike responses
        
        Args:
            G: NetworkX graph
            
        Returns:
            ranks: Array of node ranks (0 = highest spike response)
        """
        nodes = list(G.nodes())
        n_nodes = len(nodes)
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        
        # Build adjacency matrix
        adj = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        for u, v in G.edges():
            i, j = node_to_idx[u], node_to_idx[v]
            adj[i, j] = 1
            adj[j, i] = 1  # Undirected
        
        # Normalize adjacency (row-wise)
        row_sums = adj.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # Avoid division by zero
        adj_norm = adj / row_sums
        
        # Initialize unit spikes
        spikes = np.ones(n_nodes, dtype=np.float32)
        
        # Propagate spikes for K hops
        for _ in range(self.k_hops):
            spikes = adj_norm @ spikes + spikes  # Add self-loop
        
        # Rank nodes by spike response (descending)
        ranks = np.argsort(np.argsort(-spikes))
        
        return ranks, nodes, adj
    
    def associative_message_passing(self, node_hvs: np.ndarray, adj: np.ndarray) -> np.ndarray:
        """
        Associative Message Passing: L-layer OR aggregation with residual.
        
        For each layer:
        1. Aggregate neighbor hypervectors using logical OR
        2. Blend with previous representation using residual connection
        
        Args:
            node_hvs: N x D initial node hypervectors
            adj: N x N adjacency matrix
            
        Returns:
            Updated N x D node hypervectors
        """
        h = node_hvs.copy()
        
        for _ in range(self.l_layers):
            messages = np.zeros_like(h)
            
            for i in range(len(h)):
                # Find neighbors
                neighbors = np.where(adj[i] > 0)[0]
                
                if len(neighbors) > 0:
                    # Logical OR across all neighbors (approximate with max for float)
                    neighbor_hvs = h[neighbors]
                    messages[i] = np.max(neighbor_hvs, axis=0)
            
            # Residual connection with blend factor
            h = self.alpha * h + (1 - self.alpha) * messages
            
            # Binarize (threshold at 0.5)
            h = (h > 0.5).astype(np.float32)
        
        return h
    
    def encode_graph(self, G: nx.Graph) -> np.ndarray:
        """
        Encode a graph into a hypervector using VS-Graph algorithm.
        
        Steps:
        1. Spike Diffusion to rank nodes
        2. Map ranks to basis hypervectors
        3. Associative Message Passing
        4. Mean pooling for graph-level readout
        
        Args:
            G: NetworkX graph
            
        Returns:
            Graph hypervector (D-dimensional)
        """
        n_nodes = G.number_of_nodes()
        
        if n_nodes == 0:
            return np.random.rand(self.d).astype(np.float32)
        
        # Step 1: Spike Diffusion
        ranks, nodes, adj = self.spike_diffusion(G)
        
        # Step 2: Initialize basis memory and map ranks to hypervectors
        self._init_basis_memory(n_nodes)
        node_hvs = self.basis_memory[ranks % len(self.basis_memory)]
        
        # Step 3: Associative Message Passing
        if n_nodes > 1 and adj.sum() > 0:
            node_hvs = self.associative_message_passing(node_hvs, adj)
        
        # Step 4: Mean pooling
        graph_hv = np.mean(node_hvs, axis=0)
        
        return graph_hv
    
    def train(self, graphs: List[nx.Graph], labels: np.ndarray, verbose: bool = True):
        """
        Train VS-Graph classifier.
        
        Constructs class prototypes by averaging normalized graph hypervectors.
        
        Args:
            graphs: List of NetworkX graphs
            labels: Array of class labels
            verbose: Show progress bar
        """
        self.prototypes = {}
        
        # Encode all graphs
        iterator = tqdm(graphs, desc="Encoding graphs") if verbose else graphs
        graph_hvs = np.array([self.encode_graph(G) for G in iterator])
        
        # Normalize embeddings
        norms = np.linalg.norm(graph_hvs, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        graph_hvs = graph_hvs / norms
        
        # Build class prototypes
        for c in np.unique(labels):
            class_mask = (labels == c)
            class_hvs = graph_hvs[class_mask]
            
            # Average and normalize
            prototype = np.mean(class_hvs, axis=0)
            norm = np.linalg.norm(prototype)
            if norm > 0:
                prototype = prototype / norm
            
            self.prototypes[int(c)] = prototype
    
    def predict(self, graphs: List[nx.Graph], verbose: bool = False) -> np.ndarray:
        """
        Predict class labels for graphs.
        
        Args:
            graphs: List of NetworkX graphs
            verbose: Show progress bar
            
        Returns:
            Predicted labels
        """
        if not self.prototypes:
            raise RuntimeError("Model not trained. Call train() first.")
        
        predictions = []
        iterator = tqdm(graphs, desc="Predicting") if verbose else graphs
        
        for G in iterator:
            # Encode graph
            hv = self.encode_graph(G)
            
            # Normalize
            norm = np.linalg.norm(hv)
            if norm > 0:
                hv = hv / norm
            
            # Find nearest prototype by cosine similarity
            best_class = None
            best_sim = -np.inf
            
            for c, proto in self.prototypes.items():
                sim = np.dot(hv, proto)
                if sim > best_sim:
                    best_sim = sim
                    best_class = c
            
            predictions.append(best_class)
        
        return np.array(predictions)


if __name__ == "__main__":
    from data_loader import load_dataset
    import time
    
    print("Loading MUTAG dataset...")
    graphs, labels = load_dataset("MUTAG")
    
    # Simple train/test split
    n_train = int(0.8 * len(graphs))
    train_graphs, test_graphs = graphs[:n_train], graphs[n_train:]
    train_labels, test_labels = labels[:n_train], labels[n_train:]
    
    print(f"Train: {len(train_graphs)}, Test: {len(test_graphs)}")
    
    # Train VS-Graph
    print("\nTraining VS-Graph...")
    model = VSGraph(d=8192, k_hops=3, l_layers=2, alpha=0.5)
    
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
