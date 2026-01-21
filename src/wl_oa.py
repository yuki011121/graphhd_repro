"""
WL-OA (Weisfeiler-Lehman Optimal Assignment) Kernel for graph classification.

Uses GraKeL library for efficient kernel computation.

Reference:
    Kriege et al., "On Valid Optimal Assignment Kernels and Applications to Graph Classification"
    NeurIPS 2016
    
This is one of the main baselines used in the GraphHD paper.
"""
import numpy as np
import networkx as nx
from typing import List
from sklearn.svm import SVC
from grakel import Graph as GrakelGraph
from grakel.kernels import WeisfeilerLehmanOptimalAssignment


class WLOA:
    """
    WL-OA Kernel classifier wrapper compatible with our evaluation framework.
    """
    
    def __init__(self, n_iterations: int = 5, normalize: bool = True):
        """
        Args:
            n_iterations: Number of WL iterations (h parameter)
            normalize: Whether to normalize the kernel matrix
        """
        self.n_iterations = n_iterations
        self.normalize = normalize
        self.kernel = None
        self.svm = SVC(kernel='precomputed', C=1.0)
        self.train_graphs_grakel = None
    
    def _nx_to_grakel(self, G: nx.Graph) -> GrakelGraph:
        """Convert NetworkX graph to GraKeL format."""
        # Create adjacency dict
        adj = {node: list(G.neighbors(node)) for node in G.nodes()}
        
        # Create node labels (use degree as label since we don't have node features)
        node_labels = {node: G.degree(node) for node in G.nodes()}
        
        return GrakelGraph(adj, node_labels=node_labels)
    
    def _convert_graphs(self, graphs: List[nx.Graph]) -> List[GrakelGraph]:
        """Convert list of NetworkX graphs to GraKeL format."""
        return [self._nx_to_grakel(G) for G in graphs]
    
    def train(self, graphs: List[nx.Graph], labels: np.ndarray, verbose: bool = False):
        """Train WL-OA kernel SVM classifier."""
        # Convert graphs to GraKeL format
        self.train_graphs_grakel = self._convert_graphs(graphs)
        self.train_labels = labels
        
        # Initialize kernel
        self.kernel = WeisfeilerLehmanOptimalAssignment(
            n_iter=self.n_iterations,
            normalize=self.normalize
        )
        
        # Compute training kernel matrix
        K_train = self.kernel.fit_transform(self.train_graphs_grakel)
        
        # Train SVM
        self.svm.fit(K_train, labels)
    
    def predict(self, graphs: List[nx.Graph], verbose: bool = False) -> np.ndarray:
        """Predict labels using WL-OA kernel SVM."""
        # Convert test graphs to GraKeL format
        test_graphs_grakel = self._convert_graphs(graphs)
        
        # Compute test kernel matrix
        K_test = self.kernel.transform(test_graphs_grakel)
        
        return self.svm.predict(K_test)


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
    
    # Train WL-OA
    print("\nTraining WL-OA...")
    model = WLOA(n_iterations=5)
    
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
