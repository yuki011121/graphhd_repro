"""
Evaluation framework for graph classification methods.
Implements 10-fold cross-validation as used in the GraphHD paper.
"""
import time
import numpy as np
from typing import List, Dict, Any, Protocol
from sklearn.model_selection import StratifiedKFold
import networkx as nx


class GraphClassifier(Protocol):
    """Protocol for graph classification models."""
    
    def train(self, graphs: List[nx.Graph], labels: np.ndarray, verbose: bool = False) -> None:
        """Train the classifier."""
        ...
    
    def predict(self, graphs: List[nx.Graph], verbose: bool = False) -> np.ndarray:
        """Predict labels for graphs."""
        ...


def evaluate_model(
    model_class,
    graphs: List[nx.Graph],
    labels: np.ndarray,
    n_splits: int = 10,
    random_state: int = 42,
    model_kwargs: Dict[str, Any] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Evaluate a graph classification model using stratified k-fold CV.
    
    Args:
        model_class: Class of the model to evaluate
        graphs: List of NetworkX graphs
        labels: Array of class labels
        n_splits: Number of CV folds (default: 10)
        random_state: Random seed for reproducibility
        model_kwargs: Keyword arguments for model initialization
        verbose: Print progress
        
    Returns:
        Dictionary with evaluation results:
        - accuracy_mean: Mean accuracy across folds
        - accuracy_std: Standard deviation of accuracy
        - accuracies: List of per-fold accuracies
        - train_time_mean: Mean training time (seconds)
        - inference_time_mean: Mean inference time per graph (seconds)
    """
    if model_kwargs is None:
        model_kwargs = {}
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    accuracies = []
    train_times = []
    inference_times_per_graph = []
    
    graphs_array = np.array(graphs, dtype=object)
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(graphs_array, labels)):
        if verbose:
            print(f"  Fold {fold + 1}/{n_splits}...", end=" ", flush=True)
        
        # Split data
        train_graphs = [graphs[i] for i in train_idx]
        test_graphs = [graphs[i] for i in test_idx]
        train_labels = labels[train_idx]
        test_labels = labels[test_idx]
        
        # Train
        model = model_class(**model_kwargs)
        start = time.time()
        model.train(train_graphs, train_labels, verbose=False)
        train_time = time.time() - start
        train_times.append(train_time)
        
        # Inference - measure per graph
        start = time.time()
        predictions = model.predict(test_graphs, verbose=False)
        inference_time = time.time() - start
        inference_times_per_graph.append(inference_time / len(test_graphs))
        
        # Evaluate
        accuracy = np.mean(predictions == test_labels)
        accuracies.append(accuracy)
        
        if verbose:
            print(f"Acc: {accuracy:.4f}, Train: {train_time:.2f}s, Infer: {inference_time*1000:.1f}ms")
    
    results = {
        "accuracy_mean": np.mean(accuracies),
        "accuracy_std": np.std(accuracies),
        "accuracies": accuracies,
        "train_time_mean": np.mean(train_times),
        "train_time_std": np.std(train_times),
        "train_time_total": np.sum(train_times),
        "inference_time_per_graph_mean": np.mean(inference_times_per_graph),
        "inference_time_per_graph_std": np.std(inference_times_per_graph),
    }
    
    return results


def print_results(results: Dict[str, Any], method_name: str = "Method"):
    """Pretty print evaluation results."""
    print(f"\n{'='*60}")
    print(f"Results for {method_name}")
    print(f"{'='*60}")
    print(f"Accuracy:   {results['accuracy_mean']*100:.2f}% ± {results['accuracy_std']*100:.2f}%")
    print(f"Train time: {results['train_time_mean']:.3f}s ± {results['train_time_std']:.3f}s (per fold)")
    print(f"Inference:  {results['inference_time_per_graph_mean']*1000:.3f}ms ± {results['inference_time_per_graph_std']*1000:.3f}ms (per graph)")
    print(f"{'='*60}")


def format_results_table(all_results: Dict[str, Dict[str, Dict[str, Any]]]) -> str:
    """
    Format results as a paper-style table.
    
    Args:
        all_results: {dataset: {method: results}}
        
    Returns:
        Formatted table string
    """
    # Get all datasets and methods
    datasets = list(all_results.keys())
    methods = list(all_results[datasets[0]].keys()) if datasets else []
    
    # Header
    lines = []
    header = f"{'Dataset':<12} | {'Method':<10} | {'Accuracy':<18} | {'Train (s)':<12} | {'Infer (ms)':<12}"
    lines.append(header)
    lines.append("-" * len(header))
    
    for dataset in datasets:
        for i, method in enumerate(methods):
            results = all_results[dataset].get(method)
            
            ds_name = dataset if i == 0 else ""
            
            # Handle None results (failed experiments)
            if results is None:
                acc = "FAILED"
                train = "-"
                infer = "-"
            else:
                acc = f"{results['accuracy_mean']*100:.2f}% ± {results['accuracy_std']*100:.2f}%"
                train = f"{results['train_time_mean']:.3f}"
                infer = f"{results['inference_time_per_graph_mean']*1000:.3f}"
            
            lines.append(f"{ds_name:<12} | {method:<10} | {acc:<18} | {train:<12} | {infer:<12}")
        
        if dataset != datasets[-1]:
            lines.append("-" * len(header))
    
    return "\n".join(lines)


if __name__ == "__main__":
    from data_loader import load_dataset
    from graphhd import GraphHD
    
    print("Loading MUTAG dataset...")
    graphs, labels = load_dataset("MUTAG")
    print(f"Loaded {len(graphs)} graphs with {len(np.unique(labels))} classes\n")
    
    print("Running 10-fold CV for GraphHD...")
    results = evaluate_model(
        GraphHD,
        graphs,
        labels,
        n_splits=10,
        model_kwargs={"n_basis": 1000}
    )
    
    print_results(results, "GraphHD")
