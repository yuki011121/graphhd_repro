#!/usr/bin/env python3
"""
GraphHD Full Reproduction Experiment

Reproduces the GraphHD paper (DATE 2022) results comparing:
- GraphHD (Hyperdimensional Computing)
- WL-OA (Weisfeiler-Lehman Optimal Assignment Kernel)
- GIN (Graph Isomorphism Network)

Datasets: MUTAG, ENZYMES, PROTEINS, PTC_FM

Reference:
    Nunes et al., "GraphHD: Efficient graph classification using hyperdimensional computing"
    DATE 2022
"""
import os
import sys
import json
import argparse
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import load_dataset, get_dataset_info
from graphhd import GraphHD
from wl_oa import WLOA
from gin import GIN
from evaluate import evaluate_model, print_results, format_results_table


# Method configurations
METHODS = {
    'GraphHD': {
        'class': GraphHD,
        'kwargs': {'n_basis': 1000}
    },
    'WL-OA': {
        'class': WLOA,
        'kwargs': {'n_iterations': 5}
    },
    'GIN': {
        'class': GIN,
        'kwargs': {'hidden_dim': 64, 'num_layers': 3, 'epochs': 100, 'lr': 0.01}
    }
}

# Datasets to evaluate
DATASETS = ['MUTAG', 'ENZYMES', 'PROTEINS', 'PTC_FM']


def run_single_experiment(dataset_name: str, method_name: str, n_splits: int = 10):
    """Run experiment for a single dataset and method."""
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name} | Method: {method_name}")
    print(f"{'='*60}")
    
    # Load dataset
    graphs, labels = load_dataset(dataset_name)
    print(f"Loaded {len(graphs)} graphs, {len(np.unique(labels))} classes")
    
    # Get method config
    method_config = METHODS[method_name]
    
    # Run evaluation
    results = evaluate_model(
        method_config['class'],
        graphs,
        labels,
        n_splits=n_splits,
        model_kwargs=method_config['kwargs'],
        verbose=True
    )
    
    return results


def run_full_experiment(datasets: list = None, methods: list = None, n_splits: int = 10):
    """
    Run full comparison experiment across multiple datasets and methods.
    
    Args:
        datasets: List of dataset names (default: all 4)
        methods: List of method names (default: all 3)
        n_splits: Number of CV folds
        
    Returns:
        Dictionary of results: {dataset: {method: results}}
    """
    if datasets is None:
        datasets = DATASETS
    if methods is None:
        methods = list(METHODS.keys())
    
    print("=" * 70)
    print("GraphHD Full Reproduction Experiment")
    print("=" * 70)
    print(f"Datasets: {', '.join(datasets)}")
    print(f"Methods:  {', '.join(methods)}")
    print(f"Evaluation: {n_splits}-fold Cross-Validation")
    print("=" * 70)
    
    all_results = {}
    
    for dataset in datasets:
        all_results[dataset] = {}
        
        # Load and show dataset info
        info = get_dataset_info(dataset)
        print(f"\n[Dataset: {dataset}]")
        print(f"  Graphs: {info['num_graphs']}, Classes: {info['num_classes']}")
        print(f"  Avg nodes: {info['avg_nodes']:.1f}, Avg edges: {info['avg_edges']:.1f}")
        
        for method in methods:
            try:
                results = run_single_experiment(dataset, method, n_splits)
                all_results[dataset][method] = results
                
                # Print summary
                acc = results['accuracy_mean'] * 100
                std = results['accuracy_std'] * 100
                train_t = results['train_time_mean']
                infer_t = results['inference_time_per_graph_mean'] * 1000
                print(f"  => {method}: {acc:.2f}% ± {std:.2f}%, Train: {train_t:.2f}s, Infer: {infer_t:.2f}ms/graph")
                
            except Exception as e:
                print(f"  => {method}: FAILED - {e}")
                all_results[dataset][method] = None
    
    return all_results


def save_results(all_results: dict, output_dir: str = "results"):
    """Save results to JSON and generate plots."""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Prepare JSON-serializable results
    json_results = {
        "timestamp": timestamp,
        "datasets": {},
    }
    
    for dataset, methods_results in all_results.items():
        json_results["datasets"][dataset] = {}
        for method, results in methods_results.items():
            if results is not None:
                json_results["datasets"][dataset][method] = {
                    "accuracy_mean": float(results["accuracy_mean"]),
                    "accuracy_std": float(results["accuracy_std"]),
                    "train_time_mean": float(results["train_time_mean"]),
                    "inference_time_per_graph_mean": float(results["inference_time_per_graph_mean"]),
                }
    
    # Save JSON
    json_file = os.path.join(output_dir, f"full_results_{timestamp}.json")
    with open(json_file, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"\nResults saved to: {json_file}")
    
    # Generate comparison plot
    create_comparison_plot(all_results, output_dir, timestamp)
    
    return json_file


def create_comparison_plot(all_results: dict, output_dir: str, timestamp: str):
    """Create a comprehensive comparison plot."""
    datasets = list(all_results.keys())
    methods = list(METHODS.keys())
    n_datasets = len(datasets)
    n_methods = len(methods)
    
    # Colors for methods
    colors = {'GraphHD': '#2ecc71', 'WL-OA': '#3498db', 'GIN': '#e74c3c'}
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Accuracy comparison
    ax1 = axes[0]
    x = np.arange(n_datasets)
    width = 0.25
    
    for i, method in enumerate(methods):
        accs = []
        stds = []
        for dataset in datasets:
            if all_results[dataset].get(method) is not None:
                accs.append(all_results[dataset][method]['accuracy_mean'] * 100)
                stds.append(all_results[dataset][method]['accuracy_std'] * 100)
            else:
                accs.append(0)
                stds.append(0)
        
        bars = ax1.bar(x + i * width, accs, width, yerr=stds, 
                       label=method, color=colors[method], capsize=3)
    
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Accuracy Comparison (10-fold CV)', fontsize=14)
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(datasets, fontsize=11)
    ax1.legend(loc='lower right')
    ax1.set_ylim(0, 100)
    ax1.grid(axis='y', alpha=0.3)
    
    # Plot 2: Training time comparison
    ax2 = axes[1]
    
    for i, method in enumerate(methods):
        times = []
        for dataset in datasets:
            if all_results[dataset].get(method) is not None:
                times.append(all_results[dataset][method]['train_time_mean'])
            else:
                times.append(0)
        
        ax2.bar(x + i * width, times, width, label=method, color=colors[method])
    
    ax2.set_ylabel('Training Time (s)', fontsize=12)
    ax2.set_title('Training Time Comparison (per fold)', fontsize=14)
    ax2.set_xticks(x + width)
    ax2.set_xticklabels(datasets, fontsize=11)
    ax2.legend(loc='upper left')
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    plot_file = os.path.join(output_dir, f"full_comparison_{timestamp}.png")
    plt.savefig(plot_file, dpi=150)
    print(f"Plot saved to: {plot_file}")
    plt.close()


def print_final_table(all_results: dict):
    """Print final results in paper format."""
    print("\n" + "=" * 80)
    print("FINAL RESULTS TABLE (Paper Format)")
    print("=" * 80)
    print(format_results_table(all_results))
    print("=" * 80)
    
    # Also print reference values from paper
    print("\nReference values from GraphHD paper (DATE 2022):")
    print("-" * 50)
    print("Dataset   | GraphHD | WL-OA  | GIN")
    print("-" * 50)
    print("MUTAG     | 85.1%   | 84.5%  | 89.0%")
    print("ENZYMES   | 52.5%   | 59.9%  | 50.0%")
    print("PROTEINS  | 72.9%   | 75.3%  | 73.3%")
    print("PTC       | 59.9%   | 63.6%  | 57.8%")
    print("-" * 50)


def main():
    parser = argparse.ArgumentParser(description='GraphHD Full Reproduction Experiment')
    parser.add_argument('--datasets', type=str, nargs='+', default=None,
                        help='Datasets to test (default: MUTAG ENZYMES PROTEINS PTC_FM)')
    parser.add_argument('--methods', type=str, nargs='+', default=None,
                        help='Methods to test (default: GraphHD WL-OA GIN)')
    parser.add_argument('--folds', type=int, default=10,
                        help='Number of CV folds (default: 10)')
    parser.add_argument('--no-save', action='store_true',
                        help='Do not save results to file')
    
    args = parser.parse_args()
    
    # Run experiment
    all_results = run_full_experiment(
        datasets=args.datasets,
        methods=args.methods,
        n_splits=args.folds
    )
    
    # Print final table
    print_final_table(all_results)
    
    # Save results
    if not args.no_save:
        save_results(all_results)


if __name__ == "__main__":
    main()
