#!/usr/bin/env python3
"""
VS-Graph vs GraphHD Comparison

Quick comparison of VS-Graph and GraphHD on MUTAG and PROTEINS datasets.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
from data_loader import load_dataset
from graphhd import GraphHD
from vsgraph import VSGraph
from evaluate import evaluate_model, print_results

# Datasets to test
DATASETS = ['MUTAG', 'PROTEINS']

# Paper reference values
PAPER_RESULTS = {
    'MUTAG': {'GraphHD': 83.99, 'VS-Graph': 88.47},
    'PROTEINS': {'GraphHD': 71.97, 'VS-Graph': 73.29},
}


def run_comparison():
    """Run VS-Graph vs GraphHD comparison."""
    print("=" * 70)
    print("VS-Graph vs GraphHD Comparison")
    print("=" * 70)
    
    all_results = {}
    
    for dataset in DATASETS:
        print(f"\n{'='*70}")
        print(f"Dataset: {dataset}")
        print(f"{'='*70}")
        
        # Load dataset
        graphs, labels = load_dataset(dataset)
        print(f"Loaded {len(graphs)} graphs, {len(np.unique(labels))} classes")
        
        all_results[dataset] = {}
        
        # Test GraphHD
        print(f"\n[GraphHD]")
        results_ghd = evaluate_model(
            GraphHD, graphs, labels,
            n_splits=10,
            model_kwargs={"n_basis": 1000}
        )
        all_results[dataset]['GraphHD'] = results_ghd
        
        # Test VS-Graph
        print(f"\n[VS-Graph]")
        results_vsg = evaluate_model(
            VSGraph, graphs, labels,
            n_splits=10,
            model_kwargs={"d": 8192, "k_hops": 3, "l_layers": 2, "alpha": 0.5}
        )
        all_results[dataset]['VS-Graph'] = results_vsg
    
    # Print final comparison table
    print("\n" + "=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)
    
    print(f"\n{'Dataset':<12} | {'Method':<12} | {'Ours':<18} | {'Paper':<10}")
    print("-" * 60)
    
    for dataset in DATASETS:
        for method in ['GraphHD', 'VS-Graph']:
            ours = all_results[dataset][method]
            paper = PAPER_RESULTS[dataset][method]
            
            acc_str = f"{ours['accuracy_mean']*100:.2f}% ± {ours['accuracy_std']*100:.2f}%"
            print(f"{dataset:<12} | {method:<12} | {acc_str:<18} | {paper:.2f}%")
        print("-" * 60)
    
    # Analysis
    print("\n" + "=" * 70)
    print("ANALYSIS")
    print("=" * 70)
    
    for dataset in DATASETS:
        ghd_acc = all_results[dataset]['GraphHD']['accuracy_mean'] * 100
        vsg_acc = all_results[dataset]['VS-Graph']['accuracy_mean'] * 100
        diff = vsg_acc - ghd_acc
        
        paper_ghd = PAPER_RESULTS[dataset]['GraphHD']
        paper_vsg = PAPER_RESULTS[dataset]['VS-Graph']
        paper_diff = paper_vsg - paper_ghd
        
        print(f"\n{dataset}:")
        print(f"  Ours:  VS-Graph ({vsg_acc:.1f}%) vs GraphHD ({ghd_acc:.1f}%) = {diff:+.1f}%")
        print(f"  Paper: VS-Graph ({paper_vsg:.1f}%) vs GraphHD ({paper_ghd:.1f}%) = {paper_diff:+.1f}%")
        
        if diff > 0:
            print(f"  ✓ VS-Graph improvement confirmed!")
        else:
            print(f"  ✗ VS-Graph did NOT improve over GraphHD")
    
    return all_results


if __name__ == "__main__":
    run_comparison()
