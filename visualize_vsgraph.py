#!/usr/bin/env python3
"""
VS-Graph vs GraphHD Results Visualization
"""
import os
import numpy as np
import matplotlib.pyplot as plt

# Results from our experiments
RESULTS = {
    'MUTAG': {
        'GraphHD':  {'acc': 81.46, 'std': 6.19, 'train': 0.25},
        'VS-Graph': {'acc': 83.54, 'std': 4.29, 'train': 0.16},
    },
    'PROTEINS': {
        'GraphHD':  {'acc': 71.97, 'std': 3.66, 'train': 22.66},
        'VS-Graph': {'acc': 72.25, 'std': 3.99, 'train': 3.47},
    },
}

PAPER_RESULTS = {
    'MUTAG':    {'GraphHD': 83.99, 'VS-Graph': 88.47},
    'PROTEINS': {'GraphHD': 71.97, 'VS-Graph': 73.29},
}

DATASETS = ['MUTAG', 'PROTEINS']
METHODS = ['GraphHD', 'VS-Graph']
COLORS = {'GraphHD': '#2ecc71', 'VS-Graph': '#9b59b6'}


def create_comparison_figure():
    """Create VS-Graph vs GraphHD comparison figure."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    
    x = np.arange(len(DATASETS))
    width = 0.35
    
    # Plot 1: Accuracy comparison
    ax1 = axes[0]
    for i, method in enumerate(METHODS):
        accs = [RESULTS[ds][method]['acc'] for ds in DATASETS]
        stds = [RESULTS[ds][method]['std'] for ds in DATASETS]
        bars = ax1.bar(x + i * width, accs, width, yerr=stds, 
                       label=method, color=COLORS[method], capsize=4,
                       edgecolor='black', linewidth=0.5)
        for bar, acc in zip(bars, accs):
            ax1.annotate(f'{acc:.1f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha='center', fontsize=10, fontweight='bold')
    
    ax1.set_ylabel('Accuracy (%)', fontsize=11)
    ax1.set_title('(a) Accuracy Comparison', fontsize=12, fontweight='bold')
    ax1.set_xticks(x + width/2)
    ax1.set_xticklabels(DATASETS, fontsize=11)
    ax1.set_ylim(0, 100)
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Plot 2: Training time comparison
    ax2 = axes[1]
    for i, method in enumerate(METHODS):
        times = [RESULTS[ds][method]['train'] for ds in DATASETS]
        bars = ax2.bar(x + i * width, times, width, label=method, 
                       color=COLORS[method], edgecolor='black', linewidth=0.5)
        for bar, t in zip(bars, times):
            ax2.annotate(f'{t:.2f}s', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha='center', fontsize=10)
    
    ax2.set_ylabel('Training Time (s)', fontsize=11)
    ax2.set_title('(b) Training Time', fontsize=12, fontweight='bold')
    ax2.set_xticks(x + width/2)
    ax2.set_xticklabels(DATASETS, fontsize=11)
    ax2.legend(loc='upper left', fontsize=10)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Plot 3: Speedup
    ax3 = axes[2]
    speedups = [RESULTS[ds]['GraphHD']['train'] / RESULTS[ds]['VS-Graph']['train'] for ds in DATASETS]
    bars = ax3.bar(DATASETS, speedups, color='#9b59b6', edgecolor='black', linewidth=0.5)
    for bar, s in zip(bars, speedups):
        ax3.annotate(f'{s:.1f}×', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha='center', fontsize=12, fontweight='bold')
    
    ax3.axhline(y=1, color='gray', linestyle='--', linewidth=1)
    ax3.set_ylabel('Speedup (VS-Graph faster)', fontsize=11)
    ax3.set_title('(c) VS-Graph Speed Advantage', fontsize=12, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.suptitle('VS-Graph vs GraphHD: Accuracy & Efficiency', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig


def main():
    os.makedirs('results', exist_ok=True)
    
    print("Generating VS-Graph comparison figure...")
    fig = create_comparison_figure()
    fig.savefig('results/vsgraph_comparison.png', dpi=150, bbox_inches='tight')
    print("  ✓ Saved: results/vsgraph_comparison.png")
    plt.close()
    
    # Print summary
    print("\n" + "=" * 60)
    print("VS-Graph vs GraphHD Summary")
    print("=" * 60)
    print(f"{'Dataset':<12} | {'Method':<10} | {'Accuracy':<18} | {'Train Time':<10}")
    print("-" * 60)
    for ds in DATASETS:
        for method in METHODS:
            r = RESULTS[ds][method]
            print(f"{ds:<12} | {method:<10} | {r['acc']:.2f}% ± {r['std']:.2f}% | {r['train']:.2f}s")
        print("-" * 60)
    
    print("\nKey Finding: VS-Graph is 6.5× faster on PROTEINS while maintaining accuracy!")


if __name__ == "__main__":
    main()
