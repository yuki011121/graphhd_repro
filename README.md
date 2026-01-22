# GraphHD Reproduction

Reproduction of **GraphHD: Efficient Graph Classification using Hyperdimensional Computing** (DATE 2022), plus comparison with **VS-Graph**, an improved HD method.

## Paper References

```bibtex
@inproceedings{nunes2022graphhd,
  title={GraphHD: Efficient graph classification using hyperdimensional computing},
  author={Nunes, Igor and Heddes, Mike and Givargis, Tony and Nicolau, Alexandru and Veidenbaum, Alex},
  booktitle={Design, Automation and Test in Europe Conference (DATE)},
  year={2022}
}
```

## Overview

This repository implements and evaluates:
- **GraphHD**: Hyperdimensional computing with PageRank-based graph encoding
- **VS-Graph**: Improved HD method using Spike Diffusion + Message Passing
- **WL-OA**: Weisfeiler-Lehman Optimal Assignment Kernel (baseline)
- **GIN**: Graph Isomorphism Network (baseline)

## Results

### GraphHD vs Baselines (10-fold CV)

| Dataset | GraphHD | WL-OA | GIN | Paper GraphHD |
|---------|---------|-------|-----|---------------|
| MUTAG | 80.9% ± 6.6% | 86.2% ± 4.2% | 87.2% ± 6.1% | 85.1% |
| ENZYMES | 40.0% ± 5.8% | 41.0% ± 6.3% | 16.7%* | 52.5% |
| PROTEINS | 72.3% ± 4.3% | 73.4% ± 4.8% | 66.5% ± 6.1% | 72.9% |
| PTC_FM | 57.6% ± 4.3% | 60.8% ± 6.9% | 58.5% ± 3.5% | 59.9% |

*GIN on ENZYMES failed to learn (only degree features used)

![Results](results/comprehensive_results.png)

---

## VS-Graph: Improved HD Method

VS-Graph improves GraphHD by replacing PageRank with **Spike Diffusion** and adding **Associative Message Passing**.

### VS-Graph vs GraphHD Comparison

| Dataset | GraphHD | VS-Graph | Improvement | Paper Claims |
|---------|---------|----------|-------------|--------------|
| MUTAG | 81.5% ± 6.2% | **83.5% ± 4.3%** | +2.1% ✓ | +4.5% |
| PROTEINS | 72.0% ± 3.7% | **72.2% ± 4.0%** | +0.3% ✓ | +1.3% |

### Training Time (Key Advantage!)

| Dataset | GraphHD | VS-Graph | Speedup |
|---------|---------|----------|---------|
| MUTAG | 0.25s | 0.16s | 1.6× |
| PROTEINS | 22.66s | **3.47s** | **6.5×** |

**VS-Graph is 6.5× faster than GraphHD on PROTEINS** while maintaining accuracy!

![VS-Graph Comparison](results/vsgraph_comparison.png)

---

## Quick Start

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/graphhd-reproduction.git
cd graphhd-reproduction

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run Experiments

```bash
# GraphHD vs baselines
python main.py

# VS-Graph vs GraphHD
python compare_vsgraph.py

# Generate visualizations
python visualize_results.py
python visualize_vsgraph.py
```

## Project Structure

```
├── src/
│   ├── graphhd.py      # GraphHD implementation
│   ├── vsgraph.py      # VS-Graph implementation (NEW)
│   ├── wl_oa.py        # WL-OA kernel
│   ├── gin.py          # GIN model
│   ├── data_loader.py  # TUDataset loader
│   └── evaluate.py     # 10-fold CV evaluation
├── results/            # Result figures
├── main.py             # GraphHD experiment
├── compare_vsgraph.py  # VS-Graph comparison (NEW)
└── requirements.txt
```

## Key Findings

1. **GraphHD Reproduction**: ~5% lower accuracy than paper, but trends consistent
2. **VS-Graph Improvement**: Confirmed +2% accuracy gain over GraphHD
3. **VS-Graph Efficiency**: **6.5× faster** training than GraphHD on large graphs
4. **Implementation matters**: Dimension, parameters significantly affect results

## Dependencies

- Python 3.10+
- PyTorch, PyTorch Geometric
- GraKeL, NetworkX, scikit-learn

## Acknowledgments

- [PyBHV](https://github.com/Adam-Vandervorst/PyBHV) - Hyperdimensional computing library
- [GraKeL](https://ysig.github.io/GraKeL/) - Graph kernel library
- [TUDataset](https://chrsmrrs.github.io/datasets/) - Graph classification benchmarks
