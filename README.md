# GraphHD Reproduction

Reproduction of **GraphHD: Efficient Graph Classification using Hyperdimensional Computing** (DATE 2022).

## Paper Reference

```bibtex
@inproceedings{nunes2022graphhd,
  title={GraphHD: Efficient graph classification using hyperdimensional computing},
  author={Nunes, Igor and Heddes, Mike and Givargis, Tony and Nicolau, Alexandru and Veidenbaum, Alex},
  booktitle={Design, Automation and Test in Europe Conference (DATE)},
  year={2022}
}
```

## Overview

This repository implements and evaluates GraphHD against two baselines:
- **GraphHD**: Hyperdimensional computing approach using PageRank-based graph encoding
- **WL-OA**: Weisfeiler-Lehman Optimal Assignment Kernel
- **GIN**: Graph Isomorphism Network

## Results

### Accuracy Comparison (10-fold CV)

| Dataset | GraphHD | WL-OA | GIN | Paper GraphHD |
|---------|---------|-------|-----|---------------|
| MUTAG | 80.9% ± 6.6% | 86.2% ± 4.2% | 87.2% ± 6.1% | 85.1% |
| ENZYMES | 40.0% ± 5.8% | 41.0% ± 6.3% | 16.7%* | 52.5% |
| PROTEINS | 72.3% ± 4.3% | 73.4% ± 4.8% | 66.5% ± 6.1% | 72.9% |
| PTC_FM | 57.6% ± 4.3% | 60.8% ± 6.9% | 58.5% ± 3.5% | 59.9% |

*GIN on ENZYMES failed to learn (only degree features used)

### Training Time Comparison

| Dataset | GraphHD | WL-OA | GIN |
|---------|---------|-------|-----|
| MUTAG | 0.24s | 0.13s | 1.39s |
| ENZYMES | 5.28s | 6.76s | 4.86s |
| PROTEINS | **22.73s** | 82.26s | 9.77s |
| PTC_FM | 0.42s | 0.53s | 2.53s |

GraphHD is **3.6x faster** than WL-OA on PROTEINS dataset.

![Results](results/comprehensive_results.png)

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/graphhd-reproduction.git
cd graphhd-reproduction

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run Experiments

```bash
# Run full experiment (all datasets, all methods)
python main.py

# Run specific dataset/method
python main.py --datasets MUTAG PROTEINS --methods GraphHD GIN

# Generate visualizations
python visualize_results.py
```

## Project Structure

```
├── src/
│   ├── graphhd.py      # GraphHD implementation
│   ├── wl_oa.py        # WL-OA kernel (GraKeL)
│   ├── gin.py          # GIN model (PyTorch Geometric)
│   ├── data_loader.py  # TUDataset loader
│   └── evaluate.py     # 10-fold CV evaluation
├── results/            # Result figures
├── main.py             # Main experiment script
├── visualize_results.py # Visualization script
└── requirements.txt
```

## Key Findings

1. **Accuracy**: GraphHD achieves comparable accuracy to baselines (avg. ~5% difference from paper)
2. **Efficiency**: GraphHD's training speed advantage confirmed on larger graphs (3.6x faster than WL-OA on PROTEINS)
3. **Limitations**: Implementation details (dimension, PageRank params) affect results

## Dependencies

- Python 3.10+
- PyTorch
- PyTorch Geometric
- GraKeL
- NetworkX
- scikit-learn

## Acknowledgments

- [PyBHV](https://github.com/Adam-Vandervorst/PyBHV) - Hyperdimensional computing library
- [GraKeL](https://ysig.github.io/GraKeL/) - Graph kernel library
- [TUDataset](https://chrsmrrs.github.io/datasets/) - Graph classification benchmarks
