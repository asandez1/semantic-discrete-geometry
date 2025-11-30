# Discrete Geometric Analysis of Semantic Embedding Spaces

A cross-validated graph-based framework for analyzing semantic structure in embedding spaces.

## Key Finding

Geometric properties of semantic graphs are **embedding-invariant**: similarity metrics show **0.927 correlation** (95% CI: [0.915, 0.937], p < 0.001) across four different embedding models (BGE, MPNet, E5, MiniLM), proving these properties reflect semantic structure rather than algorithmic artifacts.

## Abstract

We present a discrete geometry framework for analyzing the structure of semantic embedding spaces through graph-based methods. Rather than treating embeddings as isolated points in continuous space, we construct k-nearest neighbor graphs and apply discrete differential geometry to reveal meaningful semantic structure.

Through rigorous null model testing with three independent families (random embeddings, label shuffling, and degree-preserving rewiring), we confirm this correlation is not due to chance (all p < 0.001).

## Results Summary

| Validation | Result |
|------------|--------|
| Cross-embedding correlation | 0.927 (95% CI: [0.915, 0.937]) |
| Path coherence improvement | +6.3% vs random walks (Cohen's d = 0.84) |
| Community alignment (NMI) | 0.554 |
| Intrinsic dimensionality | 37.4 ± 1.0 dimensions |

### Null Model Validation

| Null Model | Mean | Z-score | P-value |
|------------|------|---------|---------|
| Random Embeddings | 0.911 | 17.44 | < 0.001 |
| Label Shuffle | 0.479 | 145.34 | < 0.001 |
| Graph Rewiring | 0.144 | 152.38 | < 0.001 |

## Repository Structure

```
├── README.md
├── requirements.txt
├── LICENSE
├── paper/
│   └── paper_discrete_geometry.md    # Full paper manuscript
├── figures/
│   ├── figure1_cross_embedding_heatmap.png
│   ├── figure2_semantic_graph.png
│   ├── figure3_coherence_comparison.png
│   ├── null_distributions.png
│   ├── parameter_sensitivity_heatmap.png
│   └── parameter_robustness.png
├── experiments/
│   ├── null_model_test.py            # Three null model families
│   ├── statistical_tests.py          # Statistical validation
│   ├── parameter_sensitivity.py      # Robustness analysis
│   ├── create_figures.py             # Figure generation
│   └── run_all_experiments.py        # Master script
└── results/
    ├── null_model_results.json
    ├── parameter_sensitivity_results.json
    └── experiment_summary.json
```

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/semantic-discrete-geometry.git
cd semantic-discrete-geometry

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Run All Experiments

```bash
python experiments/run_all_experiments.py
```

### Run Individual Components

```bash
# Null model validation
python experiments/null_model_test.py

# Statistical tests
python experiments/statistical_tests.py

# Parameter sensitivity analysis
python experiments/parameter_sensitivity.py

# Generate figures
python experiments/create_figures.py
```

## Embedding Models Tested

1. **BAAI/bge-large-en-v1.5** (1024-dim) - Primary model
2. **sentence-transformers/all-mpnet-base-v2** (768-dim) - Different architecture
3. **intfloat/e5-large-v2** (1024-dim) - Different training objective
4. **all-MiniLM-L6-v2** (384-dim) - Smaller model

## Framework Components

- **Graph Construction**: k-NN graphs from embeddings
- **Graph Laplacian Analysis**: Intrinsic dimensionality estimation
- **Geodesic Paths**: Semantic navigation routes
- **Community Detection**: Louvain, spectral, greedy modularity
- **Centrality Measures**: Betweenness centrality for semantic hubs

## Citation

If you use this code or methodology, please cite:

```bibtex
@article{sandez2025discrete,
  title={Discrete Geometric Analysis of Semantic Embedding Spaces: A Cross-Validated Graph-Based Framework},
  author={Sandez, Ariel},
  year={2025}
}
```

## Author

**Ariel Sandez**
- ORCID: [0009-0004-7623-6287](https://orcid.org/0009-0004-7623-6287)
- LinkedIn: [linkedin.com/in/sandez](https://www.linkedin.com/in/sandez/)

## License

MIT License - see [LICENSE](LICENSE) for details.
