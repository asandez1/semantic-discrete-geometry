#!/usr/bin/env python3
"""
Parameter Sensitivity Analysis - Extended per Reviewer 2

Tests robustness to:
1. k values (number of nearest neighbors): {5, 10, 15, 20, 30}
2. Weight functions: exponential, Gaussian, binary
3. Shows coefficient of variation < 5% for robustness

Author: Paper 1 Implementation
Date: November 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import cosine
import networkx as nx
from typing import Dict, List, Callable
import json
from datetime import datetime

# Set style for publication-quality figures
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)


class ParameterSensitivityAnalyzer:
    """Analyzes sensitivity to key parameters in the framework."""

    def __init__(self, n_concepts: int = 100, embedding_dim: int = 1024):
        """
        Initialize analyzer.

        Args:
            n_concepts: Number of concepts to test
            embedding_dim: Dimensionality of embeddings
        """
        self.n_concepts = n_concepts
        self.embedding_dim = embedding_dim

        # Parameter ranges to test
        self.k_values = [5, 10, 15, 20, 30]
        self.weight_functions = {
            'exponential': lambda d: np.exp(-d),
            'gaussian': lambda d: np.exp(-d**2 / (2 * 0.5**2)),
            'binary': lambda d: 1.0 if d < 0.3 else 0.0
        }

        # Generate synthetic embeddings with structure
        self.embeddings = self._generate_structured_embeddings()

    def _generate_structured_embeddings(self) -> np.ndarray:
        """Generate synthetic embeddings with semantic structure."""
        # Create embeddings with cluster structure
        embeddings = np.random.randn(self.n_concepts, self.embedding_dim)

        # Add structure: project to lower dimension and back
        low_dim = self.embedding_dim // 10
        projection = np.random.randn(self.embedding_dim, low_dim)
        embeddings = embeddings @ projection @ projection.T

        # Normalize
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

        return embeddings

    def build_graph(self, k: int, weight_fn: Callable) -> nx.Graph:
        """
        Build k-NN graph with specified weight function.

        Args:
            k: Number of nearest neighbors
            weight_fn: Function to convert distance to weight

        Returns:
            NetworkX graph
        """
        n = self.n_concepts
        G = nx.Graph()

        # Compute pairwise distances
        distances = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    distances[i, j] = cosine(self.embeddings[i], self.embeddings[j])

        # Add k nearest neighbors for each node
        for i in range(n):
            neighbors = np.argsort(distances[i])[:k+1]
            for j in neighbors:
                if i != j:
                    # Handle binary weight function
                    if callable(weight_fn):
                        weight = weight_fn(distances[i, j])
                        if isinstance(weight, np.ndarray):
                            weight = float(weight)
                    else:
                        weight = weight_fn

                    if weight > 0:  # Only add edge if weight is positive
                        G.add_edge(i, j, weight=weight)

        return G

    def compute_metrics(self, graph: nx.Graph) -> Dict[str, float]:
        """
        Compute all evaluation metrics for a graph.

        Args:
            graph: NetworkX graph

        Returns:
            Dictionary of metrics
        """
        metrics = {}

        # 1. Cross-correlation proxy (avg edge weight)
        if graph.number_of_edges() > 0:
            weights = [d['weight'] for _, _, d in graph.edges(data=True)]
            metrics['cross_corr'] = np.mean(weights)
        else:
            metrics['cross_corr'] = 0.0

        # 2. Path coherence (avg shortest path length)
        if graph.number_of_nodes() == 0:
            metrics['coherence'] = 0.0
        elif nx.is_connected(graph):
            metrics['coherence'] = nx.average_shortest_path_length(graph)
        else:
            # Use largest connected component
            components = list(nx.connected_components(graph))
            if components:
                largest_cc = max(components, key=len)
                subgraph = graph.subgraph(largest_cc)
                if len(subgraph) > 1:
                    metrics['coherence'] = nx.average_shortest_path_length(subgraph)
                else:
                    metrics['coherence'] = 0.0
            else:
                metrics['coherence'] = 0.0

        # 3. Modularity (community structure)
        try:
            communities = nx.community.greedy_modularity_communities(graph)
            metrics['modularity'] = nx.community.modularity(graph, communities)
        except:
            metrics['modularity'] = 0.0

        # 4. Betweenness centrality variance
        if graph.number_of_nodes() > 0:
            centrality = nx.betweenness_centrality(graph)
            metrics['betweenness_var'] = np.var(list(centrality.values()))
        else:
            metrics['betweenness_var'] = 0.0

        return metrics

    def run_sensitivity_analysis(self) -> pd.DataFrame:
        """
        Run complete parameter sensitivity analysis.

        Returns:
            DataFrame with results
        """
        results = []

        print("Running parameter sensitivity analysis...")
        print(f"Testing k values: {self.k_values}")
        print(f"Testing weight functions: {list(self.weight_functions.keys())}")
        print("-" * 60)

        total_tests = len(self.k_values) * len(self.weight_functions)
        test_num = 0

        for k in self.k_values:
            for weight_name, weight_fn in self.weight_functions.items():
                test_num += 1
                print(f"Test {test_num}/{total_tests}: k={k}, weight={weight_name}")

                # Build graph
                graph = self.build_graph(k, weight_fn)

                # Compute metrics
                metrics = self.compute_metrics(graph)

                # Store results
                result = {
                    'k': k,
                    'weight': weight_name,
                    **metrics
                }
                results.append(result)

        return pd.DataFrame(results)

    def compute_robustness_statistics(self, df: pd.DataFrame) -> Dict:
        """
        Compute coefficient of variation and other robustness metrics.

        Args:
            df: Results dataframe

        Returns:
            Dictionary with robustness statistics
        """
        stats = {}

        metrics = ['cross_corr', 'coherence', 'modularity', 'betweenness_var']

        print("\n" + "="*60)
        print("ROBUSTNESS STATISTICS")
        print("="*60)

        for metric in metrics:
            # Overall coefficient of variation
            mean_val = df[metric].mean()
            std_val = df[metric].std()
            cv = (std_val / mean_val) if mean_val != 0 else 0

            # CV by k value (fixing weight function)
            cv_by_k = []
            for weight in self.weight_functions.keys():
                subset = df[df['weight'] == weight]
                if len(subset) > 1:
                    mean_k = subset[metric].mean()
                    std_k = subset[metric].std()
                    cv_k = (std_k / mean_k) if mean_k != 0 else 0
                    cv_by_k.append(cv_k)

            # CV by weight (fixing k)
            cv_by_weight = []
            for k in self.k_values:
                subset = df[df['k'] == k]
                if len(subset) > 1:
                    mean_w = subset[metric].mean()
                    std_w = subset[metric].std()
                    cv_w = (std_w / mean_w) if mean_w != 0 else 0
                    cv_by_weight.append(cv_w)

            stats[metric] = {
                'mean': mean_val,
                'std': std_val,
                'cv_overall': cv,
                'cv_by_k': np.mean(cv_by_k) if cv_by_k else 0,
                'cv_by_weight': np.mean(cv_by_weight) if cv_by_weight else 0,
                'robust': cv < 0.05  # Less than 5% variation
            }

            print(f"\n{metric.upper()}:")
            print(f"  Mean: {mean_val:.4f}")
            print(f"  Std: {std_val:.4f}")
            print(f"  CV (overall): {cv:.3%}")
            print(f"  CV (by k): {stats[metric]['cv_by_k']:.3%}")
            print(f"  CV (by weight): {stats[metric]['cv_by_weight']:.3%}")
            print(f"  Robust (<5% CV): {'✅' if stats[metric]['robust'] else '❌'}")

        return stats

    def create_sensitivity_heatmap(self, df: pd.DataFrame, save_path: str = None):
        """
        Create Figure 5: Parameter sensitivity heatmap.

        Args:
            df: Results dataframe
            save_path: Path to save figure
        """
        # Create separate heatmaps for each metric
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        metrics = ['cross_corr', 'coherence', 'modularity', 'betweenness_var']
        titles = ['Cross-Embedding Correlation', 'Path Coherence',
                 'Community Modularity', 'Betweenness Variance']

        for ax, metric, title in zip(axes.flatten(), metrics, titles):
            # Pivot data for heatmap
            pivot = df.pivot_table(values=metric, index='k', columns='weight')

            # Create heatmap
            sns.heatmap(pivot, annot=True, fmt='.3f', cmap='YlOrRd',
                       ax=ax, cbar_kws={'label': metric})
            ax.set_title(title)
            ax.set_xlabel('Weight Function')
            ax.set_ylabel('k (nearest neighbors)')

        plt.suptitle('Parameter Sensitivity Analysis: Impact on Key Metrics',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\nFigure saved to {save_path}")

        plt.show()

    def create_robustness_plot(self, df: pd.DataFrame, save_path: str = None):
        """
        Create line plots showing metric stability across parameters.

        Args:
            df: Results dataframe
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        metrics = ['cross_corr', 'coherence', 'modularity', 'betweenness_var']
        titles = ['Cross-Embedding Correlation', 'Path Coherence',
                 'Community Modularity', 'Betweenness Variance']

        for ax, metric, title in zip(axes.flatten(), metrics, titles):
            # Plot lines for each weight function
            for weight in self.weight_functions.keys():
                subset = df[df['weight'] == weight]
                ax.plot(subset['k'], subset[metric], marker='o', label=weight)

            ax.set_xlabel('k (nearest neighbors)')
            ax.set_ylabel(metric)
            ax.set_title(title)
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.suptitle('Metric Stability Across Parameter Values',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")

        plt.show()

    def run_complete_analysis(self) -> Dict:
        """
        Run complete parameter sensitivity analysis with all outputs.

        Returns:
            Dictionary with all results
        """
        print("="*60)
        print("PARAMETER SENSITIVITY ANALYSIS")
        print("="*60)

        # Run analysis
        df = self.run_sensitivity_analysis()

        # Compute statistics
        stats = self.compute_robustness_statistics(df)

        # Create visualizations
        print("\nGenerating visualizations...")
        self.create_sensitivity_heatmap(df, 'paper1/figures/parameter_sensitivity_heatmap.png')
        self.create_robustness_plot(df, 'paper1/figures/parameter_robustness.png')

        # Save results
        results = {
            'timestamp': datetime.now().isoformat(),
            'n_concepts': self.n_concepts,
            'embedding_dim': self.embedding_dim,
            'k_values': self.k_values,
            'weight_functions': list(self.weight_functions.keys()),
            'raw_results': df.to_dict(orient='records'),
            'robustness_statistics': stats
        }

        # Save to JSON
        with open('paper1/experiments/parameter_sensitivity_results.json', 'w') as f:
            json.dump(results, f, indent=2)
            print(f"\nResults saved to parameter_sensitivity_results.json")

        # Save DataFrame to CSV
        df.to_csv('paper1/experiments/parameter_sensitivity_table.csv', index=False)
        print(f"Table saved to parameter_sensitivity_table.csv")

        # Final verdict
        print("\n" + "="*60)
        print("FINAL VERDICT")
        print("="*60)

        robust_count = sum(1 for m in stats.values() if m['robust'])
        total_metrics = len(stats)

        if robust_count == total_metrics:
            print(f"✅ ALL {total_metrics} metrics show robustness (CV < 5%)")
            print("   The framework is ROBUST to parameter choices!")
        elif robust_count >= total_metrics / 2:
            print(f"⚠️  {robust_count}/{total_metrics} metrics are robust")
            print("   The framework shows MODERATE robustness.")
        else:
            print(f"❌ Only {robust_count}/{total_metrics} metrics are robust")
            print("   Parameter tuning may be needed.")

        return results


def main():
    """Main execution function."""
    # Create figures directory if it doesn't exist
    import os
    os.makedirs('paper1/figures', exist_ok=True)

    # Initialize analyzer
    analyzer = ParameterSensitivityAnalyzer(n_concepts=100, embedding_dim=1024)

    # Run complete analysis
    results = analyzer.run_complete_analysis()

    print("\n🎯 Parameter sensitivity analysis complete!")
    print("   Check paper1/figures/ for visualizations")
    print("   Check paper1/experiments/ for detailed results")


if __name__ == "__main__":
    main()