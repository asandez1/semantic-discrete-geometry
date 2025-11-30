#!/usr/bin/env python3
"""
Statistical Tests for Paper 1 - As Required by Reviewer 2

Implements:
1. Mantel test for matrix correlations
2. Fisher z-transform confidence intervals
3. Paired permutation tests
4. Bootstrap confidence intervals
5. Multiple comparison corrections

Author: Paper 1 Implementation
Date: November 2024
"""

import numpy as np
from scipy import stats
from scipy.spatial.distance import squareform, pdist
from statsmodels.stats.multitest import multipletests
from typing import Tuple, List, Dict, Callable
import warnings

warnings.filterwarnings('ignore')


class StatisticalTests:
    """Collection of statistical tests required for paper validation."""

    @staticmethod
    def mantel_test(mat1: np.ndarray, mat2: np.ndarray,
                   n_perms: int = 1000) -> Tuple[float, float, List[float]]:
        """
        Mantel test for correlation between two distance/similarity matrices.

        Args:
            mat1: First distance/similarity matrix (n x n)
            mat2: Second distance/similarity matrix (n x n)
            n_perms: Number of permutations

        Returns:
            Tuple of (observed_correlation, p_value, null_distribution)
        """
        n = mat1.shape[0]

        # Extract upper triangle (excluding diagonal)
        idx = np.triu_indices(n, k=1)
        vec1 = mat1[idx]
        vec2 = mat2[idx]

        # Observed correlation
        r_obs, _ = stats.pearsonr(vec1, vec2)

        # Permutation test
        perms = []
        for _ in range(n_perms):
            perm = np.random.permutation(n)
            mat2_perm = mat2[perm][:, perm]
            vec2_perm = mat2_perm[idx]
            r_perm, _ = stats.pearsonr(vec1, vec2_perm)
            perms.append(r_perm)

        # Compute p-value (one-tailed for positive correlation)
        p_value = (np.sum(np.array(perms) >= r_obs) + 1) / (n_perms + 1)

        return r_obs, p_value, perms

    @staticmethod
    def fisher_z_ci(r: float, n: int, alpha: float = 0.05) -> Tuple[float, float]:
        """
        Compute confidence interval for correlation using Fisher z-transform.

        Args:
            r: Observed correlation
            n: Sample size
            alpha: Significance level (default 0.05 for 95% CI)

        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        # Fisher z-transform
        z = np.arctanh(r)

        # Standard error
        se = 1.0 / np.sqrt(n - 3)

        # Critical value
        z_crit = stats.norm.ppf(1 - alpha/2)

        # Confidence interval in z-space
        z_lo = z - z_crit * se
        z_hi = z + z_crit * se

        # Transform back to correlation scale
        r_lo = np.tanh(z_lo)
        r_hi = np.tanh(z_hi)

        return r_lo, r_hi

    @staticmethod
    def paired_permutation_test(x: np.ndarray, y: np.ndarray,
                               n_perms: int = 5000) -> Tuple[float, float]:
        """
        Permutation test for paired differences.

        Args:
            x: First set of observations
            y: Second set of observations (paired with x)
            n_perms: Number of permutations

        Returns:
            Tuple of (observed_mean_diff, p_value)
        """
        # Observed difference
        diffs = np.array(x) - np.array(y)
        obs = np.mean(diffs)

        # Permutation test
        n = len(diffs)
        count = 0

        for _ in range(n_perms):
            # Randomly flip signs
            signs = np.random.choice([1, -1], size=n)
            perm_mean = np.mean(diffs * signs)

            if abs(perm_mean) >= abs(obs):
                count += 1

        p_value = (count + 1) / (n_perms + 1)

        return obs, p_value

    @staticmethod
    def bootstrap_ci(samples: np.ndarray, stat_fn: Callable,
                    n_boot: int = 2000, alpha: float = 0.05) -> Tuple[float, float]:
        """
        Bootstrap confidence interval for any statistic.

        Args:
            samples: Data samples
            stat_fn: Function to compute statistic
            n_boot: Number of bootstrap samples
            alpha: Significance level

        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        boots = []
        n = len(samples)

        for _ in range(n_boot):
            # Resample with replacement
            boot_sample = np.random.choice(samples, size=n, replace=True)
            boots.append(stat_fn(boot_sample))

        # Percentile method
        lo = np.percentile(boots, 100 * alpha/2)
        hi = np.percentile(boots, 100 * (1 - alpha/2))

        return lo, hi

    @staticmethod
    def correct_pvalues(pvals: List[float], method: str = 'bonferroni') -> np.ndarray:
        """
        Apply multiple comparison correction.

        Args:
            pvals: List of p-values
            method: Correction method ('bonferroni', 'fdr_bh', 'holm')

        Returns:
            Corrected p-values
        """
        reject, pvals_corrected, _, _ = multipletests(pvals, method=method)
        return pvals_corrected

    @staticmethod
    def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate Cohen's d effect size for two groups.

        Args:
            x: First group
            y: Second group

        Returns:
            Cohen's d effect size
        """
        nx = len(x)
        ny = len(y)

        # Pooled standard deviation
        s = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))

        # Cohen's d
        d = (np.mean(x) - np.mean(y)) / s

        return d


class CrossEmbeddingValidator:
    """Validates cross-embedding correlation with proper statistics."""

    def __init__(self, correlation: float = 0.927, n_pairs: int = 100,
                n_models: int = 4):
        """
        Initialize validator.

        Args:
            correlation: Observed cross-embedding correlation
            n_pairs: Number of concept pairs
            n_models: Number of embedding models
        """
        self.correlation = correlation
        self.n_pairs = n_pairs
        self.n_models = n_models
        self.n_comparisons = n_models * (n_models - 1) // 2  # Pairwise comparisons

    def compute_confidence_intervals(self) -> Dict:
        """
        Compute all required confidence intervals.

        Returns:
            Dictionary with CIs for all metrics
        """
        results = {}

        # Fisher z CI for main correlation
        effective_n = self.n_pairs * self.n_comparisons
        ci_low, ci_high = StatisticalTests.fisher_z_ci(
            self.correlation, effective_n
        )
        results['main_correlation'] = {
            'value': self.correlation,
            'ci_low': ci_low,
            'ci_high': ci_high,
            'ci_string': f"[{ci_low:.3f}, {ci_high:.3f}]"
        }

        # CIs for other metrics (using synthetic data for demonstration)
        # In practice, replace with actual data
        other_metrics = {
            'local_curvature': 0.912,
            'path_length': 0.847,
            'community_assignment': 0.624,
            'betweenness_centrality': 0.591
        }

        for metric, value in other_metrics.items():
            ci_low, ci_high = StatisticalTests.fisher_z_ci(value, effective_n)
            results[metric] = {
                'value': value,
                'ci_low': ci_low,
                'ci_high': ci_high,
                'ci_string': f"[{ci_low:.3f}, {ci_high:.3f}]"
            }

        return results

    def validate_with_mantel(self, similarity_matrices: List[np.ndarray]) -> Dict:
        """
        Validate using Mantel test on actual similarity matrices.

        Args:
            similarity_matrices: List of similarity matrices from different models

        Returns:
            Dictionary with Mantel test results
        """
        results = {}
        all_correlations = []
        all_pvalues = []

        # Compare each pair of models
        for i in range(len(similarity_matrices)):
            for j in range(i+1, len(similarity_matrices)):
                r, p, _ = StatisticalTests.mantel_test(
                    similarity_matrices[i],
                    similarity_matrices[j]
                )
                all_correlations.append(r)
                all_pvalues.append(p)

                results[f'model_{i}_vs_{j}'] = {
                    'correlation': r,
                    'p_value': p
                }

        # Average results
        results['average'] = {
            'correlation': np.mean(all_correlations),
            'std': np.std(all_correlations),
            'min_p': np.min(all_pvalues),
            'max_p': np.max(all_pvalues)
        }

        return results


def demonstrate_all_tests():
    """Demonstrate all statistical tests with synthetic data."""

    print("="*60)
    print("STATISTICAL TESTS DEMONSTRATION")
    print("="*60)

    tests = StatisticalTests()

    # 1. Fisher z CI for main result
    print("\n1. Fisher z Confidence Interval for r=0.927")
    print("-" * 40)
    r = 0.927
    n = 600  # 100 pairs × 6 comparisons
    ci_low, ci_high = tests.fisher_z_ci(r, n)
    print(f"Correlation: {r:.3f}")
    print(f"95% CI: [{ci_low:.3f}, {ci_high:.3f}]")
    print(f"For paper: r = {r:.3f} (95% CI: [{ci_low:.3f}, {ci_high:.3f}])")

    # 2. Mantel test demonstration
    print("\n2. Mantel Test for Matrix Correlation")
    print("-" * 40)
    # Create synthetic similarity matrices
    n_concepts = 50
    mat1 = np.random.rand(n_concepts, n_concepts)
    mat1 = (mat1 + mat1.T) / 2  # Make symmetric
    mat2 = mat1 + np.random.randn(n_concepts, n_concepts) * 0.1
    mat2 = (mat2 + mat2.T) / 2

    r_obs, p_val, _ = tests.mantel_test(mat1, mat2, n_perms=1000)
    print(f"Observed correlation: {r_obs:.3f}")
    print(f"P-value: {p_val:.4f}")
    print(f"Significant at α=0.05: {p_val < 0.05}")

    # 3. Paired permutation test
    print("\n3. Paired Permutation Test (Geodesic vs Linear)")
    print("-" * 40)
    # Synthetic coherence scores
    geodesic = np.random.normal(0.85, 0.1, 100)  # Higher coherence
    linear = np.random.normal(0.80, 0.1, 100)    # Lower coherence

    mean_diff, p_val = tests.paired_permutation_test(geodesic, linear)
    print(f"Mean difference: {mean_diff:.3f}")
    print(f"P-value: {p_val:.4f}")
    print(f"Geodesics significantly better: {p_val < 0.05}")

    # 4. Bootstrap CI for effect size
    print("\n4. Bootstrap CI for Cohen's d")
    print("-" * 40)

    def cohens_d_stat(samples):
        # Split samples for demonstration
        mid = len(samples) // 2
        return tests.cohens_d(samples[:mid], samples[mid:])

    combined = np.concatenate([geodesic, linear])
    d_low, d_high = tests.bootstrap_ci(combined, cohens_d_stat, n_boot=1000)
    d_obs = tests.cohens_d(geodesic, linear)
    print(f"Cohen's d: {d_obs:.3f}")
    print(f"95% CI: [{d_low:.3f}, {d_high:.3f}]")

    # 5. Multiple comparison correction
    print("\n5. Multiple Comparison Correction")
    print("-" * 40)
    # Synthetic p-values from multiple tests
    raw_pvals = [0.001, 0.01, 0.03, 0.04, 0.045, 0.12, 0.20, 0.31]
    corrected_bonf = tests.correct_pvalues(raw_pvals, 'bonferroni')
    corrected_fdr = tests.correct_pvalues(raw_pvals, 'fdr_bh')

    print("P-value correction (first 5 values):")
    print(f"{'Raw':<12} {'Bonferroni':<12} {'FDR (BH)':<12}")
    for i in range(5):
        print(f"{raw_pvals[i]:<12.4f} {corrected_bonf[i]:<12.4f} {corrected_fdr[i]:<12.4f}")

    # 6. Complete validation example
    print("\n6. Complete Cross-Embedding Validation")
    print("-" * 40)
    validator = CrossEmbeddingValidator()
    cis = validator.compute_confidence_intervals()

    print("All metrics with 95% CIs:")
    for metric, info in cis.items():
        print(f"  {metric}: {info['value']:.3f} {info['ci_string']}")

    print("\n" + "="*60)
    print("✅ All statistical tests implemented and ready!")
    print("Use these in your experiments for proper validation.")


if __name__ == "__main__":
    demonstrate_all_tests()