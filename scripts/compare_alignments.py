#!/usr/bin/env python3
"""
Alternative Cross-lingual Alignment Methods
Compares multiple approaches beyond standard Procrustes:
1. Procrustes (baseline)
2. CCA - Canonical Correlation Analysis
3. Least Squares Regression
4. Normalized Procrustes (with centering)
"""

import sys
sys.path.insert(0, '.')

import numpy as np
from pathlib import Path
from scipy.linalg import svd, lstsq

from src.embeddings import load_fasttext_embeddings
from src.alignment import load_bilingual_dictionary, procrustes_alignment, apply_alignment

# ALTERNATIVE ALIGNMENT METHODS

def cca_alignment(src_emb, tgt_emb, train_pairs, n_components=None):
    """
    Canonical Correlation Analysis (CCA) based alignment.
    
    CCA finds projections that maximize correlation between two views.
    Unlike Procrustes (which is orthogonal), CCA allows more flexible mappings.
    
    Reference: Faruqui & Dyer (2014) "Improving Vector Space Word Representations 
               Using Multilingual Correlation"
    """
    # Extract training embeddings
    X = np.array([src_emb[i] for i, j in train_pairs])
    Y = np.array([tgt_emb[j] for i, j in train_pairs])
    
    # Center the data
    X_mean = X.mean(axis=0)
    Y_mean = Y.mean(axis=0)
    X_centered = X - X_mean
    Y_centered = Y - Y_mean
    
    n = X.shape[0]
    d = X.shape[1]
    
    if n_components is None:
        n_components = min(d, n)
    
    # Compute covariance matrices
    Sxx = (X_centered.T @ X_centered) / (n - 1) + 1e-8 * np.eye(d)
    Syy = (Y_centered.T @ Y_centered) / (n - 1) + 1e-8 * np.eye(d)
    Sxy = (X_centered.T @ Y_centered) / (n - 1)
    
    # Solve generalized eigenvalue problem
    # Sxx^(-1/2) @ Sxy @ Syy^(-1) @ Sxy.T @ Sxx^(-1/2) @ v = lambda^2 @ v
    
    # Compute Sxx^(-1/2)
    U_x, s_x, _ = svd(Sxx)
    Sxx_inv_sqrt = U_x @ np.diag(1.0 / np.sqrt(s_x + 1e-8)) @ U_x.T
    
    # Compute Syy^(-1/2)
    U_y, s_y, _ = svd(Syy)
    Syy_inv_sqrt = U_y @ np.diag(1.0 / np.sqrt(s_y + 1e-8)) @ U_y.T
    
    # SVD of transformed cross-covariance
    M = Sxx_inv_sqrt @ Sxy @ Syy_inv_sqrt
    U, s, Vt = svd(M, full_matrices=False)
    
    # CCA projections
    A = Sxx_inv_sqrt @ U[:, :n_components]
    B = Syy_inv_sqrt @ Vt.T[:, :n_components]
    
    print(f"CCA alignment: {n_components} components, top correlation: {s[0]:.4f}")
    
    return A, B, X_mean, Y_mean

def apply_cca_alignment(src_emb, A, X_mean):
    """Apply CCA projection to source embeddings."""
    return (src_emb - X_mean) @ A

def least_squares_alignment(src_emb, tgt_emb, train_pairs):
    """
    Least Squares Regression alignment.
    
    Learns W that minimizes ||X @ W - Y||^2
    Unlike Procrustes, this doesn't enforce orthogonality.
    Can capture scaling and shearing transformations.
    """
    X = np.array([src_emb[i] for i, j in train_pairs])
    Y = np.array([tgt_emb[j] for i, j in train_pairs])
    
    # Add regularization (Ridge regression)
    lambda_reg = 1e-4
    
    # W = (X.T @ X + I)^(-1) @ X.T @ Y
    d = X.shape[1]
    W = np.linalg.solve(X.T @ X + lambda_reg * np.eye(d), X.T @ Y)
    
    # Compute residual
    residual = np.linalg.norm(X @ W - Y) / len(train_pairs)
    print(f"Least Squares alignment: residual = {residual:.4f}")
    
    return W

def normalized_procrustes(src_emb, tgt_emb, train_pairs):
    """
    Normalized Procrustes with centering and scaling.
    
    Standard Procrustes but with:
    1. Mean centering
    2. Unit variance normalization
    """
    X = np.array([src_emb[i] for i, j in train_pairs])
    Y = np.array([tgt_emb[j] for i, j in train_pairs])
    
    # Center
    X_mean = X.mean(axis=0)
    Y_mean = Y.mean(axis=0)
    X_centered = X - X_mean
    Y_centered = Y - Y_mean
    
    # Scale to unit variance
    X_std = np.std(X_centered)
    Y_std = np.std(Y_centered)
    X_norm = X_centered / X_std
    Y_norm = Y_centered / Y_std
    
    # Standard Procrustes on normalized data
    M = X_norm.T @ Y_norm
    U, _, Vt = svd(M, full_matrices=False)
    W = U @ Vt
    
    # Store normalization params
    print(f"Normalized Procrustes: X_std={X_std:.4f}, Y_std={Y_std:.4f}")
    
    return W, X_mean, X_std

def apply_normalized_procrustes(src_emb, W, X_mean, X_std):
    """Apply normalized Procrustes transformation."""
    return ((src_emb - X_mean) / X_std) @ W

def evaluate_alignment(src_aligned, tgt_emb, test_pairs, ks=[1, 5, 10]):
    """Evaluate alignment quality."""
    src_norm = src_aligned / (np.linalg.norm(src_aligned, axis=1, keepdims=True) + 1e-8)
    tgt_norm = tgt_emb / (np.linalg.norm(tgt_emb, axis=1, keepdims=True) + 1e-8)
    
    results = {f'P@{k}': 0 for k in ks}
    
    for src_idx, tgt_idx in test_pairs:
        sims = src_norm[src_idx] @ tgt_norm.T
        rankings = np.argsort(-sims)
        rank = np.where(rankings == tgt_idx)[0]
        
        if len(rank) > 0:
            rank = rank[0] + 1
            for k in ks:
                if rank <= k:
                    results[f'P@{k}'] += 1
    
    for k in ks:
        results[f'P@{k}'] = 100 * results[f'P@{k}'] / len(test_pairs)
    
    return results

def main():
    print("=" * 70)
    print("Cross-lingual Alignment: Method Comparison")
    print("=" * 70)
    
    # Paths
    EN_PATH = Path('data/embeddings/cc.en.300.vec')
    HI_PATH = Path('data/embeddings/cc.hi.300.vec')
    TRAIN_DICT = Path('data/evaluation/muse_en_hi_train.txt')
    TEST_DICT = Path('data/evaluation/muse_en_hi_test.txt')
    
    # Load embeddings
    print("\n1. Loading embeddings...")
    en_emb, en_w2i, en_i2w = load_fasttext_embeddings(str(EN_PATH), max_words=30000)
    hi_emb, hi_w2i, hi_i2w = load_fasttext_embeddings(str(HI_PATH), max_words=30000)
    
    # Load dictionaries
    print("\n2. Loading dictionaries...")
    train_pairs, _ = load_bilingual_dictionary(str(TRAIN_DICT), en_w2i, hi_w2i, max_pairs=5000)
    test_pairs, _ = load_bilingual_dictionary(str(TEST_DICT), en_w2i, hi_w2i)
    print(f"   Train: {len(train_pairs)}, Test: {len(test_pairs)}")
    
    results = {}
    
    # Method 1: Standard Procrustes
    print("\n" + "=" * 70)
    print("Method 1: Standard Procrustes (Baseline)")
    print("=" * 70)
    W_proc = procrustes_alignment(en_emb, hi_emb, train_pairs)
    en_proc = apply_alignment(en_emb, W_proc)
    results['Procrustes'] = evaluate_alignment(en_proc, hi_emb, test_pairs)
    print(f"   P@1: {results['Procrustes']['P@1']:.1f}%")
    
    # Method 2: Normalized Procrustes
    print("\n" + "=" * 70)
    print("Method 2: Normalized Procrustes (with centering)")
    print("=" * 70)
    W_norm, X_mean, X_std = normalized_procrustes(en_emb, hi_emb, train_pairs)
    en_norm = apply_normalized_procrustes(en_emb, W_norm, X_mean, X_std)
    results['Normalized Procrustes'] = evaluate_alignment(en_norm, hi_emb, test_pairs)
    print(f"   P@1: {results['Normalized Procrustes']['P@1']:.1f}%")
    
    # Method 3: Least Squares
    print("\n" + "=" * 70)
    print("Method 3: Least Squares Regression")
    print("=" * 70)
    W_ls = least_squares_alignment(en_emb, hi_emb, train_pairs)
    en_ls = en_emb @ W_ls
    results['Least Squares'] = evaluate_alignment(en_ls, hi_emb, test_pairs)
    print(f"   P@1: {results['Least Squares']['P@1']:.1f}%")
    
    # Method 4: CCA
    print("\n" + "=" * 70)
    print("Method 4: CCA (Canonical Correlation Analysis)")
    print("=" * 70)
    A_cca, B_cca, X_mean_cca, Y_mean_cca = cca_alignment(en_emb, hi_emb, train_pairs, n_components=200)
    en_cca = apply_cca_alignment(en_emb, A_cca, X_mean_cca)
    hi_cca = (hi_emb - Y_mean_cca) @ B_cca  # Also project target for CCA
    results['CCA'] = evaluate_alignment(en_cca, hi_cca, test_pairs)
    print(f"   P@1: {results['CCA']['P@1']:.1f}%")
    
    # Comparison Summary
    print("\n" + "=" * 70)
    print("ALIGNMENT METHOD COMPARISON")
    print("=" * 70)
    
    print(f"\n{'Method':<25} {'P@1':<10} {'P@5':<10} {'P@10':<10}")
    print("-" * 55)
    
    for method, res in results.items():
        print(f"{method:<25} {res['P@1']:<10.1f} {res['P@5']:<10.1f} {res['P@10']:<10.1f}")
    
    # Analysis
    print("\n" + "-" * 55)
    print("Analysis:")
    
    best_method = max(results.items(), key=lambda x: x[1]['P@1'])
    print(f"   Best method: {best_method[0]} (P@1 = {best_method[1]['P@1']:.1f}%)")
    
    print("""
   Key Differences:
   - Procrustes: Orthogonal (preserves norms), simple, fast
   - Normalized: Handles scale differences between spaces
   - Least Squares: More flexible, can overfit
   - CCA: Maximizes correlation, projects both spaces
   
   Procrustes typically wins for:
   - High-quality pretrained embeddings
   - Good seed dictionary coverage
   - Similar embedding space structures
""")
    
    # Save results
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    
    with open(output_dir / 'compare_alignments.txt', 'w') as f:
        f.write("Cross-lingual Alignment Method Comparison\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"{'Method':<25} {'P@1':<10} {'P@5':<10} {'P@10':<10}\n")
        f.write("-" * 55 + "\n")
        for method, res in results.items():
            f.write(f"{method:<25} {res['P@1']:<10.1f} {res['P@5']:<10.1f} {res['P@10']:<10.1f}\n")
    
    print(f"\nResults saved to {output_dir / 'compare_alignments.txt'}")
    print("\n" + "=" * 70)
    print("Alignment Comparison Complete!")
    print("=" * 70)

if __name__ == "__main__":
    main()
