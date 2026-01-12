#!/usr/bin/env python3
"""
Medium Effort 1: Advanced Cross-lingual Alignment
- Iterative Procrustes Refinement (semi-supervised)
- Self-learning alignment (unsupervised-like)
- Comparison of alignment quality at each iteration
"""

import sys
sys.path.insert(0, '.')

import numpy as np
from pathlib import Path
from collections import defaultdict

from src.embeddings import load_fasttext_embeddings
from src.alignment import (
    load_bilingual_dictionary,
    procrustes_alignment,
    apply_alignment,
)

def csls_knn(src_emb, tgt_emb, k=10):
    """Compute CSLS-based nearest neighbors efficiently."""
    # Normalize
    src_norm = src_emb / np.linalg.norm(src_emb, axis=1, keepdims=True)
    tgt_norm = tgt_emb / np.linalg.norm(tgt_emb, axis=1, keepdims=True)
    
    # Similarity matrix (batch processing for memory)
    batch_size = 1000
    n_src = src_norm.shape[0]
    
    # Compute target mean similarity (for CSLS)
    tgt_mean_sim = np.zeros(tgt_norm.shape[0])
    for i in range(0, tgt_norm.shape[0], batch_size):
        end = min(i + batch_size, tgt_norm.shape[0])
        sims = tgt_norm[i:end] @ src_norm.T
        tgt_mean_sim[i:end] = np.partition(sims, -k, axis=1)[:, -k:].mean(axis=1)
    
    # Find nearest neighbors with CSLS
    nn_pairs = []
    for i in range(0, n_src, batch_size):
        end = min(i + batch_size, n_src)
        sims = src_norm[i:end] @ tgt_norm.T
        
        # Compute source mean similarity
        src_mean_sim = np.partition(sims, -k, axis=1)[:, -k:].mean(axis=1, keepdims=True)
        
        # CSLS score
        csls_scores = 2 * sims - src_mean_sim - tgt_mean_sim
        
        # Get best target for each source
        best_tgt = np.argmax(csls_scores, axis=1)
        for j, tgt_idx in enumerate(best_tgt):
            nn_pairs.append((i + j, tgt_idx))
    
    return nn_pairs

def iterative_procrustes(src_emb, tgt_emb, seed_pairs, n_iterations=5, 
                         expand_dict_size=5000, use_csls=True):
    """
    Iterative Procrustes Refinement:
    1. Learn initial alignment from seed dictionary
    2. Find mutual nearest neighbors in aligned space
    3. Use these as expanded dictionary
    4. Repeat alignment with expanded dictionary
    """
    results = []
    current_pairs = list(seed_pairs)
    
    for iteration in range(n_iterations):
        print(f"\n   Iteration {iteration + 1}/{n_iterations}")
        print(f"   Dictionary size: {len(current_pairs)}")
        
        # Learn alignment
        W = procrustes_alignment(src_emb, tgt_emb, current_pairs)
        src_aligned = apply_alignment(src_emb, W)
        
        # Evaluate on seed dictionary
        correct = 0
        for src_idx, tgt_idx in seed_pairs[:1000]:  # Evaluate on subset
            # Find nearest target
            sims = src_aligned[src_idx] @ tgt_emb.T
            pred = np.argmax(sims)
            if pred == tgt_idx:
                correct += 1
        
        accuracy = 100 * correct / min(1000, len(seed_pairs))
        print(f"   P@1 on seed dict: {accuracy:.1f}%")
        
        results.append({
            'iteration': iteration + 1,
            'dict_size': len(current_pairs),
            'accuracy': accuracy
        })
        
        if iteration < n_iterations - 1:
            # Find mutual nearest neighbors for dictionary expansion
            print(f"   Finding mutual nearest neighbors...")
            
            # Source  Target
            src_to_tgt = csls_knn(src_aligned, tgt_emb, k=10) if use_csls else None
            
            if src_to_tgt:
                # Target  Source (for mutual NN)
                tgt_to_src = {}
                for src_idx, tgt_idx in src_to_tgt:
                    if tgt_idx not in tgt_to_src:
                        # Compute nearest source for this target
                        sims = tgt_emb[tgt_idx] @ src_aligned.T
                        tgt_to_src[tgt_idx] = np.argmax(sims)
                
                # Keep only mutual nearest neighbors
                mutual_nn = []
                for src_idx, tgt_idx in src_to_tgt:
                    if tgt_to_src.get(tgt_idx) == src_idx:
                        mutual_nn.append((src_idx, tgt_idx))
                
                # Expand dictionary
                current_pairs = mutual_nn[:expand_dict_size]
                print(f"   Found {len(mutual_nn)} mutual NN, using top {len(current_pairs)}")
    
    return results, W

def evaluate_alignment(src_aligned, tgt_emb, test_pairs, ks=[1, 5, 10]):
    """Evaluate alignment on test dictionary."""
    src_norm = src_aligned / np.linalg.norm(src_aligned, axis=1, keepdims=True)
    tgt_norm = tgt_emb / np.linalg.norm(tgt_emb, axis=1, keepdims=True)
    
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
    print("=" * 60)
    print("Medium Effort 1: Advanced Cross-lingual Alignment")
    print("=" * 60)
    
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
    train_pairs, train_words = load_bilingual_dictionary(str(TRAIN_DICT), en_w2i, hi_w2i, max_pairs=5000)
    test_pairs, test_words = load_bilingual_dictionary(str(TEST_DICT), en_w2i, hi_w2i)
    
    print(f"   Train pairs: {len(train_pairs)}")
    print(f"   Test pairs: {len(test_pairs)}")
    
    # Baseline: Standard Procrustes
    print("\n" + "=" * 60)
    print("3. Baseline: Standard Procrustes")
    print("=" * 60)
    
    W_baseline = procrustes_alignment(en_emb, hi_emb, train_pairs)
    en_aligned_baseline = apply_alignment(en_emb, W_baseline)
    baseline_results = evaluate_alignment(en_aligned_baseline, hi_emb, test_pairs)
    
    print(f"\n   Baseline Results:")
    print(f"   P@1:  {baseline_results['P@1']:.1f}%")
    print(f"   P@5:  {baseline_results['P@5']:.1f}%")
    print(f"   P@10: {baseline_results['P@10']:.1f}%")
    
    # Iterative Procrustes
    print("\n" + "=" * 60)
    print("4. Iterative Procrustes Refinement")
    print("=" * 60)
    
    # Start with small seed dictionary
    seed_size = 1000
    seed_pairs = train_pairs[:seed_size]
    print(f"\n   Starting with {seed_size} seed pairs (reduced from {len(train_pairs)})")
    
    iteration_results, W_iterative = iterative_procrustes(
        en_emb, hi_emb, seed_pairs, 
        n_iterations=5,
        expand_dict_size=5000
    )
    
    # Final evaluation
    en_aligned_iterative = apply_alignment(en_emb, W_iterative)
    iterative_final = evaluate_alignment(en_aligned_iterative, hi_emb, test_pairs)
    
    # Comparison
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    
    print(f"\n{'Method':<30} {'Seed Dict':<12} {'P@1':<8} {'P@5':<8} {'P@10':<8}")
    print("-" * 70)
    print(f"{'Standard Procrustes':<30} {len(train_pairs):<12} {baseline_results['P@1']:<8.1f} {baseline_results['P@5']:<8.1f} {baseline_results['P@10']:<8.1f}")
    print(f"{'Iterative (5 rounds)':<30} {seed_size:<12} {iterative_final['P@1']:<8.1f} {iterative_final['P@5']:<8.1f} {iterative_final['P@10']:<8.1f}")
    
    # Improvement analysis
    print(f"\n   Improvement Analysis:")
    print(f"   - Started with {seed_size} pairs (80% less supervision)")
    print(f"   - Final P@1: {iterative_final['P@1']:.1f}% vs baseline {baseline_results['P@1']:.1f}%")
    
    delta = iterative_final['P@1'] - baseline_results['P@1']
    if delta > 0:
        print(f"   - Iterative method IMPROVED by {delta:.1f}% with less supervision!")
    else:
        print(f"   - Baseline better by {-delta:.1f}% (expected with more supervision)")
    
    # Save results
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    
    with open(output_dir / 'iterative_alignment_results.txt', 'w') as f:
        f.write("Iterative Procrustes Refinement Results\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Baseline (full dict): P@1={baseline_results['P@1']:.1f}%\n")
        f.write(f"Iterative (1K seed):  P@1={iterative_final['P@1']:.1f}%\n\n")
        f.write("Iteration History:\n")
        for r in iteration_results:
            f.write(f"  Iter {r['iteration']}: dict_size={r['dict_size']}, P@1={r['accuracy']:.1f}%\n")
    
    print(f"\nResults saved to {output_dir / 'iterative_alignment_results.txt'}")
    print("\n" + "=" * 60)
    print("Medium Effort 1 Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
