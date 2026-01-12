#!/usr/bin/env python3
"""
Run Part 2: Embedding Evaluation
Evaluates embeddings on SimLex-999, WordSim-353, and compares to FastText
"""

import sys
sys.path.insert(0, '.')

import numpy as np
from pathlib import Path

from src.embeddings import load_fasttext_embeddings
from src.evaluation import (
    load_simlex999,
    load_wordsim353,
    evaluate_similarity,
    word_analogy,
    find_similar_words,
    cluster_embeddings
)

# Custom loader for our embeddings
def load_text_embeddings(filepath):
    """Load embeddings from text file."""
    word_to_idx = {}
    idx_to_word = {}
    vectors = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        header = f.readline()
        vocab_size, dim = map(int, header.strip().split())
        
        for idx, line in enumerate(f):
            parts = line.strip().split()
            word = parts[0]
            vec = np.array([float(x) for x in parts[1:]], dtype=np.float32)
            
            word_to_idx[word] = idx
            idx_to_word[idx] = word
            vectors.append(vec)
    
    return np.stack(vectors), word_to_idx, idx_to_word

# Paths
COOCCUR_PATH = Path('data/embeddings/cooccur_w5_d300.txt')
FASTTEXT_PATH = Path('data/embeddings/cc.en.300.vec')
SIMLEX_PATH = Path('data/evaluation/SimLex-999/SimLex-999.txt')
WORDSIM_PATH = Path('data/evaluation/combined.csv')

def main():
    print("=" * 60)
    print("Part 2: Embedding Evaluation")
    print("=" * 60)
    
    # Load evaluation datasets
    print("\n1. Loading evaluation datasets...")
    simlex_pairs = load_simlex999(str(SIMLEX_PATH))
    wordsim_pairs = load_wordsim353(str(WORDSIM_PATH))
    print(f"   SimLex-999: {len(simlex_pairs)} pairs")
    print(f"   WordSim-353: {len(wordsim_pairs)} pairs")
    
    # Load co-occurrence embeddings
    print("\n2. Loading co-occurrence embeddings...")
    cooccur_emb, cooccur_w2i, cooccur_i2w = load_text_embeddings(str(COOCCUR_PATH))
    print(f"   Loaded {len(cooccur_w2i)} words, dim={cooccur_emb.shape[1]}")
    
    # Evaluate co-occurrence embeddings
    print("\n" + "=" * 60)
    print("3. Evaluating Co-occurrence Embeddings")
    print("=" * 60)
    
    print("\n   SimLex-999:")
    cooccur_simlex = evaluate_similarity(cooccur_emb, cooccur_w2i, simlex_pairs)
    
    print("\n   WordSim-353:")
    cooccur_wordsim = evaluate_similarity(cooccur_emb, cooccur_w2i, wordsim_pairs)
    
    # Load FastText embeddings (subset for speed)
    print("\n4. Loading FastText embeddings (subset)...")
    fasttext_emb, fasttext_w2i, fasttext_i2w = load_fasttext_embeddings(
        str(FASTTEXT_PATH),
        max_words=100000
    )
    
    # Evaluate FastText embeddings
    print("\n" + "=" * 60)
    print("5. Evaluating FastText Embeddings")
    print("=" * 60)
    
    print("\n   SimLex-999:")
    fasttext_simlex = evaluate_similarity(fasttext_emb, fasttext_w2i, simlex_pairs)
    
    print("\n   WordSim-353:")
    fasttext_wordsim = evaluate_similarity(fasttext_emb, fasttext_w2i, wordsim_pairs)
    
    # Word Analogies
    print("\n" + "=" * 60)
    print("6. Word Analogies")
    print("=" * 60)
    
    ANALOGIES = [
        ("king", "man", "woman"),
        ("paris", "france", "germany"),
        ("good", "better", "bad"),
    ]
    
    print("\n   Co-occurrence embeddings:")
    for a, b, c in ANALOGIES:
        results = word_analogy(cooccur_emb, cooccur_w2i, cooccur_i2w, a, b, c, top_k=3)
        if results:
            preds = ', '.join([w for w, s in results])
            print(f"      {a}:{b} :: {c}:?  {preds}")
    
    print("\n   FastText embeddings:")
    for a, b, c in ANALOGIES:
        results = word_analogy(fasttext_emb, fasttext_w2i, fasttext_i2w, a, b, c, top_k=3)
        if results:
            preds = ', '.join([w for w, s in results])
            print(f"      {a}:{b} :: {c}:?  {preds}")
    
    # Summary
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    print(f"\n{'Model':<20} {'Dataset':<15} {'Spearman ':<12} {'Coverage':<10}")
    print("-" * 57)
    print(f"{'Co-occurrence':<20} {'SimLex-999':<15} {cooccur_simlex['spearman_rho']:.4f}       {cooccur_simlex['coverage']:.2%}")
    print(f"{'Co-occurrence':<20} {'WordSim-353':<15} {cooccur_wordsim['spearman_rho']:.4f}       {cooccur_wordsim['coverage']:.2%}")
    print(f"{'FastText':<20} {'SimLex-999':<15} {fasttext_simlex['spearman_rho']:.4f}       {fasttext_simlex['coverage']:.2%}")
    print(f"{'FastText':<20} {'WordSim-353':<15} {fasttext_wordsim['spearman_rho']:.4f}       {fasttext_wordsim['coverage']:.2%}")
    
    print(f"\n{'='*60}")
    print("Part 2 Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
