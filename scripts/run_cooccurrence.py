#!/usr/bin/env python3
"""
Run Part 1: Co-occurrence Analysis
Generates embeddings from English corpus using window sizes 2, 5, 10
"""

import sys
sys.path.insert(0, '.')

import numpy as np
from pathlib import Path

from src.preprocessing import (
    load_leipzig_corpus,
    build_vocabulary,
    preprocess_corpus,
    get_corpus_stats
)
from src.cooccurrence import (
    build_cooccurrence_matrix,
    compute_ppmi,
    analyze_cooccurrence_stats
)
from src.embeddings import (
    reduce_dimensions_svd,
    normalize_embeddings,
    save_embeddings
)
from src.evaluation import find_similar_words

# Configuration
CORPUS_PATH = Path('data/corpora/eng_news_2023_300K/eng_news_2023_300K-sentences.txt')
OUTPUT_DIR = Path('data/embeddings')
MIN_COUNT = 5
MAX_VOCAB = 50000
WINDOW_SIZES = [2, 5, 10]
DIMENSIONS = [100, 300]

def main():
    print("=" * 60)
    print("Part 1: Co-occurrence Matrix & Word Embeddings")
    print("=" * 60)
    
    # Load corpus
    print(f"\n1. Loading corpus from {CORPUS_PATH}")
    sentences = load_leipzig_corpus(str(CORPUS_PATH), max_sentences=300000)
    print(f"   Loaded {len(sentences)} sentences")
    
    # Build vocabulary
    print(f"\n2. Building vocabulary (min_count={MIN_COUNT}, max_vocab={MAX_VOCAB})")
    word_to_idx, idx_to_word = build_vocabulary(sentences, min_count=MIN_COUNT, max_vocab_size=MAX_VOCAB)
    
    # Preprocess
    print("\n3. Preprocessing sentences...")
    sequences = preprocess_corpus(sentences, word_to_idx)
    vocab_size = len(word_to_idx)
    
    # Corpus stats
    stats = get_corpus_stats(sentences, word_to_idx)
    print("\nCorpus Statistics:")
    for k, v in stats.items():
        print(f"   {k}: {v:.4f}" if isinstance(v, float) else f"   {k}: {v}")
    
    # Window size experiments
    best_ppmi = None
    best_window = 5
    
    for window in WINDOW_SIZES:
        print(f"\n{'='*60}")
        print(f"4. Building co-occurrence matrix (window={window})")
        print("=" * 60)
        
        cooccur = build_cooccurrence_matrix(
            sequences, vocab_size,
            window_size=window,
            distance_weighting=True
        )
        
        stats = analyze_cooccurrence_stats(cooccur, idx_to_word, top_k=5)
        print(f"\n   Shape: {stats['shape']}")
        print(f"   Non-zero: {stats['nnz']:,}")
        print(f"   Top co-occurrences:")
        for w1, w2, score in stats['top_cooccurrences']:
            print(f"      {w1} - {w2}: {score:.2f}")
        
        # Compute PPMI
        print(f"\n   Computing PPMI...")
        ppmi = compute_ppmi(cooccur)
        
        if window == best_window:
            best_ppmi = ppmi
    
    # Generate embeddings with SVD
    print(f"\n{'='*60}")
    print(f"5. Generating embeddings with SVD (window={best_window})")
    print("=" * 60)
    
    for dim in DIMENSIONS:
        print(f"\n   Reducing to {dim} dimensions...")
        embeddings = reduce_dimensions_svd(best_ppmi, n_components=dim)
        embeddings = normalize_embeddings(embeddings)
        
        # Save
        output_path = OUTPUT_DIR / f"cooccur_w{best_window}_d{dim}.txt"
        save_embeddings(embeddings, idx_to_word, str(output_path), binary=False)
    
    # Quick quality check
    print(f"\n{'='*60}")
    print("6. Quick Quality Check")
    print("=" * 60)
    
    embeddings = normalize_embeddings(reduce_dimensions_svd(best_ppmi, n_components=300))
    
    TEST_WORDS = ['king', 'computer', 'happy', 'science', 'money']
    for word in TEST_WORDS:
        if word in word_to_idx:
            similar = find_similar_words(word, embeddings, word_to_idx, idx_to_word, top_k=5)
            sim_str = ', '.join([f"{w}" for w, s in similar])
            print(f"   {word}: {sim_str}")
    
    print(f"\n{'='*60}")
    print("Part 1 Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
