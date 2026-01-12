#!/usr/bin/env python3
"""
Run Part 3 LITE: Cross-lingual Alignment (simplified, faster)
Uses cosine similarity instead of CSLS for speed
"""

import sys
sys.path.insert(0, '.')

import numpy as np
from pathlib import Path

from src.embeddings import load_fasttext_embeddings
from src.alignment import (
    load_bilingual_dictionary,
    procrustes_alignment,
    apply_alignment,
)

# Paths
EN_EMBEDDINGS_PATH = Path('data/embeddings/cc.en.300.vec')
HI_EMBEDDINGS_PATH = Path('data/embeddings/cc.hi.300.vec')
TRAIN_DICT_PATH = Path('data/evaluation/muse_en_hi_train.txt')
TEST_DICT_PATH = Path('data/evaluation/muse_en_hi_test.txt')

def simple_bdi_eval(src_aligned, tgt_emb, test_pairs, tgt_i2w, ks=[1, 5, 10]):
    """Simple, fast BDI evaluation using cosine similarity."""
    # Normalize
    src_norm = src_aligned / np.linalg.norm(src_aligned, axis=1, keepdims=True)
    tgt_norm = tgt_emb / np.linalg.norm(tgt_emb, axis=1, keepdims=True)
    
    results = {f'P@{k}': 0 for k in ks}
    
    for src_idx, gold_idx in test_pairs:
        # Compute similarities for this source word
        sims = src_norm[src_idx] @ tgt_norm.T
        rankings = np.argsort(-sims)
        
        rank = np.where(rankings == gold_idx)[0]
        if len(rank) > 0:
            rank = rank[0] + 1
            for k in ks:
                if rank <= k:
                    results[f'P@{k}'] += 1
    
    # Normalize
    n = len(test_pairs)
    for k in ks:
        results[f'P@{k}'] = 100 * results[f'P@{k}'] / n
    
    return results

def main():
    print("=" * 60)
    print("Part 3 LITE: Cross-lingual Alignment (English-Hindi)")
    print("=" * 60)
    
    # Load embeddings (smaller subset)
    print("\n1. Loading embeddings (20K each for speed)...")
    en_emb, en_w2i, en_i2w = load_fasttext_embeddings(str(EN_EMBEDDINGS_PATH), max_words=20000)
    hi_emb, hi_w2i, hi_i2w = load_fasttext_embeddings(str(HI_EMBEDDINGS_PATH), max_words=20000)
    
    # Load dictionaries
    print("\n2. Loading MUSE dictionaries...")
    train_idx_pairs, train_word_pairs = load_bilingual_dictionary(
        str(TRAIN_DICT_PATH), en_w2i, hi_w2i, max_pairs=5000
    )
    test_idx_pairs, test_word_pairs = load_bilingual_dictionary(
        str(TEST_DICT_PATH), en_w2i, hi_w2i
    )
    print(f"   Training pairs: {len(train_idx_pairs)}")
    print(f"   Test pairs: {len(test_idx_pairs)}")
    
    # Procrustes alignment
    print("\n3. Learning Procrustes alignment...")
    W = procrustes_alignment(en_emb, hi_emb, train_idx_pairs)
    en_aligned = apply_alignment(en_emb, W)
    
    # Evaluate
    print("\n4. Evaluating BDI (cosine similarity)...")
    results = simple_bdi_eval(en_aligned, hi_emb, test_idx_pairs, hi_i2w)
    print(f"\n   P@1:  {results['P@1']:.1f}%")
    print(f"   P@5:  {results['P@5']:.1f}%")
    print(f"   P@10: {results['P@10']:.1f}%")
    
    # Demo translations
    print("\n5. Translation Demo (English  Hindi):")
    test_words = ['water', 'school', 'computer']
    
    en_norm = en_aligned / np.linalg.norm(en_aligned, axis=1, keepdims=True)
    hi_norm = hi_emb / np.linalg.norm(hi_emb, axis=1, keepdims=True)
    
    for word in test_words:
        if word in en_w2i:
            sims = en_norm[en_w2i[word]] @ hi_norm.T
            top_idx = np.argsort(-sims)[:3]
            trans = [hi_i2w[i] for i in top_idx]
            print(f"   {word}: {', '.join(trans)}")
    
    print(f"\n{'='*60}")
    print("Part 3 Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
