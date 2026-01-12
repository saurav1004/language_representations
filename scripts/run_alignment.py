#!/usr/bin/env python3
"""
Run Part 3: Cross-lingual Alignment (English-Hindi)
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
    evaluate_bdi,
    translate_words
)

# Paths
EN_EMBEDDINGS_PATH = Path('data/embeddings/cc.en.300.vec')
HI_EMBEDDINGS_PATH = Path('data/embeddings/cc.hi.300.vec')
TRAIN_DICT_PATH = Path('data/evaluation/muse_en_hi_train.txt')
TEST_DICT_PATH = Path('data/evaluation/muse_en_hi_test.txt')

def main():
    print("=" * 60)
    print("Part 3: Cross-lingual Alignment (English-Hindi)")
    print("=" * 60)
    
    # Load English embeddings
    print("\n1. Loading English embeddings...")
    en_emb, en_w2i, en_i2w = load_fasttext_embeddings(str(EN_EMBEDDINGS_PATH), max_words=50000)
    
    # Load Hindi embeddings
    print("\n2. Loading Hindi embeddings...")
    hi_emb, hi_w2i, hi_i2w = load_fasttext_embeddings(str(HI_EMBEDDINGS_PATH), max_words=50000)
    
    # Load dictionaries
    print("\n3. Loading MUSE dictionaries...")
    train_idx_pairs, train_word_pairs = load_bilingual_dictionary(
        str(TRAIN_DICT_PATH), en_w2i, hi_w2i, max_pairs=5000
    )
    test_idx_pairs, test_word_pairs = load_bilingual_dictionary(
        str(TEST_DICT_PATH), en_w2i, hi_w2i
    )
    
    print(f"   Training pairs: {len(train_idx_pairs)}")
    print(f"   Test pairs: {len(test_idx_pairs)}")
    print("\n   Sample training pairs:")
    for en, hi in train_word_pairs[:5]:
        print(f"      {en}  {hi}")
    
    # Learn Procrustes alignment
    print("\n" + "=" * 60)
    print("4. Learning Procrustes Alignment")
    print("=" * 60)
    W = procrustes_alignment(en_emb, hi_emb, train_idx_pairs)
    
    # Apply alignment
    en_aligned = apply_alignment(en_emb, W)
    
    # Evaluate with BDI
    print("\n" + "=" * 60)
    print("5. Evaluating Bilingual Dictionary Induction")
    print("=" * 60)
    
    print("\n   Using CSLS:")
    bdi_csls = evaluate_bdi(
        en_aligned, hi_emb,
        test_idx_pairs, hi_i2w,
        use_csls=True,
        ks=[1, 5, 10]
    )
    
    print("\n   Using Cosine:")
    bdi_cos = evaluate_bdi(
        en_aligned, hi_emb,
        test_idx_pairs, hi_i2w,
        use_csls=False,
        ks=[1, 5, 10]
    )
    
    # Demo translations
    print("\n" + "=" * 60)
    print("6. Translation Demo")
    print("=" * 60)
    
    TEST_WORDS = ['water', 'food', 'school', 'love', 'computer']
    
    translations = translate_words(
        TEST_WORDS,
        en_emb, hi_emb, W,
        en_w2i, hi_i2w,
        top_k=3,
        use_csls=True
    )
    
    print("\n   English  Hindi:")
    for word, trans_list in translations.items():
        trans_str = ', '.join([t for t, s in trans_list])
        print(f"      {word}: {trans_str}")
    
    # Summary
    print("\n" + "=" * 60)
    print("CROSS-LINGUAL ALIGNMENT SUMMARY")
    print("=" * 60)
    print(f"\n   Method     P@1      P@5      P@10")
    print(f"   ---------------------------------")
    print(f"   CSLS       {bdi_csls['P@1']:.1f}%    {bdi_csls['P@5']:.1f}%    {bdi_csls['P@10']:.1f}%")
    print(f"   Cosine     {bdi_cos['P@1']:.1f}%    {bdi_cos['P@5']:.1f}%    {bdi_cos['P@10']:.1f}%")
    
    print(f"\n{'='*60}")
    print("Part 3 Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
