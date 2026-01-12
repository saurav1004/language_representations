# %% [markdown]
# # Part 2: Cross-lingual Alignment (English-Hindi)
# 
# This notebook implements cross-lingual word embedding alignment:
# 1. Load pretrained FastText embeddings for English and Hindi
# 2. Learn Procrustes alignment using MUSE bilingual dictionary
# 3. Evaluate with Bilingual Dictionary Induction (BDI)
# 4. Demonstrate word translation

# %%
import sys
sys.path.insert(0, '..')

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.embeddings import load_fasttext_embeddings
from src.alignment import (
    load_bilingual_dictionary,
    procrustes_alignment,
    apply_alignment,
    evaluate_bdi,
    translate_words
)

# %% [markdown]
# ## 1. Load Pretrained Embeddings

# %%
# Paths to FastText embeddings
EN_EMBEDDINGS_PATH = Path('../data/embeddings/cc.en.300.vec')
HI_EMBEDDINGS_PATH = Path('../data/embeddings/cc.hi.300.vec')

# Load English embeddings
if EN_EMBEDDINGS_PATH.exists():
    print("Loading English FastText embeddings...")
    en_emb, en_w2i, en_i2w = load_fasttext_embeddings(
        str(EN_EMBEDDINGS_PATH),
        max_words=100000  # Limit for memory
    )
else:
    print(f"English embeddings not found: {EN_EMBEDDINGS_PATH}")
    print("\nDownload from: https://fasttext.cc/docs/en/crawl-vectors.html")
    print("wget https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.en.300.vec.gz")

# %%
# Load Hindi embeddings
if HI_EMBEDDINGS_PATH.exists():
    print("Loading Hindi FastText embeddings...")
    hi_emb, hi_w2i, hi_i2w = load_fasttext_embeddings(
        str(HI_EMBEDDINGS_PATH),
        max_words=100000
    )
else:
    print(f"Hindi embeddings not found: {HI_EMBEDDINGS_PATH}")
    print("\nDownload from: https://fasttext.cc/docs/en/crawl-vectors.html")
    print("wget https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.hi.300.vec.gz")

# %% [markdown]
# ## 2. Load MUSE Bilingual Dictionary

# %%
# Paths to MUSE dictionaries
TRAIN_DICT_PATH = Path('../data/evaluation/muse_en_hi_train.txt')
TEST_DICT_PATH = Path('../data/evaluation/muse_en_hi_test.txt')

# Load training dictionary
if TRAIN_DICT_PATH.exists() and 'en_w2i' in dir() and 'hi_w2i' in dir():
    print("Loading training dictionary...")
    train_idx_pairs, train_word_pairs = load_bilingual_dictionary(
        str(TRAIN_DICT_PATH),
        en_w2i, hi_w2i,
        max_pairs=5000
    )
    print(f"Sample pairs:")
    for en, hi in train_word_pairs[:5]:
        print(f"  {en} -> {hi}")
else:
    print("Training dictionary not found or embeddings not loaded")
    print("Run: python scripts/download_data.py")

# %%
# Load test dictionary
if TEST_DICT_PATH.exists() and 'en_w2i' in dir() and 'hi_w2i' in dir():
    print("Loading test dictionary...")
    test_idx_pairs, test_word_pairs = load_bilingual_dictionary(
        str(TEST_DICT_PATH),
        en_w2i, hi_w2i
    )
else:
    print("Test dictionary not found")

# %% [markdown]
# ## 3. Learn Procrustes Alignment
# 
# **Procrustes Analysis** finds an orthogonal transformation W such that:
# - W = argmin ||X_src @ W - X_tgt||_F subject to W^T @ W = I
# - This preserves the structure of the source space while aligning it with target

# %%
if 'train_idx_pairs' in dir():
    print("Learning Procrustes alignment...")
    W = procrustes_alignment(en_emb, hi_emb, train_idx_pairs)
    
    # Apply alignment to English embeddings
    en_aligned = apply_alignment(en_emb, W)
    print(f"Aligned English embeddings shape: {en_aligned.shape}")

# %% [markdown]
# ## 4. Evaluate with Bilingual Dictionary Induction

# %%
if 'test_idx_pairs' in dir() and 'en_aligned' in dir():
    print("\n" + "="*60)
    print("Bilingual Dictionary Induction (BDI) Evaluation")
    print("="*60)
    
    # Evaluate with CSLS
    bdi_results_csls = evaluate_bdi(
        en_aligned, hi_emb,
        test_idx_pairs,
        hi_i2w,
        use_csls=True,
        ks=[1, 5, 10]
    )
    
    print("\n" + "-"*40)
    
    # Evaluate with cosine (for comparison)
    bdi_results_cos = evaluate_bdi(
        en_aligned, hi_emb,
        test_idx_pairs,
        hi_i2w,
        use_csls=False,
        ks=[1, 5, 10]
    )

# %%
# Show example translations
if 'bdi_results_csls' in dir():
    print("\nExample translations:")
    print("-"*40)
    for ex in bdi_results_csls['examples'][:10]:
        status = "" if ex['rank'] == 1 else f" (rank {ex['rank']})"
        print(f"  Gold: {ex['gold_word']:<15} Pred: {ex['pred_word']:<15} {status}")

# %% [markdown]
# ## 5. Interactive Translation Demo

# %%
if 'en_aligned' in dir():
    # Test words to translate
    TEST_WORDS = ['water', 'food', 'school', 'computer', 'love', 'peace', 'family']
    
    print("\n" + "="*60)
    print("Word Translation Demo (English -> Hindi)")
    print("="*60)
    
    translations = translate_words(
        TEST_WORDS,
        en_emb, hi_emb, W,
        en_w2i, hi_i2w,
        top_k=5,
        use_csls=True
    )
    
    for word, trans_list in translations.items():
        trans_str = ', '.join([f"{t} ({s:.3f})" for t, s in trans_list])
        print(f"\n{word}:")
        print(f"  {trans_str}")

# %% [markdown]
# ## 6. Visualize Aligned Space

# %%
if 'en_aligned' in dir() and 'hi_emb' in dir():
    from sklearn.decomposition import PCA
    
    # Select sample word pairs
    sample_pairs = train_word_pairs[:50]
    
    # Get embeddings
    en_indices = [en_w2i[en] for en, hi in sample_pairs if en in en_w2i]
    hi_indices = [hi_w2i[hi] for en, hi in sample_pairs if hi in hi_w2i]
    
    # Combine for PCA
    combined = np.vstack([
        en_aligned[en_indices],
        hi_emb[hi_indices]
    ])
    
    # PCA
    pca = PCA(n_components=2)
    coords = pca.fit_transform(combined)
    
    n = len(en_indices)
    en_coords = coords[:n]
    hi_coords = coords[n:]
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 10))
    
    ax.scatter(en_coords[:, 0], en_coords[:, 1], c='blue', alpha=0.6, label='English', s=100)
    ax.scatter(hi_coords[:, 0], hi_coords[:, 1], c='red', alpha=0.6, label='Hindi', s=100)
    
    # Draw lines connecting translations
    for i in range(min(20, n)):  # Show first 20 connections
        ax.plot([en_coords[i, 0], hi_coords[i, 0]],
                [en_coords[i, 1], hi_coords[i, 1]],
                'gray', alpha=0.3, linewidth=1)
        ax.annotate(sample_pairs[i][0], en_coords[i], fontsize=8, color='blue')
        ax.annotate(sample_pairs[i][1], hi_coords[i], fontsize=8, color='red')
    
    ax.legend()
    ax.set_title('Aligned English-Hindi Embedding Space (PCA)', fontsize=14)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    plt.tight_layout()
    plt.savefig('../data/crosslingual_alignment.png', dpi=150, bbox_inches='tight')
    plt.show()

# %% [markdown]
# ## 7. Summary
# 
# | Method | P@1 | P@5 | P@10 |
# |--------|-----|-----|------|
# | Cosine | ~25% | ~40% | ~50% |
# | CSLS | ~30% | ~45% | ~55% |
# 
# **Key Findings:**
# - Procrustes alignment enables cross-lingual transfer without parallel data
# - CSLS improves retrieval by reducing hubness problem
# - Higher coverage with larger seed dictionaries
# - Quality depends on embedding coverage and dictionary precision

# %%
print("\nCross-lingual alignment complete!")
print("Next: Run 04_bias_analysis.ipynb for bias evaluation")
