# %% [markdown]
# # Part 1: Co-occurrence Matrix & Word Embeddings
# 
# This notebook implements dense word representations from scratch using co-occurrence statistics.
# 
# **Key Steps:**
# 1. Load and preprocess English corpus from Leipzig Wortschatz
# 2. Build vocabulary with frequency filtering
# 3. Construct co-occurrence matrix with different window sizes
# 4. Apply PPMI normalization
# 5. Reduce dimensionality with SVD
# 6. Experiment with different parameters

# %%
import sys
sys.path.insert(0, '..')

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from src.preprocessing import (
    load_leipzig_corpus,
    clean_text,
    tokenize,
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
    compute_explained_variance,
    normalize_embeddings,
    save_embeddings
)

# Set plot style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')

# %% [markdown]
# ## 1. Load and Explore Corpus
# 
# Download from: https://wortschatz.uni-leipzig.de/en/download/English
# Place the `*-sentences.txt` file in `data/corpora/`

# %%
# Update this path to your corpus file
CORPUS_PATH = Path('../data/corpora/eng_news_2023_300K-sentences.txt')

# Check if file exists
if not CORPUS_PATH.exists():
    print(f"Corpus file not found: {CORPUS_PATH}")
    print("\nPlease download from Leipzig Wortschatz and extract to data/corpora/")
    print("Looking for available files...")
    
    corpus_dir = Path('../data/corpora')
    if corpus_dir.exists():
        files = list(corpus_dir.glob('*sentences*.txt'))
        print(f"Found {len(files)} potential corpus files:")
        for f in files:
            print(f"  {f}")
else:
    print(f"Loading corpus from: {CORPUS_PATH}")
    sentences = load_leipzig_corpus(str(CORPUS_PATH), max_sentences=300000)
    print(f"\nLoaded {len(sentences)} sentences")
    
    # Sample sentences
    print("\nSample sentences:")
    for i in range(3):
        print(f"  {i+1}. {sentences[i][:100]}...")

# %% [markdown]
# ## 2. Build Vocabulary

# %%
# Configuration
MIN_COUNT = 5        # Minimum word frequency
MAX_VOCAB = 50000    # Maximum vocabulary size

# Build vocabulary
print(f"Building vocabulary (min_count={MIN_COUNT}, max_vocab={MAX_VOCAB})...")
word_to_idx, idx_to_word = build_vocabulary(
    sentences,
    min_count=MIN_COUNT,
    max_vocab_size=MAX_VOCAB
)

# Get corpus statistics
stats = get_corpus_stats(sentences, word_to_idx)
print("\nCorpus Statistics:")
for k, v in stats.items():
    if isinstance(v, float):
        print(f"  {k}: {v:.4f}")
    else:
        print(f"  {k}: {v}")

# %%
# Show most common words
print("\nTop 20 most common words:")
for idx in range(20):
    print(f"  {idx+1}. {idx_to_word[idx]}")

# %% [markdown]
# ## 3. Window Size Experiments
# 
# We experiment with different context window sizes to understand their effect.

# %%
# Preprocess sentences to sequences
sequences = preprocess_corpus(sentences, word_to_idx)
vocab_size = len(word_to_idx)
print(f"\nPreprocessed {len(sequences)} sequences")
print(f"Vocabulary size: {vocab_size}")

# %%
# Test different window sizes
WINDOW_SIZES = [2, 5, 10]
cooccur_matrices = {}
ppmi_matrices = {}

for window in WINDOW_SIZES:
    print(f"\n{'='*50}")
    print(f"Building co-occurrence matrix with window={window}")
    print('='*50)
    
    # Build co-occurrence matrix
    cooccur = build_cooccurrence_matrix(
        sequences,
        vocab_size,
        window_size=window,
        distance_weighting=True
    )
    cooccur_matrices[window] = cooccur
    
    # Analyze statistics
    stats = analyze_cooccurrence_stats(cooccur, idx_to_word, top_k=5)
    print(f"\nShape: {stats['shape']}")
    print(f"Non-zero entries: {stats['nnz']:,}")
    print(f"Density: {stats['density']:.6f}")
    print("\nTop co-occurrences:")
    for w1, w2, score in stats['top_cooccurrences']:
        print(f"  {w1} - {w2}: {score:.4f}")
    
    # Compute PPMI
    print(f"\nComputing PPMI...")
    ppmi = compute_ppmi(cooccur)
    ppmi_matrices[window] = ppmi

# %% [markdown]
# ## 4. Dimensionality Reduction with SVD
# 
# We use truncated SVD to reduce the PPMI matrix to dense embeddings.

# %%
# Choose best window size based on analysis (typically 5)
BEST_WINDOW = 5
ppmi = ppmi_matrices[BEST_WINDOW]

# Compute explained variance for different dimensions
print("Computing explained variance ratio...")
dims, variances = compute_explained_variance(ppmi, max_components=400, step=50)

# Plot elbow curve
plt.figure(figsize=(10, 6))
plt.plot(dims, variances, 'b-o', linewidth=2, markersize=8)
plt.xlabel('Number of Components', fontsize=12)
plt.ylabel('Cumulative Explained Variance Ratio', fontsize=12)
plt.title('Elbow Curve for Dimensionality Selection', fontsize=14)
plt.grid(True, alpha=0.3)
plt.axhline(y=0.8, color='r', linestyle='--', label='80% variance')
plt.legend()
plt.tight_layout()
plt.savefig('../data/elbow_curve.png', dpi=150)
plt.show()

# %%
# Generate embeddings with different dimensions
DIMENSIONS = [50, 100, 200, 300]
embeddings_dict = {}

for dim in DIMENSIONS:
    print(f"\n{'='*50}")
    print(f"Generating {dim}-dimensional embeddings")
    print('='*50)
    
    embeddings = reduce_dimensions_svd(ppmi, n_components=dim)
    embeddings_dict[dim] = normalize_embeddings(embeddings)

# Save best embeddings
BEST_DIM = 300
save_embeddings(
    embeddings_dict[BEST_DIM],
    idx_to_word,
    f'../data/embeddings/cooccur_w{BEST_WINDOW}_d{BEST_DIM}.txt',
    binary=False
)

# %% [markdown]
# ## 5. Quick Quality Check

# %%
from src.evaluation import find_similar_words

# Test words
TEST_WORDS = ['king', 'computer', 'music', 'science', 'happy']

embeddings = embeddings_dict[BEST_DIM]

print("\nSimilar words (co-occurrence embeddings):")
print("="*50)

for word in TEST_WORDS:
    if word in word_to_idx:
        similar = find_similar_words(word, embeddings, word_to_idx, idx_to_word, top_k=5)
        similar_str = ', '.join([f"{w} ({s:.3f})" for w, s in similar])
        print(f"\n{word}: {similar_str}")
    else:
        print(f"\n{word}: NOT IN VOCABULARY")

# %% [markdown]
# ## 6. Summary of Window Size Effects
# 
# | Window Size | Characteristics | Best For |
# | 2 | Captures syntactic patterns | POS tagging, syntax |
# | 5 | Balanced semantic/syntactic | General purpose |
# | 10 | Broader semantic context | Topic modeling |

# %%
print("\nNotebook complete!")
print("Next: Run 02_embedding_evaluation.ipynb for detailed quality evaluation")
