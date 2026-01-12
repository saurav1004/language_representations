"""
Embeddings Module
=================
Dimensionality reduction and embedding utilities.
Uses SVD to reduce co-occurrence/PPMI matrices to dense embeddings.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
from typing import Dict, Tuple, Optional
import os

def reduce_dimensions_svd(
    matrix: sparse.csr_matrix,
    n_components: int = 300,
    weighting: str = 'sqrt'
) -> np.ndarray:
    """
    Apply truncated SVD to reduce matrix dimensionality.
    
    For a matrix M = U * S * V^T, we typically use U * S^(weighting) as embeddings.
    
    Args:
        matrix: Sparse matrix (PPMI or co-occurrence)
        n_components: Target dimensionality (d)
        weighting: How to weight singular values:
            - 'sqrt': U * sqrt(S) (symmetric, balanced)
            - 'full': U * S (words get more weight)
            - 'none': U only (unit vectors)
    
    Returns:
        Dense embedding matrix of shape (vocab_size, n_components)
    """
    # Ensure matrix is float
    matrix = matrix.astype(np.float32)
    
    # Truncated SVD for large sparse matrices
    # Note: svds returns smallest singular values first, we want largest
    print(f"Running truncated SVD: {matrix.shape} -> {n_components} dimensions...")
    
    # clamp n_components to valid range
    max_components = min(matrix.shape) - 1
    if n_components >= max_components:
        n_components = max_components
        print(f"  Clamped n_components to {n_components}")
    
    U, S, Vt = svds(matrix, k=n_components)
    
    # svds returns in ascending order, reverse to descending
    idx = np.argsort(S)[::-1]
    S = S[idx]
    U = U[:, idx]
    
    # Apply weighting
    if weighting == 'sqrt':
        embeddings = U * np.sqrt(S)
    elif weighting == 'full':
        embeddings = U * S
    elif weighting == 'none':
        embeddings = U
    else:
        raise ValueError(f"Unknown weighting: {weighting}")
    
    print(f"  Explained variance ratio: {(S**2).sum() / (matrix.power(2).sum()):.4f}")
    print(f"  Embedding shape: {embeddings.shape}")
    
    return embeddings.astype(np.float32)

def compute_explained_variance(
    matrix: sparse.csr_matrix,
    max_components: int = 500,
    step: int = 50
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute explained variance for different numbers of components.
    Useful for choosing optimal dimensionality.
    
    Args:
        matrix: Sparse matrix
        max_components: Maximum components to test
        step: Step size between component counts
    
    Returns:
        Tuple of (component counts, cumulative explained variance ratios)
    """
    matrix = matrix.astype(np.float32)
    total_variance = matrix.power(2).sum()
    
    # Compute SVD for max components (we'll use subsets)
    max_k = min(max_components, min(matrix.shape) - 1)
    _, S, _ = svds(matrix, k=max_k)
    S = np.sort(S)[::-1]  # Sort descending
    
    # Compute cumulative variance for different component counts
    component_counts = list(range(step, max_k + 1, step))
    variances = []
    
    cumsum_s2 = np.cumsum(S**2)
    for k in component_counts:
        var_ratio = cumsum_s2[k-1] / total_variance
        variances.append(var_ratio)
    
    return np.array(component_counts), np.array(variances)

def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """
    L2 normalize embedding vectors (for cosine similarity = dot product).
    
    Args:
        embeddings: Embedding matrix of shape (vocab_size, dim)
    
    Returns:
        Normalized embeddings
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    # Avoid division by zero
    norms = np.maximum(norms, 1e-10)
    return embeddings / norms

def save_embeddings(
    embeddings: np.ndarray,
    idx_to_word: Dict[int, str],
    filepath: str,
    binary: bool = True
):
    """
    Save embeddings in word2vec format.
    
    Args:
        embeddings: Embedding matrix
        idx_to_word: Index to word mapping
        filepath: Output file path
        binary: If True, save as binary (faster to load)
    """
    vocab_size, dim = embeddings.shape
    
    with open(filepath, 'wb' if binary else 'w', encoding=None if binary else 'utf-8') as f:
        if binary:
            header = f"{vocab_size} {dim}\n"
            f.write(header.encode())
            for idx in range(vocab_size):
                word = idx_to_word[idx]
                f.write(word.encode())
                f.write(b' ')
                f.write(embeddings[idx].tobytes())
                f.write(b'\n')
        else:
            f.write(f"{vocab_size} {dim}\n")
            for idx in range(vocab_size):
                word = idx_to_word[idx]
                vec_str = ' '.join(f'{v:.6f}' for v in embeddings[idx])
                f.write(f"{word} {vec_str}\n")
    
    print(f"Saved embeddings to {filepath}")

def load_embeddings(filepath: str, binary: bool = True) -> Tuple[np.ndarray, Dict[str, int], Dict[int, str]]:
    """
    Load embeddings from word2vec format file.
    
    Args:
        filepath: Path to embeddings file
        binary: If True, load as binary
    
    Returns:
        Tuple of (embeddings, word_to_idx, idx_to_word)
    """
    word_to_idx = {}
    idx_to_word = {}
    vectors = []
    
    with open(filepath, 'rb' if binary else 'r', encoding=None if binary else 'utf-8') as f:
        header = f.readline()
        if binary:
            header = header.decode()
        vocab_size, dim = map(int, header.strip().split())
        
        for idx in range(vocab_size):
            if binary:
                word = []
                while True:
                    ch = f.read(1)
                    if ch == b' ':
                        break
                    word.append(ch)
                word = b''.join(word).decode()
                vec = np.frombuffer(f.read(dim * 4), dtype=np.float32)
                f.read(1)  # newline
            else:
                parts = f.readline().strip().split()
                word = parts[0]
                vec = np.array([float(x) for x in parts[1:]], dtype=np.float32)
            
            word_to_idx[word] = idx
            idx_to_word[idx] = word
            vectors.append(vec)
    
    embeddings = np.stack(vectors)
    print(f"Loaded {len(word_to_idx)} embeddings of dimension {dim}")
    
    return embeddings, word_to_idx, idx_to_word

def load_fasttext_embeddings(
    filepath: str,
    vocab: Optional[set] = None,
    max_words: int = None
) -> Tuple[np.ndarray, Dict[str, int], Dict[int, str]]:
    """
    Load pretrained FastText embeddings.
    
    Args:
        filepath: Path to FastText .vec file
        vocab: Optional set of words to load (for filtering)
        max_words: Maximum number of words to load
    
    Returns:
        Tuple of (embeddings, word_to_idx, idx_to_word)
    """
    word_to_idx = {}
    idx_to_word = {}
    vectors = []
    
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        # First line is header
        header = f.readline()
        n_words, dim = map(int, header.strip().split())
        
        idx = 0
        for line in f:
            if max_words and idx >= max_words:
                break
            
            parts = line.rstrip().split(' ')
            word = parts[0]
            
            # Skip if vocabulary filter provided and word not in it
            if vocab and word not in vocab:
                continue
            
            try:
                vec = np.array([float(x) for x in parts[1:]], dtype=np.float32)
                if len(vec) != dim:
                    continue  # Skip malformed lines
                
                word_to_idx[word] = idx
                idx_to_word[idx] = word
                vectors.append(vec)
                idx += 1
            except ValueError:
                continue  # Skip lines with parsing errors
    
    embeddings = np.stack(vectors)
    print(f"Loaded {len(word_to_idx)} FastText embeddings of dimension {dim}")
    
    return embeddings, word_to_idx, idx_to_word
