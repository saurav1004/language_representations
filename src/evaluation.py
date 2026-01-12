"""
Evaluation Module
=================
Functions for evaluating embedding quality using:
- Word similarity benchmarks (SimLex-999, WordSim-353)
- Word analogies
- Clustering analysis
- Visualization
"""

import numpy as np
from scipy.stats import spearmanr, pearsonr
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from typing import Dict, List, Tuple, Optional
import os

def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.
    
    Args:
        v1, v2: Input vectors
    
    Returns:
        Cosine similarity score
    """
    dot = np.dot(v1, v2)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)

def batch_cosine_similarity(embeddings: np.ndarray, query_idx: int, normalize: bool = True) -> np.ndarray:
    """
    Compute cosine similarity between query and all embeddings.
    
    Args:
        embeddings: Embedding matrix (vocab_size, dim)
        query_idx: Index of query word
        normalize: If True, normalize embeddings first
    
    Returns:
        Array of similarities for all words
    """
    if normalize:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        embeddings = embeddings / norms
    
    query = embeddings[query_idx]
    similarities = embeddings @ query
    return similarities

def find_similar_words(
    word: str,
    embeddings: np.ndarray,
    word_to_idx: Dict[str, int],
    idx_to_word: Dict[int, str],
    top_k: int = 10
) -> List[Tuple[str, float]]:
    """
    Find most similar words to a query word.
    
    Args:
        word: Query word
        embeddings: Embedding matrix
        word_to_idx: Word to index mapping
        idx_to_word: Index to word mapping
        top_k: Number of similar words to return
    
    Returns:
        List of (word, similarity) tuples
    """
    if word not in word_to_idx:
        return []
    
    query_idx = word_to_idx[word]
    similarities = batch_cosine_similarity(embeddings, query_idx)
    
    # Get top-k (excluding query itself)
    top_indices = np.argsort(similarities)[::-1][:top_k + 1]
    
    results = []
    for idx in top_indices:
        if idx != query_idx:
            results.append((idx_to_word[idx], float(similarities[idx])))
        if len(results) >= top_k:
            break
    
    return results

def load_simlex999(filepath: str) -> List[Tuple[str, str, float]]:
    """
    Load SimLex-999 dataset.
    
    Args:
        filepath: Path to SimLex-999.txt file
    
    Returns:
        List of (word1, word2, similarity) tuples
    """
    pairs = []
    with open(filepath, 'r', encoding='utf-8') as f:
        next(f)  # Skip header
        for line in f:
            parts = line.strip().split('\t')
            word1, word2 = parts[0].lower(), parts[1].lower()
            sim = float(parts[3])  # SimLex999 similarity score
            pairs.append((word1, word2, sim))
    return pairs

def load_wordsim353(filepath: str) -> List[Tuple[str, str, float]]:
    """
    Load WordSim-353 dataset.
    
    Args:
        filepath: Path to wordsim353.csv file
    
    Returns:
        List of (word1, word2, similarity) tuples
    """
    pairs = []
    with open(filepath, 'r', encoding='utf-8') as f:
        next(f)  # Skip header
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 3:
                word1, word2 = parts[0].lower(), parts[1].lower()
                sim = float(parts[2])
                pairs.append((word1, word2, sim))
    return pairs

def evaluate_similarity(
    embeddings: np.ndarray,
    word_to_idx: Dict[str, int],
    word_pairs: List[Tuple[str, str, float]],
    verbose: bool = True
) -> Dict:
    """
    Evaluate embeddings on word similarity benchmark.
    
    Args:
        embeddings: Embedding matrix
        word_to_idx: Word to index mapping
        word_pairs: List of (word1, word2, human_score) tuples
        verbose: Print results
    
    Returns:
        Dictionary with evaluation metrics
    """
    human_scores = []
    model_scores = []
    found_pairs = 0
    missing_pairs = []
    
    for word1, word2, human_sim in word_pairs:
        if word1 in word_to_idx and word2 in word_to_idx:
            idx1, idx2 = word_to_idx[word1], word_to_idx[word2]
            model_sim = cosine_similarity(embeddings[idx1], embeddings[idx2])
            human_scores.append(human_sim)
            model_scores.append(model_sim)
            found_pairs += 1
        else:
            missing_pairs.append((word1, word2))
    
    coverage = found_pairs / len(word_pairs) if word_pairs else 0
    
    if len(human_scores) < 2:
        return {
            'spearman_rho': 0.0,
            'spearman_p': 1.0,
            'pearson_r': 0.0,
            'pearson_p': 1.0,
            'coverage': coverage,
            'found_pairs': found_pairs,
            'total_pairs': len(word_pairs),
        }
    
    spearman_rho, spearman_p = spearmanr(human_scores, model_scores)
    pearson_r, pearson_p = pearsonr(human_scores, model_scores)
    
    if verbose:
        print(f"Evaluation Results:")
        print(f"  Coverage: {found_pairs}/{len(word_pairs)} ({coverage:.2%})")
        print(f"  Spearman : {spearman_rho:.4f} (p={spearman_p:.2e})")
        print(f"  Pearson r: {pearson_r:.4f} (p={pearson_p:.2e})")
    
    return {
        'spearman_rho': float(spearman_rho),
        'spearman_p': float(spearman_p),
        'pearson_r': float(pearson_r),
        'pearson_p': float(pearson_p),
        'coverage': coverage,
        'found_pairs': found_pairs,
        'total_pairs': len(word_pairs),
        'missing_sample': missing_pairs[:10] if missing_pairs else [],
    }

def word_analogy(
    embeddings: np.ndarray,
    word_to_idx: Dict[str, int],
    idx_to_word: Dict[int, str],
    word_a: str,
    word_b: str,
    word_c: str,
    top_k: int = 5
) -> List[Tuple[str, float]]:
    """
    Solve word analogy: a is to b as c is to ?
    
    Uses: d = b - a + c
    
    Args:
        embeddings: Embedding matrix
        word_to_idx: Word to index mapping
        idx_to_word: Index to word mapping
        word_a, word_b, word_c: Query words
        top_k: Number of results
    
    Returns:
        List of (word, score) tuples for top candidates
    """
    # Check if all words exist
    for w in [word_a, word_b, word_c]:
        if w not in word_to_idx:
            return []
    
    # Normalize embeddings
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    normalized = embeddings / norms
    
    # Compute: d = b - a + c
    idx_a, idx_b, idx_c = word_to_idx[word_a], word_to_idx[word_b], word_to_idx[word_c]
    query = normalized[idx_b] - normalized[idx_a] + normalized[idx_c]
    query = query / np.linalg.norm(query)
    
    # Find most similar
    similarities = normalized @ query
    
    # Exclude input words
    exclude = {idx_a, idx_b, idx_c}
    
    top_indices = np.argsort(similarities)[::-1]
    results = []
    for idx in top_indices:
        if idx not in exclude:
            results.append((idx_to_word[idx], float(similarities[idx])))
        if len(results) >= top_k:
            break
    
    return results

def cluster_embeddings(
    embeddings: np.ndarray,
    idx_to_word: Dict[int, str],
    n_clusters: int = 50,
    sample_per_cluster: int = 10
) -> Dict:
    """
    Cluster embeddings using K-means.
    
    Args:
        embeddings: Embedding matrix
        idx_to_word: Index to word mapping
        n_clusters: Number of clusters
        sample_per_cluster: Number of example words per cluster
    
    Returns:
        Dictionary with clustering results
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings)
    
    silhouette = silhouette_score(embeddings, labels, sample_size=min(10000, len(embeddings)))
    
    # Collect cluster examples
    cluster_examples = {}
    for cluster_id in range(n_clusters):
        cluster_indices = np.where(labels == cluster_id)[0]
        # Get words closest to cluster center
        center = kmeans.cluster_centers_[cluster_id]
        dists = np.linalg.norm(embeddings[cluster_indices] - center, axis=1)
        sorted_indices = cluster_indices[np.argsort(dists)][:sample_per_cluster]
        cluster_examples[cluster_id] = [idx_to_word[i] for i in sorted_indices]
    
    return {
        'n_clusters': n_clusters,
        'silhouette_score': float(silhouette),
        'cluster_sizes': [int((labels == i).sum()) for i in range(n_clusters)],
        'cluster_examples': cluster_examples,
    }

def visualize_embeddings_tsne(
    embeddings: np.ndarray,
    idx_to_word: Dict[int, str],
    words_to_plot: List[str] = None,
    word_to_idx: Dict[str, int] = None,
    perplexity: int = 30,
    max_iter: int = 1000
) -> Tuple[np.ndarray, List[str]]:
    """
    Create t-SNE visualization of embeddings.
    
    Args:
        embeddings: Embedding matrix
        idx_to_word: Index to word mapping
        words_to_plot: Optional list of specific words to plot
        word_to_idx: Required if words_to_plot is specified
        perplexity: t-SNE perplexity parameter
        n_iter: Number of iterations
    
    Returns:
        Tuple of (2D coordinates, word labels)
    """
    if words_to_plot and word_to_idx:
        indices = [word_to_idx[w] for w in words_to_plot if w in word_to_idx]
        embeddings_subset = embeddings[indices]
        labels = [idx_to_word[i] for i in indices]
    else:
        # Use random sample if dataset is too large
        max_samples = 5000
        if len(embeddings) > max_samples:
            indices = np.random.choice(len(embeddings), max_samples, replace=False)
            embeddings_subset = embeddings[indices]
            labels = [idx_to_word[i] for i in indices]
        else:
            embeddings_subset = embeddings
            labels = [idx_to_word[i] for i in range(len(embeddings))]
    
    tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=max_iter, random_state=42)
    coords = tsne.fit_transform(embeddings_subset)
    
    return coords, labels

def visualize_embeddings_pca(
    embeddings: np.ndarray,
    idx_to_word: Dict[int, str],
    n_components: int = 2
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """
    Create PCA visualization of embeddings.
    
    Args:
        embeddings: Embedding matrix
        idx_to_word: Index to word mapping
        n_components: Number of PCA components
    
    Returns:
        Tuple of (coordinates, word labels, explained variance ratio)
    """
    pca = PCA(n_components=n_components)
    coords = pca.fit_transform(embeddings)
    labels = [idx_to_word[i] for i in range(len(embeddings))]
    
    return coords, labels, pca.explained_variance_ratio_
