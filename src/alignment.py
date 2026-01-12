"""
Cross-lingual Alignment Module
==============================
Procrustes analysis for aligning word embeddings across languages.
Includes CSLS retrieval and bilingual dictionary induction evaluation.
"""

import numpy as np
from scipy.linalg import orthogonal_procrustes
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

def load_bilingual_dictionary(
    filepath: str,
    src_word_to_idx: Dict[str, int],
    tgt_word_to_idx: Dict[str, int],
    max_pairs: int = None
) -> Tuple[List[Tuple[int, int]], List[Tuple[str, str]]]:
    """
    Load bilingual dictionary and filter to known vocabulary.
    
    Args:
        filepath: Path to dictionary file (format: src_word<tab>tgt_word)
        src_word_to_idx: Source language vocabulary
        tgt_word_to_idx: Target language vocabulary
        max_pairs: Maximum pairs to load
    
    Returns:
        Tuple of:
            - List of (src_idx, tgt_idx) pairs
            - List of (src_word, tgt_word) pairs
    """
    idx_pairs = []
    word_pairs = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                src_word, tgt_word = parts[0], parts[1]
                
                if src_word in src_word_to_idx and tgt_word in tgt_word_to_idx:
                    src_idx = src_word_to_idx[src_word]
                    tgt_idx = tgt_word_to_idx[tgt_word]
                    idx_pairs.append((src_idx, tgt_idx))
                    word_pairs.append((src_word, tgt_word))
                    
                    if max_pairs and len(idx_pairs) >= max_pairs:
                        break
    
    print(f"Loaded {len(idx_pairs)} translation pairs from dictionary")
    return idx_pairs, word_pairs

def procrustes_alignment(
    src_embeddings: np.ndarray,
    tgt_embeddings: np.ndarray,
    dictionary_pairs: List[Tuple[int, int]]
) -> np.ndarray:
    """
    Learn orthogonal Procrustes alignment from source to target space.
    
    Finds W = argmin ||X_src @ W - X_tgt||_F subject to W^T @ W = I
    
    This preserves the structure of the source embedding space while
    aligning it with the target space using seed translation pairs.
    
    Args:
        src_embeddings: Source language embeddings (vocab_size, dim)
        tgt_embeddings: Target language embeddings (vocab_size, dim)
        dictionary_pairs: List of (src_idx, tgt_idx) training pairs
    
    Returns:
        Orthogonal transformation matrix W of shape (dim, dim)
    """
    # Extract aligned subsets
    src_indices = [p[0] for p in dictionary_pairs]
    tgt_indices = [p[1] for p in dictionary_pairs]
    
    X_src = src_embeddings[src_indices]
    X_tgt = tgt_embeddings[tgt_indices]
    
    # Normalize (important for stability)
    X_src = X_src / np.linalg.norm(X_src, axis=1, keepdims=True)
    X_tgt = X_tgt / np.linalg.norm(X_tgt, axis=1, keepdims=True)
    
    # Solve Procrustes problem: W = argmin ||X_src @ W - X_tgt||_F
    # Solution: W = U @ V^T where X_src^T @ X_tgt = U @ S @ V^T
    W, _ = orthogonal_procrustes(X_src, X_tgt)
    
    print(f"Learned Procrustes alignment using {len(dictionary_pairs)} pairs")
    print(f"  Transformation matrix shape: {W.shape}")
    
    return W

def apply_alignment(embeddings: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    Apply learned alignment transformation.
    
    Args:
        embeddings: Source embeddings to transform
        W: Orthogonal transformation matrix
    
    Returns:
        Aligned embeddings
    """
    return embeddings @ W

def csls_similarity(
    src_embeddings: np.ndarray,
    tgt_embeddings: np.ndarray,
    k: int = 10
) -> np.ndarray:
    """
    Compute Cross-domain Similarity Local Scaling (CSLS) scores.
    
    CSLS reduces hubness problem where some target vectors are similar
    to many source vectors regardless of true semantic similarity.
    
    CSLS(x, y) = 2*cos(x,y) - mean_k(cos(x, NN_k(x))) - mean_k(cos(y, NN_k(y)))
    
    Args:
        src_embeddings: Normalized source embeddings
        tgt_embeddings: Normalized target embeddings
        k: Number of neighbors for mean similarity
    
    Returns:
        CSLS similarity matrix (n_src, n_tgt)
    """
    # Normalize embeddings
    src_norm = src_embeddings / np.linalg.norm(src_embeddings, axis=1, keepdims=True)
    tgt_norm = tgt_embeddings / np.linalg.norm(tgt_embeddings, axis=1, keepdims=True)
    
    # Cosine similarities
    sim_matrix = src_norm @ tgt_norm.T  # (n_src, n_tgt)
    
    # Mean similarity to k nearest target neighbors for each source
    src_to_tgt_mean = np.partition(sim_matrix, -k, axis=1)[:, -k:].mean(axis=1)  # (n_src,)
    
    # Mean similarity to k nearest source neighbors for each target
    tgt_to_src_mean = np.partition(sim_matrix, -k, axis=0)[-k:, :].mean(axis=0)  # (n_tgt,)
    
    # CSLS score
    csls = 2 * sim_matrix - src_to_tgt_mean[:, np.newaxis] - tgt_to_src_mean[np.newaxis, :]
    
    return csls

def evaluate_bdi(
    src_embeddings: np.ndarray,
    tgt_embeddings: np.ndarray,
    test_pairs: List[Tuple[int, int]],
    tgt_idx_to_word: Dict[int, str],
    use_csls: bool = True,
    ks: List[int] = [1, 5, 10]
) -> Dict:
    """
    Evaluate Bilingual Dictionary Induction (BDI).
    
    For each source word, retrieve nearest targets and check if
    the gold translation is among top-k predictions.
    
    Args:
        src_embeddings: Aligned source embeddings
        tgt_embeddings: Target embeddings
        test_pairs: List of (src_idx, tgt_idx) test pairs
        tgt_idx_to_word: Target index to word mapping
        use_csls: Whether to use CSLS (vs plain cosine)
        ks: List of k values for Precision@k
    
    Returns:
        Dictionary with P@k metrics and examples
    """
    # Normalize embeddings
    src_norm = src_embeddings / np.linalg.norm(src_embeddings, axis=1, keepdims=True)
    tgt_norm = tgt_embeddings / np.linalg.norm(tgt_embeddings, axis=1, keepdims=True)
    
    # Compute similarity matrix (either CSLS or cosine)
    if use_csls:
        sim_matrix = csls_similarity(src_embeddings, tgt_embeddings)
    else:
        sim_matrix = src_norm @ tgt_norm.T
    
    # Evaluate each test pair
    src_indices = [p[0] for p in test_pairs]
    gold_indices = [p[1] for p in test_pairs]
    
    # Get similarities for test source words
    test_sims = sim_matrix[src_indices]  # (n_test, n_tgt)
    
    # Get ranks of gold translations
    sorted_indices = np.argsort(-test_sims, axis=1)  # Descending
    
    results = {f'P@{k}': 0 for k in ks}
    examples = []
    
    for i, (gold_idx, rankings) in enumerate(zip(gold_indices, sorted_indices)):
        rank = np.where(rankings == gold_idx)[0]
        if len(rank) > 0:
            rank = rank[0] + 1  # 1-indexed
            for k in ks:
                if rank <= k:
                    results[f'P@{k}'] += 1
        
        # Store example for first few
        if i < 10:
            pred_idx = rankings[0]
            examples.append({
                'src_idx': src_indices[i],
                'gold_idx': gold_idx,
                'gold_word': tgt_idx_to_word.get(gold_idx, '<UNK>'),
                'pred_idx': pred_idx,
                'pred_word': tgt_idx_to_word.get(pred_idx, '<UNK>'),
                'rank': int(rank[0] + 1) if len(rank) > 0 else -1
            })
    
    # Normalize to percentages
    n_test = len(test_pairs)
    for k in ks:
        results[f'P@{k}'] = 100 * results[f'P@{k}'] / n_test
    
    results['n_test_pairs'] = n_test
    results['examples'] = examples
    results['method'] = 'CSLS' if use_csls else 'cosine'
    
    print(f"BDI Evaluation ({results['method']}):")
    for k in ks:
        print(f"  P@{k}: {results[f'P@{k}']:.2f}%")
    
    return results

def translate_words(
    words: List[str],
    src_embeddings: np.ndarray,
    tgt_embeddings: np.ndarray,
    W: np.ndarray,
    src_word_to_idx: Dict[str, int],
    tgt_idx_to_word: Dict[int, str],
    top_k: int = 5,
    use_csls: bool = True
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Translate source words to target language.
    
    Args:
        words: List of source words to translate
        src_embeddings: Source embeddings
        tgt_embeddings: Target embeddings
        W: Alignment matrix
        src_word_to_idx: Source word to index
        tgt_idx_to_word: Target index to word
        top_k: Number of translations per word
        use_csls: Whether to use CSLS scoring
    
    Returns:
        Dictionary mapping source words to list of (translation, score)
    """
    # Apply alignment to source embeddings
    aligned_src = apply_alignment(src_embeddings, W)
    
    # Normalize
    aligned_src_norm = aligned_src / np.linalg.norm(aligned_src, axis=1, keepdims=True)
    tgt_norm = tgt_embeddings / np.linalg.norm(tgt_embeddings, axis=1, keepdims=True)
    
    results = {}
    
    for word in words:
        if word not in src_word_to_idx:
            results[word] = [("OOV", 0.0)]
            continue
        
        src_idx = src_word_to_idx[word]
        
        if use_csls:
            # Compute full CSLS for this word (simplified version)
            sims = aligned_src_norm[src_idx] @ tgt_norm.T
            mean_src = np.partition(sims, -10)[-10:].mean()
            
            # For each target, compute mean sim to 10 nearest sources
            all_sims = aligned_src_norm @ tgt_norm.T
            mean_tgt = np.partition(all_sims, -10, axis=0)[-10:, :].mean(axis=0)
            
            csls_scores = 2 * sims - mean_src - mean_tgt
            top_indices = np.argsort(-csls_scores)[:top_k]
            translations = [(tgt_idx_to_word[i], float(csls_scores[i])) for i in top_indices]
        else:
            sims = aligned_src_norm[src_idx] @ tgt_norm.T
            top_indices = np.argsort(-sims)[:top_k]
            translations = [(tgt_idx_to_word[i], float(sims[i])) for i in top_indices]
        
        results[word] = translations
    
    return results
