"""
Co-occurrence Matrix Module
===========================
Build co-occurrence matrices from text with configurable window sizes.
Includes PPMI (Positive Pointwise Mutual Information) normalization.
"""

import numpy as np
from scipy import sparse
from typing import Dict, List, Tuple
from tqdm import tqdm

def build_cooccurrence_matrix(
    sequences: List[List[int]],
    vocab_size: int,
    window_size: int = 5,
    symmetric: bool = True,
    distance_weighting: bool = True
) -> sparse.csr_matrix:
    """
    Build a co-occurrence matrix from token sequences.
    
    "You shall know a word by the company it keeps" - J.R. Firth
    
    Args:
        sequences: List of token index sequences
        vocab_size: Size of vocabulary
        window_size: Context window size (on each side)
        symmetric: If True, count both directions equally
        distance_weighting: If True, weight by inverse distance
    
    Returns:
        Sparse co-occurrence matrix of shape (vocab_size, vocab_size)
    """
    # Use dictionary of dictionaries for efficient sparse construction
    cooccur = {}
    
    for sequence in tqdm(sequences, desc=f"Building co-occurrence (window={window_size})"):
        seq_len = len(sequence)
        
        for i, center_word in enumerate(sequence):
            # Initialize dictionary for center word if needed
            if center_word not in cooccur:
                cooccur[center_word] = {}
            
            # Look at context window
            start = max(0, i - window_size)
            end = min(seq_len, i + window_size + 1)
            
            for j in range(start, end):
                if i == j:
                    continue
                    
                context_word = sequence[j]
                distance = abs(i - j)
                
                # Weight by inverse distance (closer words get higher weight)
                if distance_weighting:
                    weight = 1.0 / distance
                else:
                    weight = 1.0
                
                if context_word not in cooccur[center_word]:
                    cooccur[center_word][context_word] = 0.0
                cooccur[center_word][context_word] += weight
    
    # Convert to sparse matrix
    rows, cols, data = [], [], []
    for i, context_dict in cooccur.items():
        for j, count in context_dict.items():
            rows.append(i)
            cols.append(j)
            data.append(count)
    
    matrix = sparse.csr_matrix(
        (data, (rows, cols)),
        shape=(vocab_size, vocab_size),
        dtype=np.float32
    )
    
    # Make symmetric if requested
    if symmetric:
        matrix = (matrix + matrix.T) / 2
    
    return matrix

def compute_ppmi(
    cooccur_matrix: sparse.csr_matrix,
    alpha: float = 0.75,
    shift: float = 0.0
) -> sparse.csr_matrix:
    """
    Compute Positive Pointwise Mutual Information (PPMI) matrix.
    
    PMI(w, c) = log(P(w,c) / (P(w) * P(c)))
    PPMI(w, c) = max(PMI(w, c) - shift, 0)
    
    Context distribution smoothing with alpha parameter helps reduce
    bias towards rare words (Levy et al., 2015).
    
    Args:
        cooccur_matrix: Co-occurrence count matrix
        alpha: Context distribution smoothing parameter (0.75 is typical)
        shift: Shift for SPPMI (Shifted PPMI)
    
    Returns:
        PPMI matrix (sparse)
    """
    # Convert to float for calculations
    cooccur = cooccur_matrix.astype(np.float64)
    
    # Total co-occurrence count
    total = cooccur.sum()
    
    # Word probabilities P(w) - sum of rows
    word_probs = np.array(cooccur.sum(axis=1)).flatten() / total
    
    # Context probabilities P(c) - sum of columns with smoothing
    context_counts = np.array(cooccur.sum(axis=0)).flatten()
    context_counts_smooth = np.power(context_counts, alpha)
    context_probs = context_counts_smooth / context_counts_smooth.sum()
    
    # Compute PMI for non-zero entries
    cooccur_coo = cooccur.tocoo()
    
    # P(w,c) for each non-zero entry
    p_wc = cooccur_coo.data / total
    
    # P(w) * P(c) for each entry
    p_w = word_probs[cooccur_coo.row]
    p_c = context_probs[cooccur_coo.col]
    
    # PMI = log(P(w,c) / (P(w) * P(c)))
    # Add small epsilon to avoid log(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        pmi = np.log2(p_wc / (p_w * p_c + 1e-10) + 1e-10)
    
    # PPMI: max(PMI - shift, 0)
    ppmi_data = np.maximum(pmi - shift, 0)
    
    # Remove zeros after PPMI (they don't contribute)
    nonzero_mask = ppmi_data > 0
    
    ppmi_matrix = sparse.csr_matrix(
        (ppmi_data[nonzero_mask], 
         (cooccur_coo.row[nonzero_mask], cooccur_coo.col[nonzero_mask])),
        shape=cooccur.shape,
        dtype=np.float32
    )
    
    print(f"PPMI matrix: {ppmi_matrix.nnz} non-zero entries "
          f"({100 * ppmi_matrix.nnz / (cooccur.shape[0]**2):.4f}% density)")
    
    return ppmi_matrix

def analyze_cooccurrence_stats(
    matrix: sparse.csr_matrix,
    idx_to_word: Dict[int, str],
    top_k: int = 10
) -> Dict:
    """
    Analyze co-occurrence matrix statistics.
    
    Args:
        matrix: Co-occurrence or PPMI matrix
        idx_to_word: Index to word mapping
        top_k: Number of top co-occurrences to show
    
    Returns:
        Dictionary with statistics
    """
    # Convert to COO for analysis
    coo = matrix.tocoo()
    
    # Find top co-occurrences
    top_indices = np.argsort(coo.data)[-top_k:][::-1]
    top_pairs = []
    for idx in top_indices:
        w1 = idx_to_word.get(coo.row[idx], '<UNK>')
        w2 = idx_to_word.get(coo.col[idx], '<UNK>')
        score = coo.data[idx]
        top_pairs.append((w1, w2, score))
    
    # Row sums (word frequencies in co-occurrence context)
    row_sums = np.array(matrix.sum(axis=1)).flatten()
    
    return {
        'shape': matrix.shape,
        'nnz': matrix.nnz,
        'density': matrix.nnz / (matrix.shape[0] * matrix.shape[1]),
        'mean_value': coo.data.mean(),
        'max_value': coo.data.max(),
        'min_nonzero_value': coo.data.min(),
        'top_cooccurrences': top_pairs,
    }
