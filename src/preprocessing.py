"""
Corpus Preprocessing Module
===========================
Functions for loading, cleaning, and tokenizing text corpora.
"""

import re
import os
from collections import Counter
from typing import List, Dict, Tuple, Iterator
from tqdm import tqdm

def load_leipzig_corpus(filepath: str, max_sentences: int = None) -> List[str]:
    """
    Load sentences from Leipzig Wortschatz corpus format.
    Format: Each line is "id<tab>sentence"
    
    Args:
        filepath: Path to the corpus file (e.g., *-sentences.txt)
        max_sentences: Maximum number of sentences to load (None for all)
    
    Returns:
        List of sentence strings
    """
    sentences = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for i, line in enumerate(tqdm(f, desc="Loading corpus")):
            if max_sentences and i >= max_sentences:
                break
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                sentences.append(parts[1])
    return sentences

def clean_text(text: str, lowercase: bool = True) -> str:
    """
    Clean and normalize text.
    
    Args:
        text: Input text string
        lowercase: Whether to convert to lowercase
    
    Returns:
        Cleaned text string
    """
    if lowercase:
        text = text.lower()
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    # Remove special characters but keep basic punctuation for sentence splitting
    text = re.sub(r'[^\w\s\.\,\!\?\-\']', ' ', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize(text: str, remove_punctuation: bool = True) -> List[str]:
    """
    Tokenize text into words.
    
    Args:
        text: Input text string
        remove_punctuation: Whether to remove punctuation tokens
    
    Returns:
        List of tokens
    """
    # Simple whitespace tokenization
    tokens = text.split()
    
    if remove_punctuation:
        # Remove punctuation from tokens
        tokens = [re.sub(r'[^\w\-]', '', t) for t in tokens]
        tokens = [t for t in tokens if t]  # Remove empty tokens
    
    return tokens

def build_vocabulary(
    sentences: List[str],
    min_count: int = 5,
    max_vocab_size: int = None
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    Build vocabulary from sentences with frequency filtering.
    
    Args:
        sentences: List of sentence strings
        min_count: Minimum word frequency to include in vocabulary
        max_vocab_size: Maximum vocabulary size (None for unlimited)
    
    Returns:
        Tuple of (word_to_idx, idx_to_word) dictionaries
    """
    # Count word frequencies
    word_counts = Counter()
    for sentence in tqdm(sentences, desc="Counting words"):
        tokens = tokenize(clean_text(sentence))
        word_counts.update(tokens)
    
    # Filter by minimum count
    filtered_words = [(w, c) for w, c in word_counts.items() if c >= min_count]
    
    # Sort by frequency (descending)
    filtered_words.sort(key=lambda x: x[1], reverse=True)
    
    # Limit vocabulary size if specified
    if max_vocab_size:
        filtered_words = filtered_words[:max_vocab_size]
    
    # Build mappings
    word_to_idx = {word: idx for idx, (word, _) in enumerate(filtered_words)}
    idx_to_word = {idx: word for word, idx in word_to_idx.items()}
    
    print(f"Vocabulary size: {len(word_to_idx)} words")
    print(f"Filtered {len(word_counts) - len(word_to_idx)} words with count < {min_count}")
    
    return word_to_idx, idx_to_word

def preprocess_corpus(
    sentences: List[str],
    word_to_idx: Dict[str, int]
) -> List[List[int]]:
    """
    Convert sentences to sequences of word indices.
    
    Args:
        sentences: List of sentence strings
        word_to_idx: Word to index mapping
    
    Returns:
        List of token index sequences
    """
    sequences = []
    for sentence in tqdm(sentences, desc="Preprocessing"):
        tokens = tokenize(clean_text(sentence))
        indices = [word_to_idx[t] for t in tokens if t in word_to_idx]
        if indices:  # Only add non-empty sequences
            sequences.append(indices)
    return sequences

def get_corpus_stats(sentences: List[str], word_to_idx: Dict[str, int]) -> Dict:
    """
    Compute corpus statistics.
    
    Args:
        sentences: List of sentence strings
        word_to_idx: Word to index mapping
    
    Returns:
        Dictionary with corpus statistics
    """
    total_tokens = 0
    oov_tokens = 0
    sentence_lengths = []
    
    for sentence in sentences:
        tokens = tokenize(clean_text(sentence))
        sentence_lengths.append(len(tokens))
        for t in tokens:
            total_tokens += 1
            if t not in word_to_idx:
                oov_tokens += 1
    
    import numpy as np
    return {
        'num_sentences': len(sentences),
        'vocab_size': len(word_to_idx),
        'total_tokens': total_tokens,
        'oov_tokens': oov_tokens,
        'oov_rate': oov_tokens / total_tokens if total_tokens > 0 else 0,
        'avg_sentence_length': np.mean(sentence_lengths),
        'median_sentence_length': np.median(sentence_lengths),
    }
