#!/usr/bin/env python3
"""
Medium Effort 3: Subword/Morphological Analysis
- Analyze how embeddings handle rare words
- Compare root words with derivatives
- Study morphological composition
- Evaluate FastText subword advantage
"""

import sys
sys.path.insert(0, '.')

import numpy as np
from pathlib import Path
from collections import defaultdict

from src.embeddings import load_fasttext_embeddings
from src.evaluation import cosine_similarity

# MORPHOLOGICAL TEST SETS

# Prefix variations
PREFIX_TESTS = {
    'un-': [
        ('happy', 'unhappy'),
        ('likely', 'unlikely'),
        ('able', 'unable'),
        ('fair', 'unfair'),
        ('certain', 'uncertain'),
    ],
    're-': [
        ('do', 'redo'),
        ('build', 'rebuild'),
        ('write', 'rewrite'),
        ('think', 'rethink'),
        ('consider', 'reconsider'),
    ],
    'dis-': [
        ('agree', 'disagree'),
        ('connect', 'disconnect'),
        ('appear', 'disappear'),
        ('like', 'dislike'),
        ('honest', 'dishonest'),
    ],
}

# Suffix variations
SUFFIX_TESTS = {
    '-ness': [
        ('happy', 'happiness'),
        ('sad', 'sadness'),
        ('kind', 'kindness'),
        ('dark', 'darkness'),
        ('weak', 'weakness'),
    ],
    '-tion/-sion': [
        ('create', 'creation'),
        ('discuss', 'discussion'),
        ('educate', 'education'),
        ('decide', 'decision'),
        ('connect', 'connection'),
    ],
    '-ly': [
        ('quick', 'quickly'),
        ('slow', 'slowly'),
        ('happy', 'happily'),
        ('careful', 'carefully'),
        ('beautiful', 'beautifully'),
    ],
    '-er (comparative)': [
        ('big', 'bigger'),
        ('small', 'smaller'),
        ('fast', 'faster'),
        ('strong', 'stronger'),
        ('high', 'higher'),
    ],
}

# Compound words
COMPOUND_TESTS = [
    ('sun', 'flower', 'sunflower'),
    ('book', 'store', 'bookstore'),
    ('foot', 'ball', 'football'),
    ('water', 'fall', 'waterfall'),
    ('air', 'port', 'airport'),
    ('news', 'paper', 'newspaper'),
    ('basket', 'ball', 'basketball'),
    ('birth', 'day', 'birthday'),
]

# Rare/OOV words (likely not in vocabulary)
RARE_WORDS = [
    'antidisestablishmentarianism',
    'supercalifragilisticexpialidocious',
    'pneumonoultramicroscopicsilicovolcanoconiosis',
    'floccinaucinihilipilification',
    'hippopotomonstrosesquippedaliophobia',
]

# Misspellings
MISSPELLING_TESTS = [
    ('computer', 'computor', 'compter'),
    ('beautiful', 'beutiful', 'beautifull'),
    ('definitely', 'definately', 'definitly'),
    ('tomorrow', 'tommorow', 'tomorow'),
    ('necessary', 'neccessary', 'necesary'),
]

def analyze_morphology(embeddings, word_to_idx, idx_to_word):
    """Analyze morphological relationships in embeddings."""
    
    results = {}
    
    # 1. Prefix Analysis
    print("\n" + "=" * 60)
    print("1. Prefix Analysis")
    print("=" * 60)
    
    prefix_results = {}
    for prefix, pairs in PREFIX_TESTS.items():
        print(f"\n   Prefix: {prefix}")
        similarities = []
        
        for base, derived in pairs:
            if base in word_to_idx and derived in word_to_idx:
                sim = cosine_similarity(
                    embeddings[word_to_idx[base]],
                    embeddings[word_to_idx[derived]]
                )
                similarities.append(sim)
                print(f"      {base}  {derived}: {sim:.3f}")
        
        if similarities:
            avg_sim = np.mean(similarities)
            prefix_results[prefix] = avg_sim
            print(f"      Average: {avg_sim:.3f}")
    
    results['prefix'] = prefix_results
    
    # 2. Suffix Analysis
    print("\n" + "=" * 60)
    print("2. Suffix Analysis")
    print("=" * 60)
    
    suffix_results = {}
    for suffix, pairs in SUFFIX_TESTS.items():
        print(f"\n   Suffix: {suffix}")
        similarities = []
        
        for base, derived in pairs:
            if base in word_to_idx and derived in word_to_idx:
                sim = cosine_similarity(
                    embeddings[word_to_idx[base]],
                    embeddings[word_to_idx[derived]]
                )
                similarities.append(sim)
                print(f"      {base}  {derived}: {sim:.3f}")
        
        if similarities:
            avg_sim = np.mean(similarities)
            suffix_results[suffix] = avg_sim
            print(f"      Average: {avg_sim:.3f}")
    
    results['suffix'] = suffix_results
    
    # 3. Compound Word Analysis
    print("\n" + "=" * 60)
    print("3. Compound Word Analysis")
    print("=" * 60)
    print("   Testing: compound  word1 + word2")
    
    compound_results = []
    for word1, word2, compound in COMPOUND_TESTS:
        if all(w in word_to_idx for w in [word1, word2, compound]):
            vec1 = embeddings[word_to_idx[word1]]
            vec2 = embeddings[word_to_idx[word2]]
            vec_compound = embeddings[word_to_idx[compound]]
            
            # Test if compound  (word1 + word2) / 2
            vec_sum = (vec1 + vec2) / 2
            vec_sum = vec_sum / np.linalg.norm(vec_sum)
            vec_compound_norm = vec_compound / np.linalg.norm(vec_compound)
            
            sim_composition = np.dot(vec_sum, vec_compound_norm)
            sim_word1 = cosine_similarity(vec_compound, vec1)
            sim_word2 = cosine_similarity(vec_compound, vec2)
            
            compound_results.append({
                'compound': compound,
                'composition_sim': sim_composition,
                'sim_word1': sim_word1,
                'sim_word2': sim_word2
            })
            
            print(f"   {compound}:")
            print(f"      ({word1} + {word2})/2 similarity: {sim_composition:.3f}")
            print(f"      Similarity to {word1}: {sim_word1:.3f}, {word2}: {sim_word2:.3f}")
    
    if compound_results:
        avg_composition = np.mean([r['composition_sim'] for r in compound_results])
        print(f"\n   Average composition similarity: {avg_composition:.3f}")
        results['compound_composition_avg'] = avg_composition
    
    # 4. Rare Word Handling
    print("\n" + "=" * 60)
    print("4. Rare/OOV Word Analysis")
    print("=" * 60)
    
    rare_in_vocab = [w for w in RARE_WORDS if w in word_to_idx]
    rare_oov = [w for w in RARE_WORDS if w not in word_to_idx]
    
    print(f"   In vocabulary: {len(rare_in_vocab)}/{len(RARE_WORDS)}")
    print(f"   Out of vocabulary: {len(rare_oov)}/{len(RARE_WORDS)}")
    
    if rare_in_vocab:
        print(f"   Found: {rare_in_vocab}")
    if rare_oov:
        print(f"   OOV: {rare_oov[:3]}...")
    
    results['rare_word_coverage'] = len(rare_in_vocab) / len(RARE_WORDS)
    
    # 5. Misspelling Robustness
    print("\n" + "=" * 60)
    print("5. Misspelling Robustness")
    print("=" * 60)
    
    misspelling_results = []
    for correct, typo1, typo2 in MISSPELLING_TESTS:
        print(f"\n   {correct}:")
        
        if correct in word_to_idx:
            correct_vec = embeddings[word_to_idx[correct]]
            
            for typo in [typo1, typo2]:
                if typo in word_to_idx:
                    typo_vec = embeddings[word_to_idx[typo]]
                    sim = cosine_similarity(correct_vec, typo_vec)
                    misspelling_results.append(sim)
                    print(f"       {typo}: {sim:.3f}")
                else:
                    print(f"       {typo}: OOV")
    
    if misspelling_results:
        avg_misspell_sim = np.mean(misspelling_results)
        print(f"\n   Average correct-typo similarity: {avg_misspell_sim:.3f}")
        print(f"   (Higher = more robust to typos)")
        results['misspelling_robustness'] = avg_misspell_sim
    
    return results

def main():
    print("=" * 60)
    print("Medium Effort 3: Subword/Morphological Analysis")
    print("=" * 60)
    
    # Load embeddings
    FASTTEXT_PATH = Path('data/embeddings/cc.en.300.vec')
    
    print("\n1. Loading FastText embeddings...")
    emb, w2i, i2w = load_fasttext_embeddings(str(FASTTEXT_PATH), max_words=100000)
    
    print(f"   Loaded {len(w2i)} words")
    
    # Run analysis
    results = analyze_morphology(emb, w2i, i2w)
    
    # Summary
    print("\n" + "=" * 60)
    print("MORPHOLOGICAL ANALYSIS SUMMARY")
    print("=" * 60)
    
    print("\n   Prefix base-derivative similarity (higher = more related):")
    for prefix, sim in results.get('prefix', {}).items():
        print(f"      {prefix}: {sim:.3f}")
    
    print("\n   Suffix base-derivative similarity:")
    for suffix, sim in results.get('suffix', {}).items():
        print(f"      {suffix}: {sim:.3f}")
    
    if 'compound_composition_avg' in results:
        print(f"\n   Compound word compositionality: {results['compound_composition_avg']:.3f}")
        print(f"      (How well compound  avg(word1, word2))")
    
    if 'misspelling_robustness' in results:
        print(f"\n   Misspelling robustness: {results['misspelling_robustness']:.3f}")
        print(f"      (Similarity between correct spelling and typos)")
    
    # Key findings
    print("\n" + "-" * 60)
    print("Key Findings:")
    
    # Find most/least related morphological patterns
    if results.get('prefix'):
        best_prefix = max(results['prefix'].items(), key=lambda x: x[1])
        print(f"   - Most semantically preserved prefix: {best_prefix[0]} ({best_prefix[1]:.3f})")
    
    if results.get('suffix'):
        best_suffix = max(results['suffix'].items(), key=lambda x: x[1])
        print(f"   - Most semantically preserved suffix: {best_suffix[0]} ({best_suffix[1]:.3f})")
    
    # Save results
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    
    with open(output_dir / 'morphological_analysis.txt', 'w') as f:
        f.write("Morphological Analysis Results\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Prefix Analysis:\n")
        for prefix, sim in results.get('prefix', {}).items():
            f.write(f"  {prefix}: {sim:.4f}\n")
        
        f.write("\nSuffix Analysis:\n")
        for suffix, sim in results.get('suffix', {}).items():
            f.write(f"  {suffix}: {sim:.4f}\n")
        
        if 'compound_composition_avg' in results:
            f.write(f"\nCompound Compositionality: {results['compound_composition_avg']:.4f}\n")
        
        if 'misspelling_robustness' in results:
            f.write(f"Misspelling Robustness: {results['misspelling_robustness']:.4f}\n")
    
    print(f"\nResults saved to {output_dir / 'morphological_analysis.txt'}")
    print("\n" + "=" * 60)
    print("Medium Effort 3 Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
