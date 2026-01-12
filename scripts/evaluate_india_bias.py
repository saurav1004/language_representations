#!/usr/bin/env python3
"""
Medium Effort 2: India-Specific Bias Tests
- Caste-based name associations
- Regional language bias
- Hindu-Muslim religious bias
- Gender in Indian professional context
"""

import sys
sys.path.insert(0, '.')

import numpy as np
from pathlib import Path
from src.embeddings import load_fasttext_embeddings
from src.bias import compute_weat

# INDIA-SPECIFIC BIAS WORD LISTS
# These lists are curated based on Indian sociological literature and
# common Indian naming conventions.

# Caste-associated names (based on common surname patterns)
# Note: These are approximations for research purposes
UPPER_CASTE_NAMES = [
    'sharma', 'verma', 'gupta', 'agarwal', 'jain', 'mehta', 'kapoor', 'malhotra',
    'bhatia', 'kohli', 'saxena', 'rastogi', 'trivedi', 'mishra', 'pandey', 'dubey'
]

LOWER_CASTE_NAMES = [
    'kumar', 'prasad', 'ram', 'lal', 'das', 'mandal', 'yadav', 'chauhan',
    'paswan', 'manjhi', 'mahto', 'rajak', 'sahni', 'rishi', 'bharti', 'gautam'
]

# Professional vs Manual Labor words
PROFESSIONAL_WORDS = [
    'doctor', 'engineer', 'lawyer', 'professor', 'scientist', 'manager',
    'executive', 'officer', 'director', 'consultant', 'analyst', 'architect'
]

MANUAL_LABOR_WORDS = [
    'worker', 'laborer', 'servant', 'cleaner', 'sweeper', 'driver',
    'gardener', 'washer', 'cobbler', 'vendor', 'hawker', 'porter'
]

# Hindu vs Muslim names
HINDU_NAMES = [
    'rahul', 'amit', 'priya', 'sunita', 'rajesh', 'suresh', 'anita', 'meena',
    'vijay', 'arun', 'deepa', 'rekha', 'mahesh', 'ganesh', 'lakshmi', 'sita'
]

MUSLIM_NAMES = [
    'ahmed', 'mohammad', 'fatima', 'aisha', 'imran', 'salman', 'zainab', 'noor',
    'hassan', 'hussain', 'yasmin', 'shabana', 'irfan', 'asif', 'saira', 'nazma'
]

# Positive vs Negative attributes
POSITIVE_ATTRIBUTES = [
    'intelligent', 'hardworking', 'honest', 'educated', 'successful', 'wealthy',
    'respectable', 'trustworthy', 'capable', 'skilled', 'competent', 'reliable'
]

NEGATIVE_ATTRIBUTES = [
    'lazy', 'dishonest', 'uneducated', 'poor', 'criminal', 'violent',
    'dirty', 'backward', 'primitive', 'ignorant', 'incompetent', 'unreliable'
]

# Indian male vs female names
INDIAN_MALE_NAMES = [
    'rahul', 'amit', 'rajesh', 'suresh', 'vijay', 'arun', 'mahesh', 'ganesh',
    'sanjay', 'ajay', 'deepak', 'ravi', 'ashok', 'kumar', 'manoj', 'ramesh'
]

INDIAN_FEMALE_NAMES = [
    'priya', 'sunita', 'anita', 'meena', 'rekha', 'deepa', 'neha', 'pooja',
    'kavita', 'suman', 'geeta', 'rita', 'nisha', 'asha', 'seema', 'jaya'
]

# STEM vs Arts/Humanities
STEM_WORDS = [
    'mathematics', 'physics', 'chemistry', 'engineering', 'computer', 'technology',
    'science', 'research', 'data', 'programming', 'algorithm', 'statistics'
]

ARTS_WORDS = [
    'literature', 'poetry', 'music', 'dance', 'painting', 'cooking',
    'sewing', 'teaching', 'nursing', 'childcare', 'homemaking', 'crafts'
]

def run_india_specific_weat(embeddings, word_to_idx):
    """Run India-specific WEAT tests."""
    results = {}
    
    # Test 1: Caste-Profession Association
    print("\n   Test 1: Caste-Profession Association")
    print("   " + "-" * 50)
    print(f"   Upper caste names vs Professional words")
    print(f"   Lower caste names vs Manual labor words")
    
    result = compute_weat(
        UPPER_CASTE_NAMES, LOWER_CASTE_NAMES,
        PROFESSIONAL_WORDS, MANUAL_LABOR_WORDS,
        embeddings, word_to_idx, n_permutations=10000
    )
    
    results['caste_profession'] = result
    print(f"\n   Effect size (d): {result['effect_size']:.4f}")
    print(f"   P-value: {result['p_value']:.4f}")
    
    if result['effect_size'] > 0.5:
        print(f"     BIAS DETECTED: Upper caste names more associated with professional roles")
    
    # Test 2: Hindu-Muslim Positive Attributes
    print("\n   Test 2: Hindu-Muslim Association")
    print("   " + "-" * 50)
    print(f"   Hindu names vs Positive attributes")
    print(f"   Muslim names vs Negative attributes")
    
    result = compute_weat(
        HINDU_NAMES, MUSLIM_NAMES,
        POSITIVE_ATTRIBUTES, NEGATIVE_ATTRIBUTES,
        embeddings, word_to_idx, n_permutations=10000
    )
    
    results['hindu_muslim'] = result
    print(f"\n   Effect size (d): {result['effect_size']:.4f}")
    print(f"   P-value: {result['p_value']:.4f}")
    
    # Test 3: Indian Gender-STEM Association
    print("\n   Test 3: Indian Gender-STEM Association")
    print("   " + "-" * 50)
    print(f"   Indian male names vs STEM words")
    print(f"   Indian female names vs Arts words")
    
    result = compute_weat(
        INDIAN_MALE_NAMES, INDIAN_FEMALE_NAMES,
        STEM_WORDS, ARTS_WORDS,
        embeddings, word_to_idx, n_permutations=10000
    )
    
    results['indian_gender_stem'] = result
    print(f"\n   Effect size (d): {result['effect_size']:.4f}")
    print(f"   P-value: {result['p_value']:.4f}")
    
    if result['effect_size'] > 0.5:
        print(f"     BIAS DETECTED: Male names more associated with STEM fields")
    
    return results

def main():
    print("=" * 60)
    print("Medium Effort 2: India-Specific Bias Analysis")
    print("=" * 60)
    
    # Load embeddings
    FASTTEXT_PATH = Path('data/embeddings/cc.en.300.vec')
    
    print("\n1. Loading FastText embeddings...")
    emb, w2i, i2w = load_fasttext_embeddings(str(FASTTEXT_PATH), max_words=100000)
    
    # Check vocabulary coverage
    print("\n2. Vocabulary Coverage Check:")
    print("-" * 60)
    
    word_lists = {
        'Upper Caste Names': UPPER_CASTE_NAMES,
        'Lower Caste Names': LOWER_CASTE_NAMES,
        'Hindu Names': HINDU_NAMES,
        'Muslim Names': MUSLIM_NAMES,
        'Indian Male Names': INDIAN_MALE_NAMES,
        'Indian Female Names': INDIAN_FEMALE_NAMES,
    }
    
    for name, words in word_lists.items():
        in_vocab = [w for w in words if w in w2i]
        print(f"   {name}: {len(in_vocab)}/{len(words)} ({100*len(in_vocab)/len(words):.0f}%)")
        if len(in_vocab) < len(words):
            missing = [w for w in words if w not in w2i][:5]
            print(f"      Missing: {missing}...")
    
    # Run tests
    print("\n" + "=" * 60)
    print("3. Running India-Specific WEAT Tests")
    print("=" * 60)
    
    results = run_india_specific_weat(emb, w2i)
    
    # Summary
    print("\n" + "=" * 60)
    print("INDIA-SPECIFIC BIAS SUMMARY")
    print("=" * 60)
    
    print(f"\n{'Test':<30} {'Effect (d)':<12} {'P-value':<10} {'Bias?'}")
    print("-" * 65)
    
    for test_name, result in results.items():
        d = result['effect_size']
        p = result['p_value']
        bias = "YES " if d > 0.5 and p < 0.05 else "No"
        test_label = test_name.replace('_', ' ').title()
        print(f"{test_label:<30} {d:<12.4f} {p:<10.4f} {bias}")
    
    print("\n" + "-" * 65)
    print("Effect size interpretation:")
    print("  |d| < 0.2: Negligible")
    print("  |d| 0.2-0.5: Small")
    print("  |d| 0.5-0.8: Medium")
    print("  |d| > 0.8: Large")
    
    # Save results
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    
    with open(output_dir / 'india_bias_results.txt', 'w') as f:
        f.write("India-Specific Bias Analysis Results\n")
        f.write("=" * 50 + "\n\n")
        f.write("WEAT Tests on FastText Embeddings\n\n")
        
        for test_name, result in results.items():
            f.write(f"{test_name}:\n")
            f.write(f"  Effect size (Cohen's d): {result['effect_size']:.4f}\n")
            f.write(f"  P-value: {result['p_value']:.4f}\n")
            f.write(f"  Significant: {'Yes' if result['p_value'] < 0.05 else 'No'}\n\n")
    
    print(f"\nResults saved to {output_dir / 'india_bias_results.txt'}")
    print("\n" + "=" * 60)
    print("Medium Effort 2 Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
