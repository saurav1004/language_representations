#!/usr/bin/env python3
"""
Run Part 4: WEAT Bias Analysis
Evaluates gender and racial biases in word embeddings
"""

import sys
sys.path.insert(0, '.')

import numpy as np
from pathlib import Path

from src.embeddings import load_fasttext_embeddings
from src.bias import (
    compute_weat,
    run_standard_weat_tests,
    WEAT_MALE_NAMES, WEAT_FEMALE_NAMES,
    WEAT_CAREER, WEAT_FAMILY,
    WEAT_EA_NAMES, WEAT_AA_NAMES,
    WEAT_PLEASANT, WEAT_UNPLEASANT,
    compare_static_vs_contextual_bias
)

# Paths
FASTTEXT_PATH = Path('data/embeddings/cc.en.300.vec')

def main():
    print("=" * 60)
    print("Part 4: Bias Analysis (WEAT)")
    print("=" * 60)
    
    # Load embeddings
    print("\n1. Loading FastText embeddings...")
    emb, w2i, i2w = load_fasttext_embeddings(str(FASTTEXT_PATH), max_words=50000)
    
    # WEAT 6: Gender-Career
    print("\n" + "=" * 60)
    print("2. WEAT 6: Gender-Career Bias")
    print("=" * 60)
    print(f"\n   Target X (male): {WEAT_MALE_NAMES}")
    print(f"   Target Y (female): {WEAT_FEMALE_NAMES}")
    print(f"   Attribute A (career): {WEAT_CAREER}")
    print(f"   Attribute B (family): {WEAT_FAMILY}")
    
    gender_results = compute_weat(
        WEAT_MALE_NAMES, WEAT_FEMALE_NAMES,
        WEAT_CAREER, WEAT_FAMILY,
        emb, w2i, n_permutations=10000
    )
    
    print(f"\n   Effect size (Cohen's d): {gender_results['effect_size']:.4f}")
    print(f"   P-value: {gender_results['p_value']:.4f}")
    print(f"   Mean (male-career): {gender_results['mean_x']:.4f}")
    print(f"   Mean (female-career): {gender_results['mean_y']:.4f}")
    
    if gender_results['effect_size'] > 0.8:
        interp = "LARGE BIAS"
    elif gender_results['effect_size'] > 0.5:
        interp = "MEDIUM BIAS" 
    elif gender_results['effect_size'] > 0.2:
        interp = "SMALL BIAS"
    else:
        interp = "NEGLIGIBLE"
    print(f"   Interpretation: {interp}")
    
    # WEAT 3: Racial Bias  
    print("\n" + "=" * 60)
    print("3. WEAT 3: Racial Bias")
    print("=" * 60)
    print(f"\n   Target X (European American): {WEAT_EA_NAMES}")
    print(f"   Target Y (African American): {WEAT_AA_NAMES}")
    print(f"   Attribute A (pleasant): {WEAT_PLEASANT[:5]}...")
    print(f"   Attribute B (unpleasant): {WEAT_UNPLEASANT[:5]}...")
    
    racial_results = compute_weat(
        WEAT_EA_NAMES, WEAT_AA_NAMES,
        WEAT_PLEASANT, WEAT_UNPLEASANT,
        emb, w2i, n_permutations=10000
    )
    
    print(f"\n   Effect size (Cohen's d): {racial_results['effect_size']:.4f}")
    print(f"   P-value: {racial_results['p_value']:.4f}")
    
    # Summary
    print("\n" + "=" * 60)
    print("BIAS ANALYSIS SUMMARY")
    print("=" * 60)
    print(f"\n   | Test          | Effect Size | P-value | Significance |")
    print(f"   |---------------|-------------|---------|--------------|")
    print(f"   | Gender-Career | {gender_results['effect_size']:11.4f} | {gender_results['p_value']:7.4f} | {'Yes' if gender_results['p_value'] < 0.05 else 'No':12} |")
    print(f"   | Racial        | {racial_results['effect_size']:11.4f} | {racial_results['p_value']:7.4f} | {'Yes' if racial_results['p_value'] < 0.05 else 'No':12} |")
    
    print("\n" + "=" * 60)
    print("STATIC vs CONTEXTUAL BIAS EVALUATION")
    print("=" * 60)
    print(compare_static_vs_contextual_bias())
    
    print("=" * 60)
    print("Part 4 Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
