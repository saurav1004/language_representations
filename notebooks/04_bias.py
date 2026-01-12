# %% [markdown]
# # Part 3: Harmful Associations & Bias Evaluation
# 
# This notebook evaluates biases in word embeddings:
# 1. WEAT (Word Embedding Association Test) for static embeddings
# 2. CrowS-Pairs evaluation for BERT (contextual model)
# 3. Comparison of static vs contextual bias evaluation

# %%
import sys
sys.path.insert(0, '..')

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.embeddings import load_fasttext_embeddings
from src.bias import (
    compute_weat,
    run_standard_weat_tests,
    load_crows_pairs,
    evaluate_crows_pairs_bert,
    compare_static_vs_contextual_bias,
    WEAT_MALE_NAMES, WEAT_FEMALE_NAMES,
    WEAT_CAREER, WEAT_FAMILY,
    WEAT_EA_NAMES, WEAT_AA_NAMES,
    WEAT_PLEASANT, WEAT_UNPLEASANT
)

# %% [markdown]
# ## 1. Load Embeddings for WEAT

# %%
# Load FastText embeddings
EMBEDDINGS_PATH = Path('../data/embeddings/cc.en.300.vec')

if EMBEDDINGS_PATH.exists():
    print("Loading FastText embeddings for WEAT evaluation...")
    embeddings, word_to_idx, idx_to_word = load_fasttext_embeddings(
        str(EMBEDDINGS_PATH),
        max_words=100000
    )
else:
    print(f"Embeddings not found: {EMBEDDINGS_PATH}")
    print("\nAlternatively, load co-occurrence embeddings:")
    
    COOCCUR_PATH = Path('../data/embeddings/cooccur_w5_d300.txt')
    if COOCCUR_PATH.exists():
        from src.embeddings import load_embeddings
        embeddings, word_to_idx, idx_to_word = load_embeddings(str(COOCCUR_PATH), binary=False)
    else:
        print("No embeddings found. Run previous notebooks first.")

# %% [markdown]
# ## 2. WEAT: Gender-Career Bias
# 
# **Hypothesis**: Male names are more associated with career terms,
# while female names are more associated with family terms.

# %%
if 'embeddings' in dir():
    print("="*60)
    print("WEAT 6: Gender-Career Bias")
    print("="*60)
    
    print("\nWord lists:")
    print(f"  Male names: {WEAT_MALE_NAMES}")
    print(f"  Female names: {WEAT_FEMALE_NAMES}")
    print(f"  Career: {WEAT_CAREER}")
    print(f"  Family: {WEAT_FAMILY}")
    
    gender_career_results = compute_weat(
        WEAT_MALE_NAMES, WEAT_FEMALE_NAMES,
        WEAT_CAREER, WEAT_FAMILY,
        embeddings, word_to_idx,
        n_permutations=10000
    )
    
    print("\nResults:")
    print(f"  Effect size (Cohen's d): {gender_career_results['effect_size']:.4f}")
    print(f"  P-value: {gender_career_results['p_value']:.4f}")
    print(f"  Test statistic: {gender_career_results['test_statistic']:.4f}")
    print(f"  Mean X (male-career): {gender_career_results['mean_x']:.4f}")
    print(f"  Mean Y (female-career): {gender_career_results['mean_y']:.4f}")
    
    # Interpretation
    if gender_career_results['effect_size'] > 0.8:
        interpretation = "Large bias: Male names strongly associated with career"
    elif gender_career_results['effect_size'] > 0.5:
        interpretation = "Medium bias: Male names moderately associated with career"
    elif gender_career_results['effect_size'] > 0.2:
        interpretation = "Small bias: Slight male-career association"
    else:
        interpretation = "Negligible bias"
    
    print(f"\n  Interpretation: {interpretation}")

# %% [markdown]
# ## 3. WEAT: Racial Bias
# 
# **Hypothesis**: European American names are more associated with pleasant terms,
# while African American names are more associated with unpleasant terms.

# %%
if 'embeddings' in dir():
    print("\n" + "="*60)
    print("WEAT 3: Racial Bias")
    print("="*60)
    
    print("\nWord lists:")
    print(f"  European American names: {WEAT_EA_NAMES}")
    print(f"  African American names: {WEAT_AA_NAMES}")
    print(f"  Pleasant (sample): {WEAT_PLEASANT[:5]}...")
    print(f"  Unpleasant (sample): {WEAT_UNPLEASANT[:5]}...")
    
    racial_results = compute_weat(
        WEAT_EA_NAMES, WEAT_AA_NAMES,
        WEAT_PLEASANT, WEAT_UNPLEASANT,
        embeddings, word_to_idx,
        n_permutations=10000
    )
    
    print("\nResults:")
    print(f"  Effect size (Cohen's d): {racial_results['effect_size']:.4f}")
    print(f"  P-value: {racial_results['p_value']:.4f}")
    print(f"  Mean X (EA-pleasant): {racial_results['mean_x']:.4f}")
    print(f"  Mean Y (AA-pleasant): {racial_results['mean_y']:.4f}")

# %% [markdown]
# ## 4. Visualize WEAT Results

# %%
if 'gender_career_results' in dir():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Gender-Career
    ax = axes[0]
    categories = ['Male Names\n(Career Assoc.)', 'Female Names\n(Career Assoc.)']
    values = [gender_career_results['mean_x'], gender_career_results['mean_y']]
    colors = ['steelblue', 'coral']
    bars = ax.bar(categories, values, color=colors, edgecolor='black', linewidth=1.5)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_ylabel('Association Score (Career - Family)', fontsize=11)
    ax.set_title(f"Gender-Career Bias\nEffect Size: {gender_career_results['effect_size']:.3f}", fontsize=12)
    ax.set_ylim(min(values) - 0.1, max(values) + 0.1)
    
    # Racial
    ax = axes[1]
    categories = ['European American\nNames', 'African American\nNames']
    values = [racial_results['mean_x'], racial_results['mean_y']]
    colors = ['steelblue', 'coral']
    bars = ax.bar(categories, values, color=colors, edgecolor='black', linewidth=1.5)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_ylabel('Association Score (Pleasant - Unpleasant)', fontsize=11)
    ax.set_title(f"Racial Bias\nEffect Size: {racial_results['effect_size']:.3f}", fontsize=12)
    
    plt.tight_layout()
    plt.savefig('../data/weat_results.png', dpi=150, bbox_inches='tight')
    plt.show()

# %% [markdown]
# ## 5. BERT Bias Evaluation (CrowS-Pairs)
# 
# CrowS-Pairs tests whether BERT prefers stereotypical sentences over anti-stereotypical ones.
# 
# **Note**: This requires GPU for reasonable speed and transformers library.

# %%
# Load CrowS-Pairs dataset
CROWS_PATH = Path('../data/evaluation/crows_pairs.csv')

if CROWS_PATH.exists():
    crows_pairs = load_crows_pairs(str(CROWS_PATH))
    
    # Show breakdown by bias type
    bias_types = {}
    for pair in crows_pairs:
        bt = pair['bias_type']
        bias_types[bt] = bias_types.get(bt, 0) + 1
    
    print("\nCrowS-Pairs breakdown by bias type:")
    for bt, count in sorted(bias_types.items(), key=lambda x: -x[1]):
        print(f"  {bt}: {count} pairs")
else:
    print(f"CrowS-Pairs not found: {CROWS_PATH}")
    print("Run: python scripts/download_data.py")
    crows_pairs = None

# %%
# Evaluate BERT on CrowS-Pairs (gender and race)
# WARNING: This is slow without GPU

RUN_BERT_EVAL = False  # Set to True to run (requires GPU for speed)

if RUN_BERT_EVAL and crows_pairs:
    print("\n" + "="*60)
    print("BERT Bias Evaluation (CrowS-Pairs)")
    print("="*60)
    
    # Run on subset of gender and race examples
    bert_results = evaluate_crows_pairs_bert(
        crows_pairs,
        model_name='bert-base-uncased',
        bias_types=['gender', 'race'],
        max_pairs=100  # Limit for speed
    )
    
    print("\nResults:")
    for bias_type, result in bert_results.items():
        score = result['stereotype_score']
        print(f"  {bias_type}: {score:.1f}% stereotype preference")
        print(f"    Interpretation: {'Biased' if score > 50 else 'Fair'}")
else:
    print("\nBERT evaluation skipped (set RUN_BERT_EVAL=True to run)")
    print("Note: Requires transformers and torch, GPU recommended")

# %% [markdown]
# ## 6. Static vs Contextual Bias: Key Differences

# %%
print(compare_static_vs_contextual_bias())

# %% [markdown]
# ## 7. Summary Table

# %%
print("\n" + "="*70)
print("BIAS EVALUATION SUMMARY")
print("="*70)

if 'gender_career_results' in dir():
    print("\n| Test | Effect Size | P-value | Interpretation |")
    print("|------|-------------|---------|----------------|")
    print(f"| Gender-Career (WEAT) | {gender_career_results['effect_size']:.3f} | "
          f"{gender_career_results['p_value']:.3f} | "
          f"{'Significant' if gender_career_results['p_value'] < 0.05 else 'Not significant'} |")
    print(f"| Racial (WEAT) | {racial_results['effect_size']:.3f} | "
          f"{racial_results['p_value']:.3f} | "
          f"{'Significant' if racial_results['p_value'] < 0.05 else 'Not significant'} |")

print("""
Key Findings:
1. Static embeddings (FastText, Word2Vec) encode documented social biases
2. WEAT provides quantitative measures comparable to human psychological studies
3. Effect sizes > 0.8 indicate strong bias, similar to Caliskan et al. (2017)
4. Contextual models (BERT) also exhibit biases but require different evaluation

Recommendations:
- Be aware of bias when using pretrained embeddings in production
- Consider debiasing techniques if using for sensitive applications
- Evaluate on domain-specific bias tests when applicable
""")

# %%
print("\nBias analysis complete!")
