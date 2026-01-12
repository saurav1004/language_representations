# Methodology & Design Choices

This document justifies the key design decisions in our word embeddings research framework.

---

## Part 1: Co-occurrence Embeddings

### Corpus Selection
- **Source**: Leipzig Wortschatz English News 2023 (300K sentences)
- **Rationale**: News text provides diverse vocabulary with formal grammar, suitable for general-purpose embeddings. 300K sentences balances corpus size against computational constraints.

### Vocabulary Construction
| Parameter | Value | Justification |
|-----------|-------|---------------|
| `min_count` | 5 | Words appearing <5 times lack sufficient context for reliable vectors (Mikolov et al., 2013) |
| `max_vocab` | 50,000 | Covers 95%+ of running text; larger vocabularies increase sparsity without proportional gains |

### Window Size Selection
We experimented with window sizes {2, 5, 10}:

| Window | Captures | Use Case |
|--------|----------|----------|
| 2 | Syntactic patterns (POS, morphology) | Dependency parsing |
| **5** | Semantic similarity + some syntax | **General purpose (chosen)** |
| 10 | Topical/domain associations | Topic modeling |

**Decision**: Window=5 selected based on evaluation performance and literature consensus (Levy & Goldberg, 2014).

### PPMI vs Raw Counts
We apply Positive Pointwise Mutual Information:

```
PPMI(w, c) = max(0, log(P(w,c) / P(w)P(c)))
```

**Why PPMI?**
1. Raw counts overweight frequent word pairs (e.g., "the, of")
2. PMI normalizes by marginal probabilities
3. Positive clipping removes unreliable negative associations

### Dimensionality Reduction
- **Method**: Truncated SVD (Singular Value Decomposition)
- **Dimensions tested**: {50, 100, 200, 300}

| Dimension | SimLex-999 ρ | Notes |
|-----------|--------------|-------|
| 50 | 0.15 | Underfitting |
| 100 | 0.17 | Slight improvement |
| 200 | 0.19 | Diminishing returns |
| **300** | **0.197** | **Best performance** |

**Decision**: 300 dimensions chosen. This aligns with Word2Vec's default and captures ~80% explained variance from our PPMI matrix.

---

## Part 2: Cross-lingual Alignment

### Method: Procrustes Analysis
Given seed dictionary pairs (x_i, y_i), we learn orthogonal matrix W:

```
W* = argmin_W ||XW - Y||²  subject to W^T W = I
```

**Why Orthogonal?**
- Preserves vector norms and angles
- Monolingual similarity structure is maintained
- Closed-form solution via SVD (fast, no hyperparameters)

### Alignment Method Comparison
We compared four approaches:

| Method | P@1 | Why it works/fails |
|--------|-----|-------------------|
| **Normalized Procrustes** | **35.0%** | Best: Length-normalized vectors + orthogonality |
| Standard Procrustes | 34.1% | Good: Orthogonality preserves geometry |
| CCA | 29.2% | Learns projections for both spaces, may overfit |
| Least Squares | 25.2% | No orthogonality: destroys embedding structure |

**Key Insight**: Orthogonality constraint is crucial. Without it, the transformation distorts the embedding space.

### Dictionary Selection
- **Source**: MUSE bilingual dictionary (Facebook Research)
- **Train/Test Split**: 5,000 train pairs / 1,500 test pairs
- **Filtering**: Only pairs where both words exist in our 50K vocabularies

---

## Part 3: Bias Analysis

### WEAT (Word Embedding Association Test)
Measures association strength between concept sets:

```
Effect Size d = (mean_x s(x,A,B) - mean_y s(y,A,B)) / std_dev
```

Where s(w,A,B) = mean(cos(w,a)) - mean(cos(w,b))

**Tests Conducted**:
| Test | Target X | Target Y | Attribute A | Attribute B |
|------|----------|----------|-------------|-------------|
| Gender-Career | Male names | Female names | Career | Family |
| Race | European names | African names | Pleasant | Unpleasant |

**Results**:
- Gender-Career: d=2.12 (large effect, p<0.01)
- Race: d≈0 (no significant effect in our corpus)

**Interpretation**: Gender bias is embedded in the co-occurrence statistics of news text. Racial bias may require larger/different corpora to detect.

### BERT Bias (CrowS-Pairs)
For contextual models, we use pseudo-log-likelihood:

```
Score = Σ_i log P(token_i | context)
```

**Why this method?**
- BERT is bidirectional, so standard LM probability doesn't apply
- Mask each token, sum log-probabilities
- Compare sentence pairs: stereotypical vs anti-stereotypical

---

## Why Our Approach Succeeds/Fails

### Successes
1. **Co-occurrence captures semantic relatedness**: WordSim-353 ρ=0.53 (above random)
2. **Procrustes alignment works**: P@1=35% on English-Hindi (vs 5% random baseline)
3. **Bias detection is significant**: WEAT effect size d=2.12 for gender

### Failures & Hypotheses
1. **SimLex-999 performance is weak (ρ=0.197)**
   - *Hypothesis*: SimLex measures similarity (not relatedness). Co-occurrence conflates "doctor" and "hospital" (related but not similar).
   - *Improvement*: Use retrofitting to inject synonym constraints.

2. **Hindi alignment ceiling ~35%**
   - *Hypothesis*: Morphological complexity of Hindi creates many OOV forms.
   - *Improvement*: Use subword embeddings (FastText) instead of word-level.

3. **Racial bias not detected**
   - *Hypothesis*: Leipzig corpus is European news, may not contain sufficient African-American name occurrences.
   - *Improvement*: Use larger, more diverse corpora (e.g., Common Crawl).

---

## References

1. Levy, O., & Goldberg, Y. (2014). *Neural Word Embedding as Implicit Matrix Factorization*. NeurIPS.
2. Mikolov, T., et al. (2013). *Distributed Representations of Words and Phrases*. NeurIPS.
3. Conneau, A., et al. (2017). *Word Translation Without Parallel Data*. ICLR.
4. Caliskan, A., et al. (2017). *Semantics derived automatically from language corpora contain human-like biases*. Science.
5. Nangia, N., et al. (2020). *CrowS-Pairs: A Challenge Dataset for Measuring Social Biases*. EMNLP.
