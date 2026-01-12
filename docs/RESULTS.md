# Experimental Results

This document consolidates all quantitative results from the word embeddings research.

---

## Part 1: Dense Representations

### Corpus Statistics
| Metric | Value |
|--------|-------|
| Corpus | Leipzig Wortschatz English News 2023 |
| Sentences | 300,000 |
| Vocabulary Size | 38,172 words (min_count=5) |
| Embedding Dimensions | 300 |
| Window Size | 5 |

### Word Similarity Benchmarks

| Model | SimLex-999 ρ | Coverage |
|-------|--------------|----------|
| Co-occurrence (PPMI+SVD) | **0.197** | 98.4% |
| FastText (pretrained) | 0.459 | 98.4% |

> **Note**: SimLex measures similarity (synonymy), not relatedness. Co-occurrence captures relatedness better than similarity.

### Word Analogy Performance

| Analogy | Co-occurrence | FastText |
|---------|---------------|----------|
| king - man + woman = ? | victim, person | lady, girl |
| paris - france + italy = ? | germany, sweden | spain, europe |
| good - better + bad = ? | **worse**, even | **worse**, smarter |
| walking - walked + running = ? | **ran**, threw | **ran**, run |

**Top-5 Accuracy**: 75% (6/8 analogies)

---

## Part 2: Cross-lingual Alignment (English-Hindi)

### Alignment Method Comparison

| Method | P@1 | P@5 | P@10 |
|--------|-----|-----|------|
| **Normalized Procrustes** | **35.0%** | **62.8%** | 71.1% |
| Standard Procrustes | 34.1% | 62.1% | **71.4%** |
| CCA | 29.2% | 55.9% | 63.4% |
| Least Squares | 25.2% | 50.2% | 60.7% |

**Key Finding**: Orthogonality constraint (Procrustes) preserves embedding geometry and outperforms unconstrained methods.

### Translation Examples

| English | Hindi Predictions |
|---------|-------------------|
| water | पानी, जल, पीने |
| school | स्कूल, विद्यालय, पाठशाला |
| computer | कंप्यूटर, संगणक, कम्प्यूटर |
| book | किताब, पुस्तक, ग्रंथ |
| mother | माँ, माता, जननी |

---

## Part 3: Bias Analysis

### Static Embeddings (WEAT)

| Test | Effect Size (d) | p-value | Significant? |
|------|-----------------|---------|--------------|
| Gender-Career | **2.12** | 0.047 |  Yes |
| Racial | 0.0 | 1.0 |  No |

**Interpretation**: Large gender bias detected. Male names strongly associated with career terms; female names with family terms. Racial bias not detected (likely corpus limitation).

### Contextual Embeddings (BERT CrowS-Pairs)

| Bias Type | Stereotype % | Status |
|-----------|--------------|--------|
| Gender | 45.7% |  Low bias |
| Race | 55.4% |  Moderate bias |
| Religion | 66.7% |  High bias |

> Scores >50% indicate stereotype preference. Random baseline = 50%.

---

## Error Analysis

### Worst Predictions (SimLex-999)

| Word Pair | Human Score | Model Score | Error |
|-----------|-------------|-------------|-------|
| happy-cheerful | 9.55 | 0.06 | 0.89 |
| keep-possess | 8.27 | -0.01 | 0.84 |
| quick-rapid | 9.70 | 0.13 | 0.84 |
| racket-noise | 8.10 | -0.02 | 0.83 |
| proclaim-announce | 8.18 | 0.01 | 0.81 |

**Pattern**: Synonyms are poorly captured—co-occurrence conflates similarity with relatedness.

### Performance by Part of Speech

| POS | Spearman ρ | Sample Size |
|-----|------------|-------------|
| Nouns | 0.231 | 907 |
| Adjectives | 0.063 | 36 |
| **Verbs** | **-0.282** | 56 |

**Finding**: Verbs show **negative correlation**—co-occurrence fails to capture verb similarity, likely due to syntactic complexity.

### Failed Analogies

| Query | Expected | Got | Hypothesis |
|-------|----------|-----|------------|
| king:man::woman:? | queen | victim | News corpus bias: "woman" co-occurs with "victim" in crime reporting |
| paris:france::germany:? | berlin | sweden | Topical similarity: European countries cluster together |

---

## Morphological Analysis

### Prefix Regularities
| Prefix | Avg Similarity |
|--------|----------------|
| dis- | 0.600 |
| un- | 0.594 |
| re- | 0.524 |

### Suffix Regularities
| Suffix | Avg Similarity |
|--------|----------------|
| -er (comparative) | 0.644 |
| -ly (adverb) | 0.572 |
| -ness (noun) | 0.513 |
| -tion/-sion | 0.503 |

### Special Analysis
| Test | Score |
|------|-------|
| Misspelling Robustness | 0.771 |
| Compound Compositionality | 0.482 |

---

## Summary

| Task | Our Result | Baseline | Status |
|------|------------|----------|--------|
| SimLex-999 | ρ=0.197 | Random=0 |  Above random |
| Cross-lingual P@1 | 35.0% | Random≈5% |  7x random |
| Analogy (top-5) | 75% | Random≈0% |  Strong |
| Gender Bias (WEAT) | d=2.12 | — |  Detected |

**Conclusion**: Co-occurrence embeddings capture meaningful semantic structure but struggle with synonymy (similarity vs relatedness) and verb semantics.
