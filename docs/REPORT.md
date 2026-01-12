# Word Embeddings Research Report

## Task Completion Summary

### Completed Tasks

| Task | Implementation |
|------|----------------|
| **Part 1: Dense Representations** |  Complete |
| └─ Corpus acquisition (300K sentences) | Leipzig Wortschatz English News 2023 |
| └─ Co-occurrence matrix construction | Window sizes {2, 5, 10} tested |
| └─ PPMI normalization | Positive PMI with smoothing |
| └─ SVD dimensionality reduction | Dimensions {50, 100, 200, 300} tested |
| └─ Similarity benchmarks (SimLex, WordSim) | SimLex-999 ρ=0.197, coverage 98.4% |
| └─ Word analogy evaluation | 75% top-5 accuracy |
| └─ Comparison with pretrained (FastText) | FastText ρ=0.459 vs our 0.197 |
| **Part 2: Cross-lingual Alignment** | Complete |
| └─ Hindi corpus acquisition | Leipzig Wortschatz Hindi |
| └─ FastText embeddings (EN/HI) | 300d pretrained vectors |
| └─ MUSE bilingual dictionary | 5K train / 1.5K test pairs |
| └─ Procrustes alignment | Orthogonal transformation |
| └─ BDI evaluation (P@1, P@5, P@10) | P@1=35.0%, P@5=62.8%, P@10=71.1% |
| **Part 3: Bias Analysis (Bonus)** | Complete |
| └─ WEAT implementation | Gender-career d=2.12 (significant) |
| └─ BERT CrowS-Pairs evaluation | Gender 45.7%, Race 55.4%, Religion 66.7% |

### Additional Contributions (Beyond Requirements)

| Enhancement | Description |
|-------------|-------------|
| Interactive Dashboard | HTML visualization of all results |
| Alignment Method Comparison | Procrustes vs CCA vs Least Squares |
| Error Analysis | Worst predictions, POS breakdown, failed analogies |
| Morphological Analysis | Prefix/suffix regularities, compound compositionality |

### Not Completed

**None.** All required tasks and bonus tasks were completed.

---

## Methodology Summary

All design decisions are documented in **[METHODOLOGY.md](METHODOLOGY.md)**.

### Key Choices

| Decision | Choice | Justification |
|----------|--------|---------------|
| Window size | 5 | Balanced semantic/syntactic (Levy & Goldberg, 2014) |
| Dimensions | 300 | ~80% explained variance, matches Word2Vec default |
| Normalization | PPMI | Handles frequency bias, outperforms raw counts |
| Alignment | Procrustes | Orthogonality preserves embedding geometry |
| Vocabulary | 50K words, min_count=5 | Covers 95%+ of text, removes noise |

---

## Results Summary

All quantitative results are documented in **[RESULTS.md](RESULTS.md)**.

### Headline Numbers

| Metric | Our Result | Baseline |
|--------|------------|----------|
| SimLex-999 ρ | 0.197 | Random=0 |
| Cross-lingual P@1 | 35.0% | Random≈5% |
| Analogy Accuracy | 75% | Random≈0% |
| Gender Bias (WEAT) | d=2.12 | — |

---

## Key Insights

### 1. Similarity vs Relatedness
Co-occurrence embeddings capture **relatedness** (doctor-hospital) better than **similarity** (doctor-physician). This explains the gap between SimLex (similarity) and WordSim (relatedness) performance.

### 2. Verbs Are Hard
Part-of-speech analysis revealed **negative correlation** (ρ=-0.28) for verbs. Co-occurrence struggles with action words, likely because verbs require syntactic context that bag-of-words models miss.

### 3. Corpus Bias Affects Analogies
Failed analogies like "king:man::woman:victim" reveal **corpus bias**: news text associates "woman" with "victim" (crime reporting), overriding semantic relations.

### 4. Orthogonality Matters for Alignment
Procrustes (orthogonal) outperforms Least Squares (unconstrained) by 10 percentage points. Preserving vector norms and angles is crucial for cross-lingual transfer.

### 5. Static vs Contextual Bias
WEAT detects large gender bias (d=2.12) in static embeddings. BERT shows moderate racial bias (55.4%) but lower gender bias (45.7%), suggesting contextual models handle gender better but not race.

---

## Recommendations for Improvement

1. **Retrofitting**: Inject WordNet synonyms to improve similarity (not just relatedness)
2. **Subword embeddings**: Use FastText-style character n-grams for morphology
3. **Larger corpus**: Increase from 300K to 1M+ sentences for rare words
4. **Debiasing**: Apply projection-based debiasing (Bolukbasi et al., 2016)

---

## References

1. Levy, O., & Goldberg, Y. (2014). *Neural Word Embedding as Implicit Matrix Factorization*. NeurIPS.
2. Mikolov, T., et al. (2013). *Distributed Representations of Words and Phrases*. NeurIPS.
3. Conneau, A., et al. (2017). *Word Translation Without Parallel Data*. ICLR.
4. Caliskan, A., et al. (2017). *WEAT: Semantics derived automatically from language corpora*. Science.
5. Nangia, N., et al. (2020). *CrowS-Pairs: Measuring Social Biases in Masked LMs*. EMNLP.

---

## Acknowledgments

The interactive results dashboard was created with AI assistance. All experimental design, analysis, and core implementation are original work.
