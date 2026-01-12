# Word Embeddings & Cross-lingual Alignment

A comprehensive framework for exploring word embedding generation, evaluation, and cross-lingual alignment between English and Hindi.

> [!IMPORTANT]
> 📄 **[Project Report](docs/REPORT.md)** — Task completion summary, methodology, and key insights.
> 📊 **[Experimental Results](docs/RESULTS.md)** — All quantitative results consolidated.
> 📖 **[Methodology & Design Choices](docs/METHODOLOGY.md)** — Hyperparameter decisions and theoretical background.
> Dashboard: `results/visualizations/dashboard.html` 

![alt text](<assets/Dashboard.png>)

> [!NOTE]
> **Using the Notebooks**
> The files in `notebooks/` are Python "Percent Scripts" (`.py` with `# %%` markers).
> - **VS Code**: Right-click > "Run in Interactive Window".
> - **Jupyter Lab**: Open directly (requires `jupytext` extension) or convert to `.ipynb`.

## Project Overview

This project addresses three key areas in computational linguistics:

1. **Part 1: Dense Representations** - Building word embeddings from co-occurrence statistics
2. **Part 2: Cross-lingual Alignment** - Aligning English and Hindi embedding spaces
3. **Part 3: Harmful Associations** - Evaluating biases in static and contextual embeddings

## Project Structure

```
language_representations/
 data/
    corpora/          # Text corpora (gitignored)
    embeddings/       # Pretrained embeddings (gitignored)
    evaluation/       # Evaluation datasets
 src/
    preprocessing.py  # Corpus preprocessing & tokenization
    cooccurrence.py   # Co-occurrence matrix & PPMI
    embeddings.py     # SVD dimensionality reduction
    evaluation.py     # Similarity & analogy evaluation
    alignment.py      # Cross-lingual Procrustes alignment
    bias.py           # WEAT & BERT bias evaluation
 notebooks/            # Jupyter analysis notebooks
 scripts/              # Utility scripts
```

## Quick Start

### 1. Setup Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download Data

```bash
python scripts/download_data.py
```

Then manually download:
- **English corpus**: [Leipzig Wortschatz](https://wortschatz.uni-leipzig.de/en/download/English) (300K+ sentences)
- **FastText embeddings**: [fasttext.cc](https://fasttext.cc/docs/en/crawl-vectors.html) (English & Hindi)

### 3. Run Experiments

Follow the notebooks in order:
1. `01_cooccurrence_analysis.ipynb` - Build embeddings from corpus
2. `02_embedding_evaluation.ipynb` - Evaluate quality
3. `03_crosslingual_alignment.ipynb` - Align English-Hindi
4. `04_bias_analysis.ipynb` - Analyze biases

## Part 1: Dense Representations

### Co-occurrence Matrix

*"You shall know a word by the company it keeps"* - J.R. Firth

```python
from src.preprocessing import load_leipzig_corpus, build_vocabulary, preprocess_corpus
from src.cooccurrence import build_cooccurrence_matrix, compute_ppmi
from src.embeddings import reduce_dimensions_svd

# Load and preprocess
sentences = load_leipzig_corpus('data/corpora/eng-sentences.txt')
word_to_idx, idx_to_word = build_vocabulary(sentences, min_count=5)
sequences = preprocess_corpus(sentences, word_to_idx)

# Build co-occurrence and PPMI
cooccur = build_cooccurrence_matrix(sequences, len(word_to_idx), window_size=5)
ppmi = compute_ppmi(cooccur)

# Reduce dimensions with SVD
embeddings = reduce_dimensions_svd(ppmi, n_components=300)
```

### Window Size Experiments
| Window | Best For |
|--------|----------|
| 2-3 | Syntactic relationships |
| 5-10 | Semantic similarity |
| 10+ | Topical associations |

### Evaluation
- **SimLex-999**: Measures similarity (not relatedness)
- **WordSim-353**: Measures general relatedness
- **Analogies**: king - man + woman = queen

## Part 2: Cross-lingual Alignment

Uses **Procrustes Analysis** to learn orthogonal transformation aligning source embeddings to target space.

```python
from src.alignment import load_bilingual_dictionary, procrustes_alignment, evaluate_bdi

# Load MUSE dictionary
train_pairs, _ = load_bilingual_dictionary('data/evaluation/muse_en_hi_train.txt',
                                            en_word_to_idx, hi_word_to_idx)

# Learn alignment
W = procrustes_alignment(en_embeddings, hi_embeddings, train_pairs)

# Evaluate with Bilingual Dictionary Induction
results = evaluate_bdi(en_embeddings @ W, hi_embeddings, test_pairs, hi_idx_to_word)
```

## Part 3: Bias Analysis

### Static Embeddings (WEAT)
```python
from src.bias import run_standard_weat_tests

results = run_standard_weat_tests(embeddings, word_to_idx)
# Tests gender-career and racial biases
```

### Contextual Models (BERT)
```python
from src.bias import load_crows_pairs, evaluate_crows_pairs_bert

pairs = load_crows_pairs('data/evaluation/crows_pairs.csv')
bias_scores = evaluate_crows_pairs_bert(pairs)
```

## References

- Levy, O., & Goldberg, Y. (2014). *Neural Word Embedding as Implicit Matrix Factorization*
- Conneau, A., et al. (2017). *Word Translation Without Parallel Data* (MUSE)
- Caliskan, A., et al. (2017). *Semantics derived automatically from language corpora contain human-like biases* (WEAT)
- Nangia, N., et al. (2020). *CrowS-Pairs: A Challenge Dataset for Measuring Social Biases in Masked Language Models*

## Acknowledgments

The interactive results dashboard (`results/visualizations/dashboard.html`) was created with AI assistance. All experimental design, analysis, and core implementation are original work.

## License

MIT License