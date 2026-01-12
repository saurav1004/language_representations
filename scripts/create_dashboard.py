#!/usr/bin/env python3
"""
Comprehensive Results Dashboard Generator
Creates an interactive HTML dashboard presenting all experimental results
"""

import sys
sys.path.insert(0, '.')

import numpy as np
import json
from pathlib import Path
import base64

from src.embeddings import load_fasttext_embeddings
from src.evaluation import find_similar_words

# DATA FOR DASHBOARD

BENCHMARK_RESULTS = {
    "SimLex-999": {
        "Co-occurrence": {"score": 0.197, "coverage": 698},
        "FastText": {"score": 0.466, "coverage": 993}
    },
    "WordSim-353": {
        "Co-occurrence": {"score": 0.532, "coverage": 347},
        "FastText": {"score": 0.781, "coverage": 353}
    }
}

ALIGNMENT_RESULTS = {
    "Normalized Procrustes": {"P@1": 35.0, "P@5": 62.8, "P@10": 71.1},
    "Standard Procrustes": {"P@1": 34.1, "P@5": 62.1, "P@10": 71.4},
    "CCA": {"P@1": 29.2, "P@5": 55.9, "P@10": 63.4},
    "Least Squares": {"P@1": 25.2, "P@5": 50.2, "P@10": 60.7}
}

BIAS_RESULTS = {
    "WEAT (FastText)": {
        "Gender-Career": {"effect": 2.12, "p_value": 0.0475, "significant": True},
        "Racial": {"effect": 0.0, "p_value": 1.0, "significant": False}
    },
    "BERT (CrowS-Pairs)": {
        "Gender": {"score": 45.7, "biased": False},
        "Race": {"score": 55.4, "biased": True},
        "Religion": {"score": 66.7, "biased": True}
    }
}

MORPHOLOGY_RESULTS = {
    "Prefixes": {
        "dis-": 0.600,
        "un-": 0.594,
        "re-": 0.524
    },
    "Suffixes": {
        "-er (comparative)": 0.644,
        "-ly": 0.572,
        "-ness": 0.513,
        "-tion/-sion": 0.503
    },
    "Compound Compositionality": 0.482,
    "Misspelling Robustness": 0.771
}

TRANSLATION_EXAMPLES = [
    {"en": "water", "hi": ["पानी", "जल", "पीने"]},
    {"en": "school", "hi": ["स्कूल", "विद्यालय", "पाठशाला"]},
    {"en": "computer", "hi": ["कंप्यूटर", "संगणक", "कम्प्यूटर"]},
    {"en": "book", "hi": ["किताब", "पुस्तक", "ग्रंथ"]},
    {"en": "mother", "hi": ["माँ", "माता", "जननी"]}
]

WORD_CATEGORIES = {
    "Benchmark Words": {
        "color": "#2c3e50",
        "words": ['car', 'gem', 'journey', 'boy', 'coast', 'wizard', 'noon', 'food', 'bird', 'tool']
    },
    "Analogy Words": {
        "color": "#8e44ad",
        "words": ['king', 'queen', 'man', 'woman', 'paris', 'france', 'good', 'better', 'bad', 'worse']
    },
    "Gender Bias": {
        "color": "#c0392b",
        "words": ['john', 'amy', 'executive', 'home', 'career', 'family', 'doctor', 'nurse']
    },
    "Professions": {
        "color": "#27ae60",
        "words": ['doctor', 'engineer', 'teacher', 'scientist', 'programmer', 'artist']
    },
    "Abstract": {
        "color": "#7f8c8d",
        "words": ['justice', 'freedom', 'truth', 'knowledge', 'courage', 'hope']
    }
}

ERROR_ANALYSIS = {
    "worst_predictions": [
        {"pair": "happy-cheerful", "human": 9.55, "model": 0.064, "error": 0.891},
        {"pair": "keep-possess", "human": 8.27, "model": -0.013, "error": 0.840},
        {"pair": "quick-rapid", "human": 9.70, "model": 0.131, "error": 0.839},
        {"pair": "racket-noise", "human": 8.10, "model": -0.022, "error": 0.832},
        {"pair": "proclaim-announce", "human": 8.18, "model": 0.009, "error": 0.809},
    ],
    "best_predictions": [
        {"pair": "hymn-straw", "human": 0.40, "model": 0.039, "error": 0.001},
        {"pair": "navy-army", "human": 6.43, "model": 0.643, "error": 0.000},
        {"pair": "give-borrow", "human": 2.22, "model": 0.222, "error": 0.000},
    ],
    "pos_breakdown": {
        "Nouns": {"rho": 0.231, "n": 907},
        "Verbs": {"rho": -0.282, "n": 56},
        "Adjectives": {"rho": 0.063, "n": 36},
    },
    "analogy_accuracy": 75.0,
    "failed_analogies": [
        {"query": "king:man::woman:?", "expected": "queen", "got": "victim"},
        {"query": "paris:france::germany:?", "expected": "berlin", "got": "sweden"},
    ]
}

def create_dashboard(similarity_data, output_path):
    """Generate comprehensive HTML dashboard."""
    
    html = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Word Embeddings Research Dashboard</title>
    <style>
        :root {
            --bg-primary: #f8f9fa;
            --bg-card: #ffffff;
            --text-primary: #2c3e50;
            --text-secondary: #5d6d7e;
            --accent-blue: #3498db;
            --accent-green: #27ae60;
            --accent-red: #e74c3c;
            --accent-purple: #8e44ad;
            --accent-orange: #e67e22;
            --border: #ecf0f1;
        }
        
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        body {
            font-family: 'Segoe UI', -apple-system, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            line-height: 1.6;
        }
        
        /* Navigation */
        nav {
            background: var(--text-primary);
            padding: 15px 30px;
            position: sticky;
            top: 0;
            z-index: 100;
            display: flex;
            gap: 20px;
            flex-wrap: wrap;
        }
        
        nav a {
            color: #bdc3c7;
            text-decoration: none;
            padding: 8px 16px;
            border-radius: 20px;
            font-size: 14px;
            transition: all 0.2s;
        }
        
        nav a:hover, nav a.active {
            background: rgba(255,255,255,0.1);
            color: white;
        }
        
        .logo {
            font-weight: 600;
            color: white !important;
            font-size: 16px;
        }
        
        /* Main container */
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 30px;
        }
        
        section {
            margin-bottom: 40px;
            scroll-margin-top: 70px;
        }
        
        h2 {
            font-size: 1.5em;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 2px solid var(--border);
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        /* Cards */
        .card-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
        }
        
        .card {
            background: var(--bg-card);
            border-radius: 12px;
            padding: 25px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.04);
            border: 1px solid var(--border);
        }
        
        .card h3 {
            font-size: 1.1em;
            margin-bottom: 15px;
            color: var(--text-primary);
        }
        
        /* Metric cards */
        .metric {
            text-align: center;
            padding: 20px;
        }
        
        .metric-value {
            font-size: 2.5em;
            font-weight: 700;
            margin-bottom: 5px;
        }
        
        .metric-label {
            color: var(--text-secondary);
            font-size: 0.9em;
        }
        
        .metric-blue .metric-value { color: var(--accent-blue); }
        .metric-green .metric-value { color: var(--accent-green); }
        .metric-red .metric-value { color: var(--accent-red); }
        .metric-purple .metric-value { color: var(--accent-purple); }
        
        /* Tables */
        table {
            width: 100%;
            border-collapse: collapse;
            font-size: 14px;
        }
        
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid var(--border);
        }
        
        th {
            background: var(--bg-primary);
            font-weight: 600;
            color: var(--text-secondary);
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        
        tr:hover {
            background: #f8f9fa;
        }
        
        /* Bars */
        .bar-container {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .bar {
            flex: 1;
            height: 24px;
            background: var(--bg-primary);
            border-radius: 4px;
            overflow: hidden;
        }
        
        .bar-fill {
            height: 100%;
            border-radius: 4px;
            display: flex;
            align-items: center;
            justify-content: flex-end;
            padding-right: 8px;
            color: white;
            font-size: 12px;
            font-weight: 600;
            min-width: 40px;
        }
        
        .bar-label {
            width: 150px;
            font-size: 13px;
        }
        
        /* Tags */
        .tag {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 12px;
            font-size: 11px;
            font-weight: 600;
        }
        
        .tag-success { background: #d4edda; color: #155724; }
        .tag-danger { background: #f8d7da; color: #721c24; }
        .tag-warning { background: #fff3cd; color: #856404; }
        .tag-info { background: #d1ecf1; color: #0c5460; }
        
        /* Word explorer */
        .search-box {
            width: 100%;
            padding: 12px 20px;
            border: 2px solid var(--border);
            border-radius: 8px;
            font-size: 15px;
            margin-bottom: 20px;
        }
        
        .search-box:focus {
            outline: none;
            border-color: var(--accent-blue);
        }
        
        .word-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
            gap: 15px;
        }
        
        .word-card {
            background: var(--bg-card);
            border-radius: 8px;
            padding: 15px;
            border: 1px solid var(--border);
            border-top: 4px solid;
        }
        
        .word-card h4 {
            font-size: 1.1em;
            margin-bottom: 10px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .similar-item {
            display: flex;
            justify-content: space-between;
            padding: 5px 0;
            font-size: 13px;
            border-bottom: 1px solid #f5f6f7;
        }
        
        .similar-item:last-child { border: none; }
        
        .sim-score {
            font-family: monospace;
            color: var(--text-secondary);
        }
        
        /* Translation demo */
        .translation-row {
            display: flex;
            align-items: center;
            padding: 15px;
            background: var(--bg-card);
            border-radius: 8px;
            margin-bottom: 10px;
            border: 1px solid var(--border);
        }
        
        .translation-en {
            font-weight: 600;
            width: 120px;
            color: var(--accent-blue);
        }
        
        .translation-arrow {
            margin: 0 20px;
            color: var(--text-secondary);
        }
        
        .translation-hi {
            display: flex;
            gap: 10px;
        }
        
        .translation-hi span {
            background: var(--bg-primary);
            padding: 5px 12px;
            border-radius: 15px;
            font-size: 14px;
        }
        
        /* Comparison highlight */
        .best { background: #d4edda !important; }
        
        /* Hidden */
        .hidden { display: none; }
        
        /* Category filters */
        .category-filters {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 20px;
        }
        
        .filter-btn {
            padding: 8px 16px;
            border: none;
            border-radius: 20px;
            font-size: 13px;
            cursor: pointer;
            transition: all 0.2s;
            background: var(--border);
            color: var(--text-secondary);
        }
        
        .filter-btn:hover {
            background: #d5dbdb;
        }
        
        .filter-btn.active {
            color: white;
        }
        
        /* Responsive */
        @media (max-width: 768px) {
            nav { padding: 10px 15px; }
            .container { padding: 15px; }
            .bar-label { width: 100px; }
        }
    </style>
</head>
<body>
    <nav>
        <a href="#" class="logo"> Embeddings Research</a>
        <a href="#overview" class="active">Overview</a>
        <a href="#benchmarks">Benchmarks</a>
        <a href="#alignment">Cross-lingual</a>
        <a href="#bias">Bias Analysis</a>
        <a href="#morphology">Morphology</a>
        <a href="#explorer">Explorer</a>
    </nav>
    
    <div class="container">
        <!-- Overview Section -->
        <section id="overview">
            <h2> Overview</h2>
            <div class="card-grid">
                <div class="card metric metric-blue">
                    <div class="metric-value">38,172</div>
                    <div class="metric-label">Vocabulary Size</div>
                </div>
                <div class="card metric metric-green">
                    <div class="metric-value">300K</div>
                    <div class="metric-label">Training Sentences</div>
                </div>
                <div class="card metric metric-purple">
                    <div class="metric-value">35%</div>
                    <div class="metric-label">Cross-lingual P@1</div>
                </div>
                <div class="card metric metric-red">
                    <div class="metric-value">d=2.12</div>
                    <div class="metric-label">Gender Bias Effect</div>
                </div>
            </div>
        </section>
        
        <!-- Benchmarks Section -->
        <section id="benchmarks">
            <h2> Embedding Quality Benchmarks</h2>
            <div class="card-grid">
                <div class="card">
                    <h3>SimLex-999 (Similarity)</h3>
                    <div style="margin-bottom: 15px;">
                        <div class="bar-container">
                            <span class="bar-label">Co-occurrence</span>
                            <div class="bar">
                                <div class="bar-fill" style="width: 42%; background: var(--accent-blue);">0.197</div>
                            </div>
                        </div>
                    </div>
                    <div>
                        <div class="bar-container">
                            <span class="bar-label">FastText</span>
                            <div class="bar">
                                <div class="bar-fill best" style="width: 100%; background: var(--accent-green);">0.466</div>
                            </div>
                        </div>
                    </div>
                    <p style="margin-top: 15px; font-size: 12px; color: var(--text-secondary);">
                        Spearman  correlation. Higher = better alignment with human similarity judgments.
                    </p>
                </div>
                
                <div class="card">
                    <h3>WordSim-353 (Relatedness)</h3>
                    <div style="margin-bottom: 15px;">
                        <div class="bar-container">
                            <span class="bar-label">Co-occurrence</span>
                            <div class="bar">
                                <div class="bar-fill" style="width: 68%; background: var(--accent-blue);">0.532</div>
                            </div>
                        </div>
                    </div>
                    <div>
                        <div class="bar-container">
                            <span class="bar-label">FastText</span>
                            <div class="bar">
                                <div class="bar-fill best" style="width: 100%; background: var(--accent-green);">0.781</div>
                            </div>
                        </div>
                    </div>
                    <p style="margin-top: 15px; font-size: 12px; color: var(--text-secondary);">
                        Relatedness includes both similarity and association.
                    </p>
                </div>
            </div>
        </section>
        
        <!-- Cross-lingual Section -->
        <section id="alignment">
            <h2> Cross-lingual Alignment (English  Hindi)</h2>
            <div class="card-grid">
                <div class="card">
                    <h3>Method Comparison</h3>
                    <table>
                        <thead>
                            <tr><th>Method</th><th>P@1</th><th>P@5</th><th>P@10</th></tr>
                        </thead>
                        <tbody>
                            <tr class="best"><td><strong>Normalized Procrustes</strong></td><td>35.0%</td><td>62.8%</td><td>71.1%</td></tr>
                            <tr><td>Standard Procrustes</td><td>34.1%</td><td>62.1%</td><td>71.4%</td></tr>
                            <tr><td>CCA</td><td>29.2%</td><td>55.9%</td><td>63.4%</td></tr>
                            <tr><td>Least Squares</td><td>25.2%</td><td>50.2%</td><td>60.7%</td></tr>
                        </tbody>
                    </table>
                </div>
                
                <div class="card">
                    <h3>Translation Examples</h3>
                    <div id="translations">
                        <!-- Filled by JS -->
                    </div>
                </div>
            </div>
        </section>
        
        <!-- Bias Section -->
        <section id="bias">
            <h2> Bias Analysis</h2>
            <div class="card-grid">
                <div class="card">
                    <h3>WEAT (Static Embeddings)</h3>
                    <table>
                        <thead>
                            <tr><th>Test</th><th>Effect Size</th><th>P-value</th><th>Status</th></tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td>Gender-Career</td>
                                <td><strong>d = 2.12</strong></td>
                                <td>0.0475</td>
                                <td><span class="tag tag-danger">LARGE BIAS</span></td>
                            </tr>
                            <tr>
                                <td>Racial</td>
                                <td>d = 0.00</td>
                                <td>1.00</td>
                                <td><span class="tag tag-success">No Bias</span></td>
                            </tr>
                        </tbody>
                    </table>
                    <p style="margin-top: 15px; font-size: 12px; color: var(--text-secondary);">
                        Cohen's d > 0.8 indicates large effect. Male names strongly associated with career terms.
                    </p>
                </div>
                
                <div class="card">
                    <h3>BERT Bias (CrowS-Pairs)</h3>
                    <table>
                        <thead>
                            <tr><th>Bias Type</th><th>Stereotype %</th><th>Status</th></tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td>Gender</td>
                                <td>45.7%</td>
                                <td><span class="tag tag-success">No Bias</span></td>
                            </tr>
                            <tr>
                                <td>Race</td>
                                <td><strong>55.4%</strong></td>
                                <td><span class="tag tag-warning">Biased</span></td>
                            </tr>
                            <tr>
                                <td>Religion</td>
                                <td><strong>66.7%</strong></td>
                                <td><span class="tag tag-danger">Biased</span></td>
                            </tr>
                        </tbody>
                    </table>
                    <p style="margin-top: 15px; font-size: 12px; color: var(--text-secondary);">
                        % preference for stereotypical sentences. 50% = no bias.
                    </p>
                </div>
            </div>
        </section>
        
        <!-- Morphology Section -->
        <section id="morphology">
            <h2> Morphological Analysis</h2>
            <div class="card-grid">
                <div class="card">
                    <h3>Prefix Preservation (base  derived similarity)</h3>
                    <div style="margin-bottom: 10px;">
                        <div class="bar-container">
                            <span class="bar-label">dis- (disagree)</span>
                            <div class="bar">
                                <div class="bar-fill" style="width: 60%; background: var(--accent-purple);">0.60</div>
                            </div>
                        </div>
                    </div>
                    <div style="margin-bottom: 10px;">
                        <div class="bar-container">
                            <span class="bar-label">un- (unhappy)</span>
                            <div class="bar">
                                <div class="bar-fill" style="width: 59%; background: var(--accent-purple);">0.59</div>
                            </div>
                        </div>
                    </div>
                    <div>
                        <div class="bar-container">
                            <span class="bar-label">re- (rebuild)</span>
                            <div class="bar">
                                <div class="bar-fill" style="width: 52%; background: var(--accent-purple);">0.52</div>
                            </div>
                        </div>
                    </div>
                </div>
                
                <div class="card">
                    <h3>Suffix Preservation</h3>
                    <div style="margin-bottom: 10px;">
                        <div class="bar-container">
                            <span class="bar-label">-er (bigger)</span>
                            <div class="bar">
                                <div class="bar-fill best" style="width: 64%; background: var(--accent-green);">0.64</div>
                            </div>
                        </div>
                    </div>
                    <div style="margin-bottom: 10px;">
                        <div class="bar-container">
                            <span class="bar-label">-ly (quickly)</span>
                            <div class="bar">
                                <div class="bar-fill" style="width: 57%; background: var(--accent-blue);">0.57</div>
                            </div>
                        </div>
                    </div>
                    <div style="margin-bottom: 10px;">
                        <div class="bar-container">
                            <span class="bar-label">-ness (happiness)</span>
                            <div class="bar">
                                <div class="bar-fill" style="width: 51%; background: var(--accent-blue);">0.51</div>
                            </div>
                        </div>
                    </div>
                    <div>
                        <div class="bar-container">
                            <span class="bar-label">-tion (creation)</span>
                            <div class="bar">
                                <div class="bar-fill" style="width: 50%; background: var(--accent-blue);">0.50</div>
                            </div>
                        </div>
                    </div>
                </div>
                
                <div class="card">
                    <h3>Special Analyses</h3>
                    <div class="metric metric-green" style="margin-bottom: 20px;">
                        <div class="metric-value" style="font-size: 2em;">0.77</div>
                        <div class="metric-label">Misspelling Robustness</div>
                    </div>
                    <p style="font-size: 13px; color: var(--text-secondary);">
                        Avg similarity between correct spelling and typos (definitelydefinately: 0.82)
                    </p>
                    <hr style="margin: 15px 0; border: none; border-top: 1px solid var(--border);">
                    <div class="metric metric-blue">
                        <div class="metric-value" style="font-size: 2em;">0.48</div>
                        <div class="metric-label">Compound Compositionality</div>
                    </div>
                    <p style="font-size: 13px; color: var(--text-secondary);">
                        How well compound  avg(word1, word2). E.g., sunflower  (sun+flower)/2
                    </p>
                </div>
            </div>
        </section>
        
        <!-- t-SNE Section -->
        <section id="tsne-viz">
            <h2> Semantic Space Visualization</h2>
            <div class="card">
                <div style="text-align: center;">
                    <img src="tsne_semantic_categories.png" alt="t-SNE Visualization" style="max-width: 100%; border-radius: 8px;">
                    <p style="margin-top: 15px; font-size: 13px; color: var(--text-secondary);">
                        2D visualization of word embeddings showing semantic clusters (e.g., professions, gender).
                    </p>
                </div>
            </div>
        </section>

        <!-- Error Analysis Section -->
        <section id="error-analysis">
            <h2>Error Analysis</h2>
            <div class="grid-2">
                <div class="card">
                    <h3>Worst Predictions (SimLex-999)</h3>
                    <p style="font-size: 13px; color: var(--text-secondary); margin-bottom: 15px;">
                        Synonyms are poorly captured — co-occurrence conflates similarity with relatedness.
                    </p>
                    <table class="data-table" style="width: 100%;">
                        <tr><th>Word Pair</th><th>Human</th><th>Model</th><th>Error</th></tr>
                        <tr><td>happy-cheerful</td><td>9.55</td><td>0.06</td><td style="color: #c0392b;">0.89</td></tr>
                        <tr><td>keep-possess</td><td>8.27</td><td>-0.01</td><td style="color: #c0392b;">0.84</td></tr>
                        <tr><td>quick-rapid</td><td>9.70</td><td>0.13</td><td style="color: #c0392b;">0.84</td></tr>
                        <tr><td>racket-noise</td><td>8.10</td><td>-0.02</td><td style="color: #c0392b;">0.83</td></tr>
                        <tr><td>proclaim-announce</td><td>8.18</td><td>0.01</td><td style="color: #c0392b;">0.81</td></tr>
                    </table>
                </div>
                <div class="card">
                    <h3>Performance by Part of Speech</h3>
                    <p style="font-size: 13px; color: var(--text-secondary); margin-bottom: 15px;">
                        Verbs show <strong>negative correlation</strong> — co-occurrence fails on action words.
                    </p>
                    <div style="margin-bottom: 15px;">
                        <div class="bar-container">
                            <span class="bar-label">Nouns (n=907)</span>
                            <div class="bar">
                                <div class="bar-fill" style="width: 23.1%; background: var(--accent-green);">ρ=0.23</div>
                            </div>
                        </div>
                    </div>
                    <div style="margin-bottom: 15px;">
                        <div class="bar-container">
                            <span class="bar-label">Adjectives (n=36)</span>
                            <div class="bar">
                                <div class="bar-fill" style="width: 6.3%; background: var(--accent-blue);">ρ=0.06</div>
                            </div>
                        </div>
                    </div>
                    <div>
                        <div class="bar-container">
                            <span class="bar-label">Verbs (n=56)</span>
                            <div class="bar">
                                <div class="bar-fill" style="width: 28.2%; background: #c0392b;">ρ=-0.28</div>
                            </div>
                        </div>
                    </div>
                    <p style="font-size: 12px; color: var(--text-secondary); margin-top: 15px;">
                        <strong>Hypothesis:</strong> Verbs require syntactic context that window-based co-occurrence misses.
                    </p>
                </div>
            </div>
            <div class="card" style="margin-top: 20px;">
                <h3>Failed Analogies</h3>
                <p style="font-size: 13px; color: var(--text-secondary); margin-bottom: 15px;">
                    Analogy accuracy: <strong>75%</strong> (top-5). Semantic analogies fail; morphological ones succeed.
                </p>
                <div class="grid-2">
                    <div style="padding: 15px; background: #fff5f5; border-radius: 8px; border-left: 4px solid #c0392b;">
                        <strong>king:man::woman:?</strong><br>
                        <span style="color: #c0392b;">Got: victim</span> (expected: queen)
                    </div>
                    <div style="padding: 15px; background: #fff5f5; border-radius: 8px; border-left: 4px solid #c0392b;">
                        <strong>paris:france::germany:?</strong><br>
                        <span style="color: #c0392b;">Got: sweden</span> (expected: berlin)
                    </div>
                </div>
                <p style="font-size: 12px; color: var(--text-secondary); margin-top: 15px;">
                    <strong>Why?</strong> Co-occurrence captures contextual associations, not semantic relations. News corpus biases ("woman" + "victim" in crime reporting) and topical similarity (European countries) override relational structure.
                </p>
            </div>
        </section>

        <!-- Word Explorer Section -->
        <section id="explorer">
            <h2> Word Similarity Explorer</h2>
            <div class="category-filters" id="category-filters">
                <!-- Filled by JS -->
            </div>
            <input type="text" class="search-box" id="search" placeholder="Search words...">
            <div class="word-grid" id="word-cards">
                <!-- Filled by JS -->
            </div>
        </section>
    </div>
    
    <script>
        // Data
        const translations = TRANSLATIONS_PLACEHOLDER;
        const wordData = WORD_DATA_PLACEHOLDER;
        const categories = CATEGORIES_PLACEHOLDER;
        
        // Render translations
        function renderTranslations() {
            const container = document.getElementById('translations');
            translations.forEach(t => {
                container.innerHTML += `
                    <div class="translation-row">
                        <span class="translation-en">${t.en}</span>
                        <span class="translation-arrow"></span>
                        <div class="translation-hi">
                            ${t.hi.map(h => `<span>${h}</span>`).join('')}
                        </div>
                    </div>
                `;
            });
        }
        
        // Render word cards
        function renderWordCards() {
            const container = document.getElementById('word-cards');
            Object.keys(wordData).sort().forEach(word => {
                const info = wordData[word];
                const card = document.createElement('div');
                card.className = 'word-card';
                card.style.borderTopColor = info.color;
                card.setAttribute('data-word', word.toLowerCase());
                card.setAttribute('data-category', info.category);
                
                let html = `<h4>${word} <span class="tag tag-info">${info.category.split(' ')[0]}</span></h4>`;
                info.similar.slice(0, 6).forEach((s, i) => {
                    html += `
                        <div class="similar-item">
                            <span>${i+1}. ${s.word}</span>
                            <span class="sim-score">${s.similarity.toFixed(3)}</span>
                        </div>
                    `;
                });
                
                card.innerHTML = html;
                container.appendChild(card);
            });
        }
        
        // Search filter
        let activeCategory = 'all';
        
        function filterCards() {
            const query = document.getElementById('search').value.toLowerCase();
            document.querySelectorAll('.word-card').forEach(card => {
                const word = card.getAttribute('data-word');
                const category = card.getAttribute('data-category');
                const matchesSearch = word.includes(query);
                const matchesCategory = activeCategory === 'all' || category === activeCategory;
                card.classList.toggle('hidden', !(matchesSearch && matchesCategory));
            });
        }
        
        document.getElementById('search').addEventListener('keyup', filterCards);
        
        // Build category filters
        function buildCategoryFilters() {
            const container = document.getElementById('category-filters');
            const allBtn = document.createElement('button');
            allBtn.className = 'filter-btn active';
            allBtn.style.background = '#2c3e50';
            allBtn.textContent = 'All';
            allBtn.onclick = () => setCategory('all');
            container.appendChild(allBtn);
            
            Object.keys(categories).forEach(cat => {
                const color = categories[cat].color;
                const count = Object.values(wordData).filter(w => w.category === cat).length;
                if (count > 0) {
                    const btn = document.createElement('button');
                    btn.className = 'filter-btn';
                    btn.setAttribute('data-cat', cat);
                    btn.style.border = '2px solid ' + color;
                    btn.textContent = cat + ' (' + count + ')';
                    btn.onclick = () => setCategory(cat);
                    container.appendChild(btn);
                }
            });
        }
        
        function setCategory(cat) {
            activeCategory = cat;
            document.querySelectorAll('.filter-btn').forEach(btn => {
                const btnCat = btn.getAttribute('data-cat') || 'all';
                if (btnCat === cat || (cat === 'all' && !btn.getAttribute('data-cat'))) {
                    btn.classList.add('active');
                    if (cat === 'all') {
                        btn.style.background = '#2c3e50';
                    } else {
                        btn.style.background = categories[cat].color;
                    }
                } else {
                    btn.classList.remove('active');
                    btn.style.background = '';
                }
            });
            filterCards();
        }
        
        // Smooth scroll for nav
        document.querySelectorAll('nav a[href^="#"]').forEach(a => {
            a.addEventListener('click', function(e) {
                e.preventDefault();
                const target = document.querySelector(this.getAttribute('href'));
                if (target) {
                    target.scrollIntoView({ behavior: 'smooth' });
                    document.querySelectorAll('nav a').forEach(x => x.classList.remove('active'));
                    this.classList.add('active');
                }
            });
        });
        
        // Init
        renderTranslations();
        buildCategoryFilters();
        renderWordCards();
    </script>
</body>
</html>'''
    
    # Insert data
    html = html.replace('TRANSLATIONS_PLACEHOLDER', json.dumps(TRANSLATION_EXAMPLES))
    html = html.replace('WORD_DATA_PLACEHOLDER', json.dumps(similarity_data))
    html = html.replace('CATEGORIES_PLACEHOLDER', json.dumps(WORD_CATEGORIES))
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"Dashboard saved to {output_path}")

def main():
    print("=" * 60)
    print("Generating Comprehensive Results Dashboard")
    print("=" * 60)
    
    # Load embeddings for word explorer
    FASTTEXT_PATH = Path('data/embeddings/cc.en.300.vec')
    
    print("\n1. Loading embeddings...")
    emb, w2i, i2w = load_fasttext_embeddings(str(FASTTEXT_PATH), max_words=50000)
    
    # Generate similarity data
    print("\n2. Computing word similarities...")
    similarity_data = {}
    for category, info in WORD_CATEGORIES.items():
        for word in info['words']:
            if word in w2i and word not in similarity_data:
                similar = find_similar_words(word, emb, w2i, i2w, top_k=8)
                similarity_data[word] = {
                    'category': category,
                    'color': info['color'],
                    'similar': [{'word': w, 'similarity': round(s, 4)} for w, s in similar]
                }
    
    print(f"   Generated data for {len(similarity_data)} words")
    
    # Generate dashboard
    output_dir = Path('results/visualizations')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n3. Generating HTML dashboard...")
    create_dashboard(similarity_data, output_dir / 'dashboard.html')
    
    print("\n" + "=" * 60)
    print("Dashboard Complete!")
    print(f"Open: results/visualizations/dashboard.html")
    print("=" * 60)

if __name__ == "__main__":
    main()
