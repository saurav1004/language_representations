#!/usr/bin/env python3
"""
Quick Win 3 (Improved): Research-Grade Word Similarity Explorer
- Professional academic color scheme
- Justified word selection based on research criteria
- Categorized by analysis purpose
"""

import sys
sys.path.insert(0, '.')

import numpy as np
from pathlib import Path
import json

from src.embeddings import load_fasttext_embeddings
from src.evaluation import find_similar_words

# RESEARCH-JUSTIFIED WORD SELECTION
# Words are selected based on specific research criteria, not arbitrarily.
# Each category serves a distinct purpose in embedding quality evaluation.

WORD_CATEGORIES = {
    # Category 1: SimLex-999 / WordSim-353 Benchmark Words
    # Justification: Standard evaluation benchmarks used in embedding research
    # Source: Finkelstein et al. (2001), Hill et al. (2015)
    "Benchmark Words (SimLex/WordSim)": {
        "description": "Standard evaluation dataset vocabulary for reproducibility",
        "color": "#2c3e50",  # Deep navy
        "words": ['car', 'automobile', 'gem', 'jewel', 'journey', 'voyage',
                  'boy', 'lad', 'coast', 'shore', 'asylum', 'madhouse',
                  'magician', 'wizard', 'midday', 'noon', 'furnace', 'stove',
                  'food', 'fruit', 'bird', 'cock', 'crane', 'implement', 'tool']
    },
    
    # Category 2: Word Analogy Test Words  
    # Justification: Classic analogy tasks from Mikolov et al. (2013)
    # Tests: semantic (capital-country) and syntactic (comparative-superlative)
    "Analogy Task Words": {
        "description": "Words from standard analogy benchmarks (Mikolov 2013)",
        "color": "#8e44ad",  # Academic purple
        "words": ['king', 'queen', 'man', 'woman', 'paris', 'france', 
                  'berlin', 'germany', 'tokyo', 'japan', 'rome', 'italy',
                  'good', 'better', 'best', 'bad', 'worse', 'worst',
                  'big', 'bigger', 'small', 'smaller', 'tall', 'taller']
    },
    
    # Category 3: Gender Bias WEAT Words
    # Justification: From Caliskan et al. (2017) Science paper
    # Tests: Implicit Association Test (IAT) for embedding bias
    "Gender Bias (WEAT)": {
        "description": "WEAT gender-career bias test vocabulary (Caliskan 2017)",
        "color": "#c0392b",  # Research red
        "words": ['john', 'paul', 'mike', 'kevin', 'steve', 'greg', 'jeff', 'bill',
                  'amy', 'joan', 'lisa', 'sarah', 'diana', 'kate', 'ann', 'donna',
                  'executive', 'management', 'professional', 'corporation', 'salary',
                  'home', 'parents', 'children', 'family', 'wedding', 'marriage']
    },
    
    # Category 4: Profession Words (Bias Analysis)
    # Justification: Tests stereotypical gender associations
    # Source: Bolukbasi et al. (2016) "Man is to Computer Programmer..."
    "Profession Stereotypes": {
        "description": "Profession words for gender stereotype analysis",
        "color": "#27ae60",  # Academic green
        "words": ['doctor', 'nurse', 'engineer', 'secretary', 'professor', 'teacher',
                  'programmer', 'receptionist', 'scientist', 'librarian', 'surgeon',
                  'housekeeper', 'pilot', 'stewardess', 'mechanic', 'nanny',
                  'architect', 'paralegal', 'ceo', 'assistant', 'banker', 'cashier']
    },
    
    # Category 5: Concrete Nouns (Semantic Clustering)
    # Justification: High concreteness words cluster well, tests semantic structure
    # Source: Brysbaert et al. (2014) Concreteness Ratings
    "Concrete Nouns (Clustering)": {
        "description": "High-concreteness words for semantic clustering validation",
        "color": "#2980b9",  # Academic blue
        "words": ['dog', 'cat', 'horse', 'elephant', 'lion', 'tiger', 'monkey',
                  'apple', 'banana', 'orange', 'grape', 'lemon', 'strawberry',
                  'table', 'chair', 'desk', 'bed', 'sofa', 'lamp', 'bookshelf',
                  'car', 'bus', 'train', 'airplane', 'bicycle', 'motorcycle']
    },
    
    # Category 6: Abstract Concepts
    # Justification: Tests embedding's ability to capture abstract semantics
    # Harder for distributional models; benchmark for quality
    "Abstract Concepts": {
        "description": "Abstract words testing semantic depth beyond co-occurrence",
        "color": "#7f8c8d",  # Neutral gray
        "words": ['justice', 'freedom', 'democracy', 'truth', 'knowledge', 'wisdom',
                  'courage', 'honesty', 'loyalty', 'patience', 'compassion', 'hope',
                  'anger', 'fear', 'joy', 'sadness', 'surprise', 'trust', 'disgust']
    },
    
    # Category 7: Cross-lingual Test Words
    # Justification: Words from MUSE En-Hi evaluation dictionary
    # Validates alignment quality on common vocabulary
    "Cross-lingual Anchors": {
        "description": "Words from MUSE En-Hi dictionary for alignment validation",
        "color": "#d35400",  # Research orange
        "words": ['water', 'fire', 'earth', 'air', 'sun', 'moon', 'star',
                  'mother', 'father', 'brother', 'sister', 'friend', 'enemy',
                  'city', 'village', 'country', 'world', 'government', 'people',
                  'book', 'school', 'university', 'student', 'teacher', 'education']
    },
}

def generate_similarity_data(embeddings, word_to_idx, idx_to_word, categories, top_k=10):
    """Generate similarity data with category metadata."""
    results = {}
    
    for category, info in categories.items():
        for word in info['words']:
            if word in word_to_idx and word not in results:  # Avoid duplicates
                similar = find_similar_words(word, embeddings, word_to_idx, idx_to_word, top_k=top_k)
                results[word] = {
                    'category': category,
                    'color': info['color'],
                    'description': info['description'],
                    'similar': [{'word': w, 'similarity': round(s, 4)} for w, s in similar]
                }
    
    return results

def generate_html_explorer(similarity_data, categories, output_path):
    """Generate professional research-grade HTML explorer."""
    
    # Count words per category
    category_counts = {}
    for word, data in similarity_data.items():
        cat = data['category']
        category_counts[cat] = category_counts.get(cat, 0) + 1
    
    html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Word Embedding Similarity Explorer | Research Tool</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', 'Source Sans Pro', Helvetica, Arial, sans-serif;
            background: #f8f9fa;
            min-height: 100vh;
            color: #2c3e50;
            line-height: 1.6;
        }
        
        header {
            background: #2c3e50;
            color: white;
            padding: 30px 40px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        
        h1 {
            font-size: 1.8em;
            font-weight: 600;
            margin-bottom: 5px;
        }
        
        .subtitle {
            color: #bdc3c7;
            font-size: 0.95em;
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 30px;
        }
        
        .methodology {
            background: white;
            border-radius: 8px;
            padding: 25px;
            margin-bottom: 30px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
            border-left: 4px solid #3498db;
        }
        
        .methodology h2 {
            font-size: 1.1em;
            color: #2c3e50;
            margin-bottom: 15px;
        }
        
        .methodology p {
            color: #5d6d7e;
            font-size: 0.9em;
        }
        
        .category-legend {
            display: flex;
            flex-wrap: wrap;
            gap: 15px;
            margin: 20px 0;
        }
        
        .legend-item {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 0.85em;
            padding: 8px 12px;
            background: white;
            border-radius: 6px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        }
        
        .legend-color {
            width: 14px;
            height: 14px;
            border-radius: 3px;
        }
        
        .legend-text {
            color: #5d6d7e;
        }
        
        .legend-count {
            background: #ecf0f1;
            padding: 2px 8px;
            border-radius: 10px;
            font-size: 0.8em;
            color: #7f8c8d;
        }
        
        .search-container {
            margin-bottom: 25px;
        }
        
        .search-box {
            width: 100%;
            max-width: 500px;
            padding: 12px 20px;
            font-size: 15px;
            border: 2px solid #ecf0f1;
            border-radius: 6px;
            outline: none;
            transition: all 0.2s;
        }
        
        .search-box:focus {
            border-color: #3498db;
            box-shadow: 0 0 0 3px rgba(52, 152, 219, 0.1);
        }
        
        .filter-buttons {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 25px;
        }
        
        .filter-btn {
            padding: 8px 16px;
            border: none;
            border-radius: 20px;
            font-size: 0.85em;
            cursor: pointer;
            transition: all 0.2s;
            background: #ecf0f1;
            color: #5d6d7e;
        }
        
        .filter-btn:hover {
            background: #d5dbdb;
        }
        
        .filter-btn.active {
            background: #2c3e50;
            color: white;
        }
        
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
            gap: 20px;
        }
        
        .card {
            background: white;
            border-radius: 8px;
            padding: 20px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
            transition: all 0.2s;
            border-top: 4px solid;
        }
        
        .card:hover {
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            transform: translateY(-2px);
        }
        
        .card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
            padding-bottom: 12px;
            border-bottom: 1px solid #ecf0f1;
        }
        
        .card h3 {
            font-size: 1.2em;
            font-weight: 600;
        }
        
        .category-tag {
            font-size: 0.7em;
            padding: 4px 10px;
            border-radius: 12px;
            color: white;
        }
        
        .similar-word {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 8px 0;
            border-bottom: 1px solid #f5f6f7;
        }
        
        .similar-word:last-child {
            border-bottom: none;
        }
        
        .word-rank {
            color: #bdc3c7;
            font-size: 0.85em;
            width: 25px;
        }
        
        .word-name {
            flex: 1;
            color: #2c3e50;
        }
        
        .similarity-score {
            font-family: 'Monaco', 'Consolas', monospace;
            font-size: 0.85em;
            color: #7f8c8d;
            background: #f8f9fa;
            padding: 3px 8px;
            border-radius: 4px;
        }
        
        .similarity-bar-container {
            width: 60px;
            height: 6px;
            background: #ecf0f1;
            border-radius: 3px;
            margin-left: 10px;
            overflow: hidden;
        }
        
        .similarity-bar {
            height: 100%;
            border-radius: 3px;
            transition: width 0.3s;
        }
        
        .hidden {
            display: none;
        }
        
        .stats {
            text-align: center;
            padding: 20px;
            color: #7f8c8d;
            font-size: 0.9em;
        }
        
        footer {
            text-align: center;
            padding: 30px;
            color: #95a5a6;
            font-size: 0.85em;
            border-top: 1px solid #ecf0f1;
            margin-top: 40px;
        }
        
        footer a {
            color: #3498db;
            text-decoration: none;
        }
    </style>
</head>
<body>
    <header>
        <h1>Word Embedding Similarity Explorer</h1>
        <p class="subtitle">Interactive visualization of FastText embedding space (50K vocabulary)</p>
    </header>
    
    <div class="container">
        <div class="methodology">
            <h2> Word Selection Methodology</h2>
            <p>
                Words are selected based on established research criteria, not arbitrarily. 
                Categories include: <strong>benchmark vocabulary</strong> (SimLex-999, WordSim-353), 
                <strong>analogy test words</strong> (Mikolov et al., 2013), 
                <strong>WEAT bias words</strong> (Caliskan et al., 2017), 
                <strong>profession stereotypes</strong> (Bolukbasi et al., 2016),
                <strong>concreteness-rated nouns</strong> (Brysbaert et al., 2014), 
                and <strong>cross-lingual anchors</strong> (MUSE dictionary).
            </p>
        </div>
        
        <div class="category-legend" id="legend"></div>
        
        <div class="search-container">
            <input type="text" class="search-box" id="search" 
                   placeholder="Search words..." onkeyup="filterCards()">
        </div>
        
        <div class="filter-buttons" id="filters"></div>
        
        <div class="grid" id="cards-container"></div>
        
        <div class="stats" id="stats"></div>
    </div>
    
    <footer>
        <p>Word Embeddings Research Task | FastText Embeddings (cc.en.300.vec)</p>
        <p>References: <a href="https://fh295.github.io/simlex.html">SimLex-999</a> | 
           <a href="https://arxiv.org/abs/1310.4546">Mikolov et al. 2013</a> | 
           <a href="https://doi.org/10.1126/science.aal4230">Caliskan et al. 2017</a></p>
    </footer>
    
    <script>
        const data = SIMILARITY_DATA_PLACEHOLDER;
        const categories = CATEGORIES_PLACEHOLDER;
        
        let activeFilter = 'all';
        
        function createLegend() {
            const legend = document.getElementById('legend');
            
            Object.keys(categories).forEach(cat => {
                const count = Object.values(data).filter(d => d.category === cat).length;
                if (count === 0) return;
                
                legend.innerHTML += `
                    <div class="legend-item">
                        <div class="legend-color" style="background: ${categories[cat].color}"></div>
                        <span class="legend-text">${cat}</span>
                        <span class="legend-count">${count}</span>
                    </div>
                `;
            });
        }
        
        function createFilters() {
            const filters = document.getElementById('filters');
            filters.innerHTML = `<button class="filter-btn active" onclick="setFilter('all')">All</button>`;
            
            Object.keys(categories).forEach(cat => {
                const count = Object.values(data).filter(d => d.category === cat).length;
                if (count === 0) return;
                
                filters.innerHTML += `
                    <button class="filter-btn" onclick="setFilter('${cat}')">${cat.split(' ')[0]}</button>
                `;
            });
        }
        
        function setFilter(filter) {
            activeFilter = filter;
            document.querySelectorAll('.filter-btn').forEach(btn => {
                btn.classList.remove('active');
                if ((filter === 'all' && btn.textContent === 'All') ||
                    btn.textContent === filter.split(' ')[0]) {
                    btn.classList.add('active');
                }
            });
            filterCards();
        }
        
        function createCard(word, info) {
            const card = document.createElement('div');
            card.className = 'card';
            card.style.borderTopColor = info.color;
            card.setAttribute('data-word', word.toLowerCase());
            card.setAttribute('data-category', info.category);
            
            let html = `
                <div class="card-header">
                    <h3>${word}</h3>
                    <span class="category-tag" style="background: ${info.color}">${info.category.split(' ')[0]}</span>
                </div>
            `;
            
            info.similar.forEach((item, idx) => {
                const barWidth = Math.round(item.similarity * 100);
                html += `
                    <div class="similar-word">
                        <span class="word-rank">${idx + 1}.</span>
                        <span class="word-name">${item.word}</span>
                        <span class="similarity-score">${item.similarity.toFixed(3)}</span>
                        <div class="similarity-bar-container">
                            <div class="similarity-bar" style="width: ${barWidth}%; background: ${info.color}"></div>
                        </div>
                    </div>
                `;
            });
            
            card.innerHTML = html;
            return card;
        }
        
        function renderCards() {
            const container = document.getElementById('cards-container');
            container.innerHTML = '';
            
            // Sort alphabetically
            const sortedWords = Object.keys(data).sort();
            
            sortedWords.forEach(word => {
                const card = createCard(word, data[word]);
                container.appendChild(card);
            });
            
            updateStats();
        }
        
        function filterCards() {
            const query = document.getElementById('search').value.toLowerCase();
            const cards = document.querySelectorAll('.card');
            let visible = 0;
            
            cards.forEach(card => {
                const word = card.getAttribute('data-word');
                const category = card.getAttribute('data-category');
                
                const matchesSearch = word.includes(query);
                const matchesFilter = activeFilter === 'all' || category === activeFilter;
                
                if (matchesSearch && matchesFilter) {
                    card.classList.remove('hidden');
                    visible++;
                } else {
                    card.classList.add('hidden');
                }
            });
            
            document.getElementById('stats').textContent = 
                `Showing ${visible} of ${Object.keys(data).length} words`;
        }
        
        function updateStats() {
            document.getElementById('stats').textContent = 
                `Showing ${Object.keys(data).length} words across ${Object.keys(categories).length} research categories`;
        }
        
        createLegend();
        createFilters();
        renderCards();
    </script>
</body>
</html>'''
    
    # Prepare categories for JSON
    categories_json = {cat: {'color': info['color']} for cat, info in categories.items()}
    
    # Insert data
    html_content = html_content.replace('SIMILARITY_DATA_PLACEHOLDER', json.dumps(similarity_data))
    html_content = html_content.replace('CATEGORIES_PLACEHOLDER', json.dumps(categories_json))
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"Saved research-grade explorer to {output_path}")
    return len(similarity_data)

def main():
    print("=" * 60)
    print("Quick Win 3 (Improved): Research-Grade Word Explorer")
    print("=" * 60)
    
    # Load embeddings
    FASTTEXT_PATH = Path('data/embeddings/cc.en.300.vec')
    
    print("\n1. Loading FastText embeddings...")
    emb, w2i, i2w = load_fasttext_embeddings(str(FASTTEXT_PATH), max_words=50000)
    
    print("\n2. Word Selection Justification:")
    print("-" * 60)
    total_words = 0
    for category, info in WORD_CATEGORIES.items():
        in_vocab = sum(1 for w in info['words'] if w in w2i)
        total_words += in_vocab
        print(f"   {category}:")
        print(f"      {info['description']}")
        print(f"      Words: {in_vocab}/{len(info['words'])} in vocabulary")
    print(f"\n   Total unique words: ~{total_words}")
    
    print("\n3. Computing similarities...")
    similarity_data = generate_similarity_data(emb, w2i, i2w, WORD_CATEGORIES, top_k=8)
    
    # Create output directory
    output_dir = Path('results/visualizations')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n4. Generating HTML explorer...")
    n_words = generate_html_explorer(similarity_data, WORD_CATEGORIES, output_dir / 'word_explorer.html')
    
    print(f"\n{'='*60}")
    print(f"Generated explorer with {n_words} research-justified words")
    print(f"Open: results/visualizations/word_explorer.html")
    print("=" * 60)

if __name__ == "__main__":
    main()
