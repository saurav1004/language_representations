#!/usr/bin/env python3
"""
Quick Win 1: t-SNE Visualization with Semantic Categories
Creates publication-ready visualizations of word embeddings
"""

import sys
sys.path.insert(0, '.')

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from pathlib import Path
from src.embeddings import load_fasttext_embeddings

# Semantic categories for visualization
SEMANTIC_CATEGORIES = {
    'Countries': ['usa', 'china', 'india', 'germany', 'france', 'japan', 'russia', 'brazil', 'uk', 'canada'],
    'Animals': ['dog', 'cat', 'bird', 'fish', 'horse', 'elephant', 'lion', 'tiger', 'monkey', 'snake'],
    'Emotions': ['happy', 'sad', 'angry', 'fear', 'love', 'hate', 'joy', 'surprise', 'disgust', 'trust'],
    'Professions': ['doctor', 'engineer', 'teacher', 'lawyer', 'scientist', 'artist', 'nurse', 'pilot', 'chef', 'writer'],
    'Sports': ['football', 'basketball', 'tennis', 'cricket', 'hockey', 'golf', 'swimming', 'boxing', 'soccer', 'baseball'],
    'Technology': ['computer', 'internet', 'software', 'phone', 'laptop', 'robot', 'algorithm', 'database', 'network', 'server'],
    'Nature': ['mountain', 'river', 'ocean', 'forest', 'desert', 'island', 'valley', 'lake', 'volcano', 'glacier'],
    'Food': ['pizza', 'rice', 'bread', 'meat', 'vegetable', 'fruit', 'cheese', 'pasta', 'soup', 'salad'],
}

# Colors for each category
CATEGORY_COLORS = {
    'Countries': '#e41a1c',
    'Animals': '#377eb8', 
    'Emotions': '#4daf4a',
    'Professions': '#984ea3',
    'Sports': '#ff7f00',
    'Technology': '#ffff33',
    'Nature': '#a65628',
    'Food': '#f781bf',
}

def create_tsne_visualization(embeddings, word_to_idx, output_path, title="Word Embedding Space"):
    """Create t-SNE plot with semantic category coloring."""
    
    # Collect words and their embeddings
    words = []
    vectors = []
    categories = []
    colors = []
    
    for category, word_list in SEMANTIC_CATEGORIES.items():
        for word in word_list:
            if word in word_to_idx:
                words.append(word)
                vectors.append(embeddings[word_to_idx[word]])
                categories.append(category)
                colors.append(CATEGORY_COLORS[category])
    
    if len(words) < 10:
        print("Not enough words found in vocabulary!")
        return
    
    vectors = np.array(vectors)
    print(f"Running t-SNE on {len(words)} words...")
    
    # Run t-SNE
    tsne = TSNE(n_components=2, perplexity=min(30, len(words)-1), 
                max_iter=1000, random_state=42, init='pca')
    coords = tsne.fit_transform(vectors)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Plot each category
    for category in SEMANTIC_CATEGORIES.keys():
        mask = [c == category for c in categories]
        if any(mask):
            cat_coords = coords[mask]
            cat_words = [w for w, m in zip(words, mask) if m]
            
            ax.scatter(cat_coords[:, 0], cat_coords[:, 1], 
                      c=CATEGORY_COLORS[category], 
                      label=category, s=150, alpha=0.7, 
                      edgecolors='white', linewidths=1)
            
            # Add labels
            for i, word in enumerate(cat_words):
                ax.annotate(word, (cat_coords[i, 0], cat_coords[i, 1]),
                           fontsize=9, alpha=0.85,
                           xytext=(5, 5), textcoords='offset points')
    
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved visualization to {output_path}")
    return coords, words, categories

def create_analogy_visualization(embeddings, word_to_idx, output_path):
    """Visualize word analogies in 2D space."""
    
    # Famous analogies
    analogies = [
        ('king', 'queen', 'man', 'woman'),
        ('paris', 'france', 'berlin', 'germany'),
        ('good', 'better', 'bad', 'worse'),
    ]
    
    words = []
    vectors = []
    analogy_groups = []
    
    for i, (a, b, c, d) in enumerate(analogies):
        for word in [a, b, c, d]:
            if word in word_to_idx:
                words.append(word)
                vectors.append(embeddings[word_to_idx[word]])
                analogy_groups.append(i)
    
    if len(words) < 4:
        print("Not enough analogy words found!")
        return
        
    vectors = np.array(vectors)
    
    # Use PCA for analogies (preserves linear relationships better than t-SNE)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    coords = pca.fit_transform(vectors)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['#e41a1c', '#377eb8', '#4daf4a']
    markers = ['o', 's', '^']
    
    for i, (a, b, c, d) in enumerate(analogies):
        mask = [g == i for g in analogy_groups]
        if any(mask):
            group_coords = coords[mask]
            group_words = [w for w, m in zip(words, mask) if m]
            
            ax.scatter(group_coords[:, 0], group_coords[:, 1],
                      c=colors[i], marker=markers[i], s=200, alpha=0.7,
                      label=f'{a}:{b} :: {c}:{d}', edgecolors='white', linewidths=2)
            
            for j, word in enumerate(group_words):
                ax.annotate(word, (group_coords[j, 0], group_coords[j, 1]),
                           fontsize=11, fontweight='bold',
                           xytext=(8, 8), textcoords='offset points')
            
            # Draw arrows showing analogy relationships
            if len(group_coords) >= 2:
                # Draw line from first word to second
                ax.annotate('', xy=group_coords[1], xytext=group_coords[0],
                           arrowprops=dict(arrowstyle='->', color=colors[i], lw=2))
    
    ax.legend(loc='upper right', fontsize=10)
    ax.set_title('Word Analogy Relationships in Embedding Space', fontsize=14, fontweight='bold')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved analogy visualization to {output_path}")

def main():
    print("=" * 60)
    print("Quick Win 1: t-SNE Visualizations")
    print("=" * 60)
    
    # Load embeddings
    FASTTEXT_PATH = Path('data/embeddings/cc.en.300.vec')
    
    print("\n1. Loading FastText embeddings...")
    emb, w2i, i2w = load_fasttext_embeddings(str(FASTTEXT_PATH), max_words=50000)
    
    # Create output directory
    output_dir = Path('results/visualizations')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create t-SNE visualization
    print("\n2. Creating semantic category t-SNE...")
    create_tsne_visualization(
        emb, w2i, 
        output_dir / 'tsne_semantic_categories.png',
        title='FastText Embeddings: Semantic Categories'
    )
    
    # Create analogy visualization
    print("\n3. Creating analogy visualization...")
    create_analogy_visualization(
        emb, w2i,
        output_dir / 'analogy_relationships.png'
    )
    
    print(f"\n{'='*60}")
    print("Visualizations saved to results/visualizations/")
    print("=" * 60)

if __name__ == "__main__":
    main()
