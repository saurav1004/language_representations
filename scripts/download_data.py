#!/usr/bin/env python3
"""
Data Download Script
====================
Download required datasets and pretrained embeddings.
"""

import os
import requests
import zipfile
from pathlib import Path
from tqdm import tqdm

# Paths
DATA_DIR = Path(__file__).parent.parent / 'data'
CORPORA_DIR = DATA_DIR / 'corpora'
EMBEDDINGS_DIR = DATA_DIR / 'embeddings'
EVAL_DIR = DATA_DIR / 'evaluation'

def download_file(url: str, filepath: Path, desc: str = None):
    """Download file with progress bar."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    if filepath.exists():
        print(f"  Already exists: {filepath}")
        return
    
    print(f"  Downloading: {url}")
    response = requests.get(url, stream=True)
    total = int(response.headers.get('content-length', 0))
    
    with open(filepath, 'wb') as f, tqdm(
        desc=desc or filepath.name,
        total=total,
        unit='iB',
        unit_scale=True
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))

def download_simlex999():
    """Download SimLex-999 dataset."""
    print("\n[1/6] Downloading SimLex-999...")
    url = "https://fh295.github.io/SimLex-999.zip"
    zip_path = EVAL_DIR / "simlex999.zip"
    
    download_file(url, zip_path)
    
    # Extract
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(EVAL_DIR)
    print("  Extracted to:", EVAL_DIR / "SimLex-999")

def download_wordsim353():
    """Download WordSim-353 dataset."""
    print("\n[2/6] Downloading WordSim-353...")
    url = "https://gabrilovich.com/resources/data/wordsim353/wordsim353.zip"
    zip_path = EVAL_DIR / "wordsim353.zip"
    
    download_file(url, zip_path)
    
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(EVAL_DIR)
    print("  Extracted to:", EVAL_DIR / "wordsim353")

def download_muse_dictionary():
    """Download MUSE English-Hindi bilingual dictionary."""
    print("\n[3/6] Downloading MUSE English-Hindi dictionary...")
    base_url = "https://dl.fbaipublicfiles.com/arrival/dictionaries"
    
    # Training dictionary
    train_url = f"{base_url}/en-hi.txt"
    train_path = EVAL_DIR / "muse_en_hi_train.txt"
    download_file(train_url, train_path)
    
    # Test dictionary
    test_url = f"{base_url}/en-hi.5000-6500.txt"
    test_path = EVAL_DIR / "muse_en_hi_test.txt"
    download_file(test_url, test_path)

def download_crows_pairs():
    """Download CrowS-Pairs bias dataset."""
    print("\n[4/6] Downloading CrowS-Pairs...")
    url = "https://raw.githubusercontent.com/nyu-mll/crows-pairs/master/data/crows_pairs_anonymized.csv"
    filepath = EVAL_DIR / "crows_pairs.csv"
    download_file(url, filepath)

def print_fasttext_instructions():
    """Print instructions for downloading FastText embeddings."""
    print("\n[5/6] FastText Embeddings Instructions:")
    print("  Due to large file sizes, please download manually:")
    print()
    print("  English (cc.en.300.vec.gz - ~4.2GB):")
    print("    wget https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.en.300.vec.gz")
    print("    gunzip cc.en.300.vec.gz")
    print("    mv cc.en.300.vec data/embeddings/")
    print()
    print("  Hindi (cc.hi.300.vec.gz - ~350MB):")
    print("    wget https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.hi.300.vec.gz")
    print("    gunzip cc.hi.300.vec.gz")
    print("    mv cc.hi.300.vec data/embeddings/")

def print_corpus_instructions():
    """Print instructions for downloading Leipzig corpus."""
    print("\n[6/6] Leipzig Wortschatz Corpus Instructions:")
    print("  1. Visit: https://wortschatz.uni-leipzig.de/en/download/English")
    print("  2. Download: eng_news_2023_300K.tar.gz (or similar 300K+ sentences)")
    print("  3. Extract and place *-sentences.txt in: data/corpora/")
    print()
    print("  For Hindi:")
    print("  1. Visit: https://wortschatz.uni-leipzig.de/en/download/Hindi")
    print("  2. Download an appropriate corpus")
    print("  3. Extract and place in: data/corpora/")

def main():
    """Download all datasets."""
    print("=" * 60)
    print("Word Embeddings Research - Data Download")
    print("=" * 60)
    
    # Create directories
    CORPORA_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    
    # Download small datasets
    try:
        download_simlex999()
    except Exception as e:
        print(f"  Error: {e}")
    
    try:
        download_wordsim353()
    except Exception as e:
        print(f"  Error: {e}")
    
    try:
        download_muse_dictionary()
    except Exception as e:
        print(f"  Error: {e}")
    
    try:
        download_crows_pairs()
    except Exception as e:
        print(f"  Error: {e}")
    
    # Print instructions for large files
    print_fasttext_instructions()
    print_corpus_instructions()
    
    print("\n" + "=" * 60)
    print("Download script complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
