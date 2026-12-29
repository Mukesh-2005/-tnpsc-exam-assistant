#!/usr/bin/env python3
"""
STEP 2: Generate Embeddings for Chunks

This script:
1. Reads chunk files from ./chunks/
2. Generates embeddings using Sentence-BERT
3. Saves embeddings + chunks together
4. Creates FAISS index for fast similarity search

Input: ./chunks/ (from step1_chunk_text.py)
Output: ./embeddings/ folder with embeddings + FAISS indices

Install first:
pip install sentence-transformers faiss-cpu numpy
"""

import os
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Try to import required libraries
try:
    from sentence_transformers import SentenceTransformer
    import faiss
except ImportError as e:
    print(f"❌ Missing required library: {e}")
    print("\nInstall with:")
    print("  pip install sentence-transformers faiss-cpu numpy")
    exit(1)

# ============================================================================
# CONFIGURATION
# ============================================================================

CHUNKS_FOLDER = "./chunks"
OUTPUT_FOLDER = "./embeddings"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Fast, 384 dimensions
CHUNK_SIZES = [256, 512, 1024]
BATCH_SIZE = 32  # Process chunks in batches for speed

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ============================================================================
# MAIN EMBEDDING GENERATION
# ============================================================================

def load_chunks(chunk_size):
    """Load chunks from JSONL file"""
    chunks_path = os.path.join(CHUNKS_FOLDER, f"chunks_{chunk_size}tokens", "chunks.jsonl")
    
    chunks = []
    with open(chunks_path, 'r', encoding='utf-8') as f:
        for line in f:
            chunks.append(json.loads(line))
    
    return chunks

def generate_embeddings(texts, model, batch_size=32):
    """
    Generate embeddings for texts using Sentence-BERT
    
    Args:
        texts: List of text strings
        model: SentenceTransformer model instance
        batch_size: Process in batches for speed
    
    Returns:
        numpy array of embeddings (N, 384)
    """
    
    print(f"\n  Generating embeddings for {len(texts)} chunks...")
    
    embeddings = []
    
    # Process in batches
    for i in tqdm(range(0, len(texts), batch_size), desc="  Embedding"):
        batch = texts[i:i+batch_size]
        batch_embeddings = model.encode(batch, show_progress_bar=False)
        embeddings.extend(batch_embeddings)
    
    return np.array(embeddings)

def create_faiss_index(embeddings):
    """
    Create FAISS index for fast similarity search
    
    Args:
        embeddings: numpy array (N, 384)
    
    Returns:
        FAISS index object
    """
    
    print("  Creating FAISS index...")
    
    # Create index
    dimension = embeddings.shape[1]  # 384 for MiniLM
    index = faiss.IndexFlatL2(dimension)  # L2 distance (Euclidean)
    index.add(embeddings.astype(np.float32))
    
    return index

def save_embeddings(chunks, embeddings, index, chunk_size, output_folder):
    """Save embeddings, chunks, and index to disk"""
    
    folder = os.path.join(output_folder, f"embeddings_{chunk_size}tokens")
    os.makedirs(folder, exist_ok=True)
    
    print(f"\n  Saving {chunk_size}-token embeddings...")
    
    # Save embeddings as numpy
    np.save(os.path.join(folder, "embeddings.npy"), embeddings)
    
    # Save chunks with embeddings as JSONL
    chunks_path = os.path.join(folder, "chunks_with_embeddings.jsonl")
    with open(chunks_path, 'w', encoding='utf-8') as f:
        for i, chunk in enumerate(chunks):
            chunk['embedding'] = embeddings[i].tolist()  # Convert to list for JSON
            f.write(json.dumps(chunk) + '\n')
    
    # Save FAISS index
    faiss.write_index(index, os.path.join(folder, "faiss_index.bin"))
    
    # Save metadata
    metadata = {
        'model': EMBEDDING_MODEL,
        'embedding_dim': embeddings.shape[1],
        'total_chunks': len(chunks),
        'chunk_size_tokens': chunk_size
    }
    
    with open(os.path.join(folder, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"  ✓ Saved to {folder}/")

# ============================================================================
# PROCESS ALL CHUNK SIZES
# ============================================================================

def main():
    print("="*70)
    print("STEP 2: GENERATE EMBEDDINGS FOR CHUNKS")
    print("="*70)
    
    print(f"\nLoading model: {EMBEDDING_MODEL}")
    print("(This may take 30-60 seconds on first run...)\n")
    
    # Load model once (reuse for all chunks)
    try:
        model = SentenceTransformer(EMBEDDING_MODEL)
        print(f"✓ Model loaded: {EMBEDDING_MODEL}")
        print(f"  Embedding dimension: 384")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return
    
    total_embeddings = 0
    
    # Process each chunk size
    for chunk_size in CHUNK_SIZES:
        print(f"\n" + "-"*70)
        print(f"Processing {chunk_size}-token chunks...")
        print("-"*70)
        
        try:
            # Load chunks
            print(f"  Loading chunks...")
            chunks = load_chunks(chunk_size)
            print(f"  ✓ Loaded {len(chunks)} chunks")
            
            # Extract text only (for embedding)
            texts = [chunk['text'] for chunk in chunks]
            
            # Generate embeddings
            embeddings = generate_embeddings(texts, model, batch_size=BATCH_SIZE)
            print(f"  ✓ Generated embeddings: shape {embeddings.shape}")
            
            # Create FAISS index
            index = create_faiss_index(embeddings)
            
            # Save everything
            save_embeddings(chunks, embeddings, index, chunk_size, OUTPUT_FOLDER)
            
            total_embeddings += len(chunks)
            
        except Exception as e:
            print(f"  ❌ Error processing {chunk_size}-token chunks: {e}")
            continue
    
    # Summary
    print("\n" + "="*70)
    print("EMBEDDING GENERATION COMPLETE")
    print("="*70)
    print(f"\n✓ Total embeddings generated: {total_embeddings:,}")
    print(f"✓ Embedding model: {EMBEDDING_MODEL}")
    print(f"✓ Output folder: {OUTPUT_FOLDER}/")
    print(f"\nOutput structure:")
    print(f"  ./embeddings/")
    print(f"  ├── embeddings_256tokens/")
    print(f"  │   ├── embeddings.npy (numpy array)")
    print(f"  │   ├── faiss_index.bin (search index)")
    print(f"  │   ├── chunks_with_embeddings.jsonl")
    print(f"  │   └── metadata.json")
    print(f"  ├── embeddings_512tokens/")
    print(f"  │   └── ...")
    print(f"  └── embeddings_1024tokens/")
    print(f"      └── ...")
    print(f"\nNext step: STEP 3 - Build the RAG system!")
    print("="*70)

if __name__ == "__main__":
    main()