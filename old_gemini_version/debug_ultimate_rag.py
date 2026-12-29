#!/usr/bin/env python3
"""
DEBUG ULTIMATE_RAG: Why did two-stage extraction hit 0%?

Hypothesis: Two-stage approach has multiple failure points
1. Stage 1 (Fact extraction) might fail silently
2. Stage 2 (Answer generation using facts) might be too strict
3. Combined = everything fails

This script tests each stage separately.
"""

import os
import json
import numpy as np
import time
from typing import List, Dict
from tqdm import tqdm

try:
    import faiss
    import google.genai as genai
    from sentence_transformers import SentenceTransformer, util
except ImportError as e:
    print(f"❌ Missing library: {e}")
    exit(1)

# ============================================================================
# CONFIGURATION
# ============================================================================

EMBEDDINGS_FOLDER = "./embeddings"
CHUNK_SIZE = 512
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
MODEL_NAME = "gemini-3.7-flash"

# ============================================================================
# RETRIEVER
# ============================================================================

class VectorRetriever:
    """Vector retriever"""
    
    def __init__(self, chunks: List[Dict], embeddings: np.ndarray, faiss_index):
        self.chunks = chunks
        self.embeddings = embeddings
        self.faiss_index = faiss_index
    
    def retrieve(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        distances, indices = self.faiss_index.search(query_embedding, top_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            chunk = self.chunks[idx].copy()
            chunk['retrieval_score'] = float(1.0 / (1.0 + dist))
            results.append(chunk)
        
        return results

# ============================================================================
# DEBUG TWO-STAGE EXTRACTION
# ============================================================================

class TwoStageDebugger:
    """Debug two-stage extraction step-by-step"""
    
    def __init__(self, model_name: str, api_key: str):
        if not api_key:
            api_key = os.getenv("GOOGLE_API_KEY")
        
       
        self.client = genai.Client(api_key=api_key)
        self.model = model_name
    
    def stage1_extract_facts(self, chunks: List[Dict], test_mode: bool = False) -> str:
        """STAGE 1: Extract facts from chunks"""
        
        combined_text = "\n".join([
            f"[{chunk.get('source_file', 'Unknown')}] {chunk['text']}"
            for chunk in chunks
        ])
        
        # Limit text for testing
        if test_mode:
            combined_text = combined_text[:2000]
        
        extraction_prompt = f"""Extract all key FACTS (numbers, dates, percentages, names) from this text.
Return ONLY factual statements that directly appear in the text.
Do NOT infer or interpret. List one fact per line.

TEXT:
{combined_text}

KEY FACTS:"""
        
        print("  [Stage 1] Extracting facts...")
        
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=extraction_prompt,
                config=genai.types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=200
                )
            )
            facts = response.text
            print(f"  [Stage 1] ✓ Extracted {len(facts.split(chr(10)))} facts")
            return facts
        except Exception as e:
            print(f"  [Stage 1] ✗ FAILED: {str(e)[:100]}")
            return ""
    
    def stage2_generate_answer(self, query: str, chunks: List[Dict], facts: str) -> str:
        """STAGE 2: Generate answer using extracted facts"""
        
        context = "\n\n".join([
            f"[{i+1}] {chunk['text'][:200]}"
            for i, chunk in enumerate(chunks)
        ])
        
        prompt = f"""Using ONLY these facts, answer the question:

FACTS:
{facts}

QUESTION: {query}

ANSWER (using ONLY the facts above):"""
        
        print("  [Stage 2] Generating answer using facts...")
        
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=genai.types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=150
                )
            )
            answer = response.text
            print(f"  [Stage 2] ✓ Generated answer ({len(answer)} chars)")
            return answer
        except Exception as e:
            print(f"  [Stage 2] ✗ FAILED: {str(e)[:100]}")
            return ""
    
    def test_both_stages(self, query: str, chunks: List[Dict], expected: str) -> Dict:
        """Test both stages and debug failures"""
        
        print(f"\nQ: {query[:60]}...")
        print(f"Expected: {expected[:60]}...")
        
        # Stage 1
        facts = self.stage1_extract_facts(chunks, test_mode=True)
        
        if not facts:
            return {
                'query': query[:60],
                'stage1_success': False,
                'stage2_success': False,
                'reason': 'Stage 1 failed or returned empty'
            }
        
        print(f"  Facts extracted:\n{facts[:200]}...")
        
        # Stage 2
        answer = self.stage2_generate_answer(query, chunks, facts)
        
        if not answer:
            return {
                'query': query[:60],
                'stage1_success': True,
                'stage2_success': False,
                'facts': facts[:100],
                'reason': 'Stage 2 failed or returned empty'
            }
        
        # Check if correct
        correct = expected.lower() in answer.lower()
        
        return {
            'query': query[:60],
            'expected': expected[:60],
            'facts': facts[:100],
            'answer': answer[:100],
            'stage1_success': True,
            'stage2_success': True,
            'correct': correct,
            'reason': 'Complete' if correct else 'Generated but wrong answer'
        }

# ============================================================================
# MAIN DEBUG
# ============================================================================

def load_data():
    """Load embeddings and chunks"""
    
    folder = os.path.join(EMBEDDINGS_FOLDER, f"embeddings_{CHUNK_SIZE}tokens")
    
    print(f"Loading embeddings from {folder}...")
    
    embeddings = np.load(os.path.join(folder, "embeddings.npy"))
    faiss_index = faiss.read_index(os.path.join(folder, "faiss_index.bin"))
    
    chunks = []
    with open(os.path.join(folder, "chunks_with_embeddings.jsonl")) as f:
        for line in f:
            chunk = json.loads(line)
            if 'embedding' in chunk:
                del chunk['embedding']
            chunks.append(chunk)
    
    print(f"✓ Loaded {len(chunks)} chunks")
    
    return chunks, embeddings, faiss_index

def main():
    print("="*80)
    print("DEBUGGING ULTIMATE_RAG (Two-Stage Extraction)")
    print("="*80)
    
    # Check API key
    if not GOOGLE_API_KEY and not os.getenv("GOOGLE_API_KEY"):
        print("\n⚠️  API key required!")
        api_key = input("Enter Google API key: ").strip()
        if not api_key:
            return
    else:
        api_key = GOOGLE_API_KEY or os.getenv("GOOGLE_API_KEY")
    
    # Load data
    print("\n" + "-"*80)
    print("LOADING DATA")
    print("-"*80)
    
    chunks, embeddings, faiss_index = load_data()
    
    # Load query encoder
    print("\nLoading encoder...")
    query_encoder = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Initialize components
    retriever = VectorRetriever(chunks, embeddings, faiss_index)
    debugger = TwoStageDebugger(MODEL_NAME, api_key)
    
    # Load test questions
    print("\nLoading test questions...")
    with open('expanded_test_questions.json') as f:
        test_questions = json.load(f)
    
    # Test on first 5 questions
    print("\n" + "="*80)
    print("TESTING TWO-STAGE EXTRACTION ON FIRST 5 QUESTIONS")
    print("="*80)
    
    results = []
    
    for question in test_questions[:5]:
        query = question['Question']
        expected = question['Correct_Answer']
        
        # Retrieve
        query_emb = query_encoder.encode([query])[0]
        retrieved_chunks = retriever.retrieve(query_emb, top_k=3)
        
        # Debug
        result = debugger.test_both_stages(query, retrieved_chunks, expected)
        results.append(result)
        
        print()
        time.sleep(2)  # Rate limit
    
    # Summary
    print("\n" + "="*80)
    print("DEBUG SUMMARY")
    print("="*80)
    
    stage1_failures = sum(1 for r in results if not r.get('stage1_success', False))
    stage2_failures = sum(1 for r in results if not r.get('stage2_success', False))
    correct = sum(1 for r in results if r.get('correct', False))
    
    print(f"\nStage 1 (Fact Extraction):")
    print(f"  Success: {len(results) - stage1_failures}/{len(results)}")
    print(f"  Failure: {stage1_failures} (silent failures?)")
    
    print(f"\nStage 2 (Answer Generation):")
    print(f"  Success: {len(results) - stage2_failures}/{len(results)}")
    print(f"  Failure: {stage2_failures}")
    
    print(f"\nCorrect Answers: {correct}/{len(results)}")
    
    # Hypothesis
    print(f"\nHYPOTHESIS:")
    if stage1_failures > 0:
        print(f"  ✗ Stage 1 fails {stage1_failures}/{len(results)} times")
        print(f"  → Two-stage approach has fundamental issue with fact extraction")
        print(f"  → This cascades to Stage 2 failure")
    
    if stage2_failures > 0 and stage1_failures == 0:
        print(f"  ✗ Stage 1 works but Stage 2 fails {stage2_failures}/{len(results)} times")
        print(f"  → Facts not helpful or format not compatible")
        print(f"  → Adding extra step hurts instead of helps")
    
    if correct == 0:
        print(f"  ✓ Explains 0% accuracy in ultimate_rag!")
        print(f"  → Even when both stages work, answers are wrong")
        print(f"  → Two-stage extraction actually breaks the generation")

if __name__ == "__main__":
    main()