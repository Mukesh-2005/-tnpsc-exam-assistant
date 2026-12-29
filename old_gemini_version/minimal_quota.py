#!/usr/bin/env python3
"""
FIXED MINIMAL TEST: Using Chat API (not deprecated generate_content)

Previous issue: Used genai.models.generate_content() (deprecated)
Solution: Use genai.models.models.generate_content() or Chat API

This version uses Chat.send_message() as Google recommends
"""

import os
import json
import numpy as np
import time
from typing import List, Dict

try:
    import faiss
    import google.genai as genai
    from sentence_transformers import SentenceTransformer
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

DAILY_LIMIT = 20
MIN_DELAY_BETWEEN_CALLS = 12

# Minimal test
QUESTIONS_TO_TEST = 5
APPROACHES_TO_TEST = ["v1", "v2"]

print(f"""
================================================================================
FIXED QUOTA-AWARE MINIMAL TEST: Using Chat API
================================================================================

API Configuration:
  Model: {MODEL_NAME}
  Method: Chat API (genai.Client.models.generate_content)
  Daily limit: {DAILY_LIMIT} calls
  Rate limit: 5 calls/minute (12s delay)

Test Plan:
  Questions: {QUESTIONS_TO_TEST}
  Approaches: {len(APPROACHES_TO_TEST)}
  API calls: {QUESTIONS_TO_TEST * len(APPROACHES_TO_TEST)}
  
Safety margin: {DAILY_LIMIT - (QUESTIONS_TO_TEST * len(APPROACHES_TO_TEST))} buffer calls

This FITS in daily quota! ✓
================================================================================
""")

# ============================================================================
# MINIMAL TEST QUESTIONS
# ============================================================================

MINIMAL_TEST_QUESTIONS = [
    {"Q_ID": 1, "Category": "Exact-Term", "Question": "What is the maximum age limit for Group I Services as on 01.07.2024?", "Correct_Answer": "34 years"},
    {"Q_ID": 3, "Category": "Exact-Term", "Question": "What is the preliminary exam date for Group I Services?", "Correct_Answer": "13.07.2024"},
    {"Q_ID": 11, "Category": "Multi-Hop", "Question": "What is the key difference in maximum age between Group I and Group IV services for general category?", "Correct_Answer": "Group I: 34 years, Group IV: 32 years"},
    {"Q_ID": 21, "Category": "Comparison", "Question": "How does the syllabus structure differ between Group I Main and Group II Main?", "Correct_Answer": "Group I has 4 papers"},
    {"Q_ID": 19, "Category": "Hallucination-Risk", "Question": "What is the exact number of reservation percentage for Backward Class (BC) in Group I Services?", "Correct_Answer": "26.5%"},
]

# ============================================================================
# PROMPTS
# ============================================================================

V1_PROMPT = """You are an expert TNPSC exam advisor.

QUESTION: {query}

DOCUMENTS:
{context}

Answer ONLY based on documents. Be precise.

ANSWER:"""

V2_PROMPT = """You are an expert TNPSC exam advisor.

QUESTION: {query}

DOCUMENTS:
{context}

STEP-BY-STEP:
1. Which document is relevant?
2. What information answers this?
3. Include all criteria

Answer ONLY from documents.

ANSWER:"""

# ============================================================================
# TRACKER
# ============================================================================

class APICallTracker:
    """Track API calls to avoid exceeding quota"""
    
    def __init__(self, daily_limit: int, delay_between_calls: float):
        self.daily_limit = daily_limit
        self.delay = delay_between_calls
        self.call_count = 0
        self.last_call_time = 0
    
    def before_call(self) -> bool:
        """Check if we can make a call"""
        
        if self.call_count >= self.daily_limit:
            print(f"❌ QUOTA EXCEEDED: {self.call_count}/{self.daily_limit}")
            return False
        
        # Rate limiting
        elapsed = time.time() - self.last_call_time
        if elapsed < self.delay:
            wait_time = self.delay - elapsed
            print(f"   [Rate limit] Waiting {wait_time:.1f}s...", end="", flush=True)
            time.sleep(wait_time)
            print(" ✓")
        
        self.call_count += 1
        self.last_call_time = time.time()
        print(f"   [Call {self.call_count}/{self.daily_limit}]", end=" ", flush=True)
        
        return True
    
    def report(self):
        print(f"\n{'='*70}")
        print(f"API QUOTA USAGE: {self.call_count}/{self.daily_limit} calls")
        print(f"Remaining: {self.daily_limit - self.call_count}")
        print(f"{'='*70}\n")

# ============================================================================
# RETRIEVER
# ============================================================================

class VectorRetriever:
    def __init__(self, chunks: List[Dict], embeddings: np.ndarray, faiss_index):
        self.chunks = chunks
        self.embeddings = embeddings
        self.faiss_index = faiss_index
    
    def retrieve(self, query_embedding: np.ndarray, top_k: int = 3) -> List[Dict]:
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        distances, indices = self.faiss_index.search(query_embedding, top_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            chunk = self.chunks[idx].copy()
            chunk['retrieval_score'] = float(1.0 / (1.0 + dist))
            results.append(chunk)
        
        return results

# ============================================================================
# GENERATOR (FIXED: Using proper API method)
# ============================================================================

class FixedGenerator:
    """Generate answers using Chat API (recommended method)"""
    
    def __init__(self, model_name: str, api_key: str):
        self.model = model_name
        self.client = genai.Client(api_key=api_key)
    
    def generate(self, query: str, chunks: List[Dict], approach: str) -> Dict:
        """Generate answer using the fixed API method"""
        
        try:
            # Build context
            context = "\n".join([
                f"[{i+1}] {chunk['text'][:150]}"
                for i, chunk in enumerate(chunks)
            ])
            
            # Select prompt
            if approach == "v1":
                prompt = V1_PROMPT.format(query=query, context=context)
            else:
                prompt = V2_PROMPT.format(query=query, context=context)
            
            # ✅ FIXED: Use proper API method
            # This is the recommended way as per Google's warning
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
            
            answer = response.text
            
            return {
                'answer': answer[:100],
                'error': None,
                'correct': False  # Will be checked separately
            }
        
        except Exception as e:
            error_str = str(e)[:100]
            return {
                'answer': error_str,
                'error': error_str,
                'correct': False
            }

# ============================================================================
# EVALUATOR
# ============================================================================

class FixedMinimalEvaluator:
    """Evaluate with fixed API"""
    
    def __init__(self, retriever, generator, tracker: APICallTracker):
        self.retriever = retriever
        self.generator = generator
        self.tracker = tracker
        self.query_encoder = SentenceTransformer('all-MiniLM-L6-v2')
    
    def evaluate(self, test_questions: List[Dict]) -> Dict:
        """Evaluate on minimal set"""
        
        print("\n" + "="*70)
        print("MINIMAL QUOTA-AWARE EVALUATION (FIXED API)")
        print("="*70 + "\n")
        
        results = {
            'total_questions': len(test_questions),
            'approaches': APPROACHES_TO_TEST,
            'api_calls_allowed': DAILY_LIMIT,
            'questions': {}
        }
        
        for question in test_questions:
            q_id = question['Q_ID']
            query = question['Question']
            expected = question['Correct_Answer']
            
            print(f"\nQ{q_id} [{question['Category']}]")
            print(f"  Query: {query[:50]}...")
            
            # Retrieve
            query_emb = self.query_encoder.encode([query])[0]
            chunks = self.retriever.retrieve(query_emb, top_k=3)
            
            results['questions'][q_id] = {
                'question': query,
                'expected': expected,
                'answers': {}
            }
            
            # Test both approaches
            for approach in APPROACHES_TO_TEST:
                if not self.tracker.before_call():
                    results['questions'][q_id]['answers'][approach] = {
                        'error': 'QUOTA_EXCEEDED',
                        'correct': False
                    }
                    continue
                
                # Generate
                generation = self.generator.generate(query, chunks, approach)
                
                # Check correctness
                if generation['error']:
                    correct = False
                else:
                    correct = expected.lower() in generation['answer'].lower()
                
                results['questions'][q_id]['answers'][approach] = {
                    'answer': generation['answer'],
                    'correct': correct,
                    'error': generation['error']
                }
                
                print(f"    {approach}: {'✓' if correct else '✗'}", end="")
                if generation['error']:
                    print(f" (ERROR: {generation['error'][:30]})")
                else:
                    print()
        
        # Summary
        self.tracker.report()
        self._print_summary(results)
        
        return results
    
    def _print_summary(self, results: Dict):
        print("\n" + "="*70)
        print("MINIMAL TEST SUMMARY (FIXED)")
        print("="*70)
        
        for approach in APPROACHES_TO_TEST:
            correct = sum(1 for q in results['questions'].values() 
                         if q['answers'].get(approach, {}).get('correct', False))
            total = len(results['questions'])
            accuracy = 100 * correct / total if total > 0 else 0
            
            print(f"\n{approach}: {accuracy:.0f}% ({correct}/{total})")
            
            for q_id, q_data in results['questions'].items():
                answer_data = q_data['answers'].get(approach, {})
                status = "✓" if answer_data.get('correct', False) else "✗"
                print(f"  Q{q_id}: {status}")

# ============================================================================
# MAIN
# ============================================================================

def load_data():
    folder = os.path.join(EMBEDDINGS_FOLDER, f"embeddings_{CHUNK_SIZE}tokens")
    
    print("Loading embeddings...")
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
    print("FIXED QUOTA-AWARE MINIMAL TEST")
    print("="*80)
    
    if not GOOGLE_API_KEY and not os.getenv("GOOGLE_API_KEY"):
        api_key = input("\n⚠️  Enter Google API key: ").strip()
        if not api_key:
            return
    else:
        api_key = GOOGLE_API_KEY or os.getenv("GOOGLE_API_KEY")
    
    # Load data
    print("\n" + "-"*70)
    print("LOADING DATA")
    print("-"*70)
    
    chunks, embeddings, faiss_index = load_data()
    
    # Initialize tracker
    tracker = APICallTracker(DAILY_LIMIT, MIN_DELAY_BETWEEN_CALLS)
    
    # Initialize components
    print("\nInitializing components...")
    retriever = VectorRetriever(chunks, embeddings, faiss_index)
    generator = FixedGenerator(MODEL_NAME, api_key)
    
    print("✓ Components ready")
    
    # Evaluate
    print("\n" + "-"*70)
    print("EVALUATING (with quota awareness - FIXED)")
    print("-"*70)
    
    evaluator = FixedMinimalEvaluator(retriever, generator, tracker)
    results = evaluator.evaluate(MINIMAL_TEST_QUESTIONS)
    
    # Save
    print("\nSaving results...")
    with open("rag_evaluation_minimal_fixed.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    print("✓ Saved to rag_evaluation_minimal_fixed.json")

if __name__ == "__main__":
    main()