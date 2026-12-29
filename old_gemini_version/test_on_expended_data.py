#!/usr/bin/env python3
"""
Test v2 (best approach) on Expanded Test Set (50+ questions)

Purpose:
- See if 24% is a true ceiling or artifact of small sample size
- Larger sample gives more statistical confidence
- Detect if certain categories perform better/worse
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
TOP_K = 5

# ============================================================================
# PROMPT TEMPLATE (v2 best approach)
# ============================================================================

V2_PROMPT = """You are an expert TNPSC exam advisor. Answer ONLY based on provided documents.

QUESTION: {query}

DOCUMENTS:
{context}

STEP-BY-STEP REASONING:
1. Which document is most relevant?
2. What specific information answers the question?
3. Are there multiple criteria/requirements?
4. How confident are you?

STRICT RULES:
1. Answer ONLY using facts from documents
2. Include all relevant criteria and specifications
3. Do NOT infer or interpret
4. If not in documents, say so

ANSWER:"""

# ============================================================================
# RETRIEVERS
# ============================================================================

class VectorRetriever:
    """Vector retriever"""
    
    def __init__(self, chunks: List[Dict], embeddings: np.ndarray, faiss_index):
        self.chunks = chunks
        self.embeddings = embeddings
        self.faiss_index = faiss_index
        print(f"✓ VectorRetriever initialized")
    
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
# GENERATOR
# ============================================================================

class V2Generator:
    """v2 Generator (best approach)"""
    
    def __init__(self, model_name: str, api_key: str):
        if not api_key:
            api_key = os.getenv("GOOGLE_API_KEY")
        
       
        self.client = genai.Client(api_key=api_key)
        self.model = model_name
        self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def generate(self, query: str, chunks: List[Dict], max_retries: int = 2) -> Dict:
        """Generate answer"""
        
        for attempt in range(max_retries):
            try:
                return self._generate_internal(query, chunks)
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2)
                else:
                    return {
                        'answer': f"Error: {str(e)[:100]}",
                        'confidence': 0.0,
                        'error': str(e)
                    }
    
    def _generate_internal(self, query: str, chunks: List[Dict]) -> Dict:
        """Generate using v2 prompt"""
        
        context = "\n\n".join([
            f"[{i+1}: {chunk.get('source_file', 'Unknown')}]\n{chunk['text']}"
            for i, chunk in enumerate(chunks)
        ])
        
        prompt = V2_PROMPT.format(query=query, context=context)
        
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=genai.types.GenerateContentConfig(
                    temperature=0.1,
                    top_p=0.9,
                    max_output_tokens=300
                )
            )
            
            answer = response.text
            confidence = self._estimate_confidence(answer, query)
            
            return {
                'answer': answer,
                'confidence': confidence,
                'model': self.model
            }
        except Exception as e:
            raise e
    
    def _estimate_confidence(self, answer: str, query: str) -> float:
        """Estimate confidence"""
        try:
            query_emb = self.semantic_model.encode(query)
            answer_emb = self.semantic_model.encode(answer)
            similarity = util.pytorch_cos_sim(query_emb, answer_emb).item()
        except:
            similarity = 0.5
        
        uncertainty = sum(1 for phrase in ["not found", "unclear", "cannot"] 
                         if phrase in answer.lower()) * 0.1
        
        return max(0, similarity - uncertainty)

# ============================================================================
# EVALUATOR
# ============================================================================

class ExpandedSetEvaluator:
    """Evaluate on expanded test set"""
    
    def __init__(self, vector_retriever, generator, query_encoder):
        self.vector_retriever = vector_retriever
        self.generator = generator
        self.query_encoder = query_encoder
        self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def evaluate(self, test_questions: List[Dict]) -> Dict:
        """Evaluate on expanded set"""
        
        print("\n" + "="*70)
        print(f"EVALUATION: v2 on {len(test_questions)} Questions")
        print("="*70 + "\n")
        
        results = {
            'total_questions': len(test_questions),
            'method': 'v2_expanded',
            'questions': []
        }
        
        print("Testing v2 on expanded set...\n")
        
        for question in tqdm(test_questions, desc="Evaluating"):
            q_id = question['Q_ID']
            query = question['Question']
            category = question['Category']
            expected = question['Correct_Answer']
            
            # Retrieve
            query_emb = self.query_encoder.encode([query])[0]
            chunks = self.vector_retriever.retrieve(query_emb, top_k=5)
            
            # Generate
            generation = self.generator.generate(query, chunks)
            answer = generation['answer']
            
            # Check
            correct = self._check_answer(answer, expected)
            
            results['questions'].append({
                'Q_ID': q_id,
                'Category': category,
                'Question': query,
                'Generated_Answer': answer,
                'Expected_Answer': expected,
                'Correct': correct,
                'Confidence': generation['confidence']
            })
        
        # Calculate metrics
        correct_count = sum(1 for q in results['questions'] if q['Correct'])
        results['accuracy'] = correct_count / len(test_questions)
        results['correct'] = correct_count
        
        self._print_summary(results)
        return results
    
    def _check_answer(self, generated: str, expected: str) -> bool:
        """Check if correct"""
        
        generated_lower = generated.lower()
        expected_lower = expected.lower()
        
        # Method 1: Substring
        if expected_lower in generated_lower:
            return True
        
        # Method 2: Numbers
        import re
        expected_nums = re.findall(r'\d+\.?\d*', expected)
        for num in expected_nums:
            if num in generated:
                return True
        
        # Method 3: Semantic similarity
        try:
            expected_emb = self.semantic_model.encode(expected)
            generated_emb = self.semantic_model.encode(generated)
            similarity = util.pytorch_cos_sim(expected_emb, generated_emb).item()
            if similarity > 0.7:
                return True
        except:
            pass
        
        return False
    
    def _print_summary(self, results: Dict):
        """Print summary"""
        
        print("\n" + "="*70)
        print("EXPANDED SET EVALUATION RESULTS")
        print("="*70)
        
        accuracy = results['accuracy'] * 100
        correct = results['correct']
        total = results['total_questions']
        
        print(f"\nOverall Accuracy: {accuracy:.1f}% ({correct}/{total})")
        
        # By category
        categories = {}
        for q in results['questions']:
            cat = q['Category']
            if cat not in categories:
                categories[cat] = {'correct': 0, 'total': 0}
            categories[cat]['total'] += 1
            if q['Correct']:
                categories[cat]['correct'] += 1
        
        print(f"\nBy Category ({len(categories)} categories):")
        print(f"{'Category':<20} {'Accuracy':<15} {'Count':<10}")
        print("-" * 50)
        
        for cat in sorted(categories.keys()):
            stats = categories[cat]
            acc = (stats['correct'] / stats['total']) * 100
            print(f"{cat:<20} {acc:>6.0f}% ({stats['correct']:>2}/{stats['total']:<2})")
        
        # Check for ceiling
        print(f"\n" + "="*70)
        if accuracy <= 26:
            print("⚠️  STUCK AT ~24% CEILING")
            print("Suggests: LLM generation is the bottleneck, not sample size")
        elif accuracy > 30:
            print("✓ IMPROVEMENT OVER 24%!")
            print("Suggests: Sample size was relevant, not true ceiling")
        else:
            print("~ SIMILAR TO 24% (within noise)")

# ============================================================================
# MAIN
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
    
    print(f"✓ Loaded {len(chunks)} chunks, {embeddings.shape} embeddings")
    
    return chunks, embeddings, faiss_index

def main():
    print("="*70)
    print("TESTING v2 ON EXPANDED TEST SET (50+ questions)")
    print("="*70)
    
    # Check API key
    if not GOOGLE_API_KEY and not os.getenv("GOOGLE_API_KEY"):
        print("\n⚠️  API key required!")
        api_key = input("Enter Google API key: ").strip()
        if not api_key:
            return
    else:
        api_key = GOOGLE_API_KEY or os.getenv("GOOGLE_API_KEY")
    
    # Load data
    print("\n" + "-"*70)
    print("LOADING DATA")
    print("-"*70 + "\n")
    
    chunks, embeddings, faiss_index = load_data()
    
    # Load encoder
    print("\nLoading query encoder...")
    query_encoder = SentenceTransformer('all-MiniLM-L6-v2')
    print("✓ Query encoder loaded")
    
    # Initialize
    print("\n" + "-"*70)
    print("INITIALIZING COMPONENTS")
    print("-"*70 + "\n")
    
    retriever = VectorRetriever(chunks, embeddings, faiss_index)
    generator = V2Generator(MODEL_NAME, api_key)
    
    # Load expanded test questions
    print("\nLoading expanded test questions...")
    with open('expanded_test_questions.json') as f:
        test_questions = json.load(f)
    
    print(f"✓ Loaded {len(test_questions)} test questions")
    
    # Evaluate
    print("\n" + "-"*70)
    print("EVALUATING ON EXPANDED SET")
    print("-"*70)
    
    evaluator = ExpandedSetEvaluator(retriever, generator, query_encoder)
    results = evaluator.evaluate(test_questions)
    
    # Save
    with open("rag_evaluation_v2_expanded.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n✓ Results saved to rag_evaluation_v2_expanded.json")

if __name__ == "__main__":
    main()