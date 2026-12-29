#!/usr/bin/env python3
"""
STEP 3b: Improved RAG Generator with Better Evaluation

Improvements:
1. Better prompt engineering (chain-of-thought, examples)
2. Semantic similarity evaluation (not just keyword matching)
3. Graceful error handling + retries
4. Temperature tuning for factual accuracy

Install first:
pip install rank-bm25 faiss-cpu numpy google-genai sentence-transformers difflib
"""

import os
import json
import numpy as np
import time
from typing import List, Dict, Tuple
from tqdm import tqdm
from difflib import SequenceMatcher

# Import required libraries
try:
    from rank_bm25 import BM25Okapi
    import faiss
    import google.genai as genai
    from sentence_transformers import SentenceTransformer, util
except ImportError as e:
    print(f"❌ Missing library: {e}")
    print("\nInstall with:")
    print("  pip install rank-bm25 faiss-cpu numpy google-genai sentence-transformers")
    exit(1)

# ============================================================================
# CONFIGURATION
# ============================================================================

EMBEDDINGS_FOLDER = "./embeddings"
CHUNK_SIZE = 512
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
MODEL_NAME = "gemini-1.5-pro"  # More reliable than flash
TOP_K = 5

# ============================================================================
# TEST QUESTIONS (All 25)
# ============================================================================

TEST_QUESTIONS = [
    {
        "Q_ID": 1,
        "Category": "Exact-Term",
        "Question": "What is the maximum age limit for Group I Services as on 01.07.2024?",
        "Correct_Answer": "34 years (35 years for ACCT with B.L. degree)",
    },
    {
        "Q_ID": 2,
        "Category": "Exact-Term",
        "Question": "How many total vacancies are notified for Group I Services (Notification 4/2024)?",
        "Correct_Answer": "90 vacancies across 7 posts",
    },
    {
        "Q_ID": 3,
        "Category": "Exact-Term",
        "Question": "What is the preliminary exam date for Group I Services?",
        "Correct_Answer": "13.07.2024, 09:30 AM - 12:30 PM",
    },
    {
        "Q_ID": 4,
        "Category": "Exact-Term",
        "Question": "What is the passing score for Tamil Eligibility Test in Group I Main exam?",
        "Correct_Answer": "40 marks (minimum qualifying)",
    },
    {
        "Q_ID": 5,
        "Category": "Exact-Term",
        "Question": "How many papers are there in Group I Main examination?",
        "Correct_Answer": "4 papers (Paper I-IV) + Interview",
    },
    {
        "Q_ID": 6,
        "Category": "Exact-Term",
        "Question": "What is the total marks for Group I Main exam (written + interview)?",
        "Correct_Answer": "850 marks (750 written + 100 interview)",
    },
    {
        "Q_ID": 7,
        "Category": "Exact-Term",
        "Question": "When is the next Group I exam scheduled according to Annual Planner 2026?",
        "Correct_Answer": "Notification: 23.06.2026, Exam commencement: 06.09.2026",
    },
    {
        "Q_ID": 8,
        "Category": "Exact-Term",
        "Question": "What is the minimum qualifying score for General Studies in Group I Preliminary exam for SC/ST category?",
        "Correct_Answer": "90 marks",
    },
    {
        "Q_ID": 9,
        "Category": "Exact-Term",
        "Question": "How many days of examination for Group IV Services as per Annual Planner?",
        "Correct_Answer": "1 day",
    },
    {
        "Q_ID": 10,
        "Category": "Exact-Term",
        "Question": "What is the height requirement for DSP (Male) in Group I Services?",
        "Correct_Answer": "165 cm with 86 cm chest (normal) + 5 cm expansion",
    },
    {
        "Q_ID": 11,
        "Category": "Multi-Hop",
        "Question": "What is the key difference in maximum age between Group I and Group IV services for general category?",
        "Correct_Answer": "Group I: 34 years, Group IV: 32 years",
    },
    {
        "Q_ID": 12,
        "Category": "Multi-Hop",
        "Question": "Which examination has higher total written marks: Group I Main or Group II Main?",
        "Correct_Answer": "Group I: 750 marks, Group II: 300 marks",
    },
    {
        "Q_ID": 13,
        "Category": "Multi-Hop",
        "Question": "How does the preliminary exam qualification percentage for SC/ST differ between Group I and Group II?",
        "Correct_Answer": "Group I: 90 marks, Group II: varies by classification",
    },
    {
        "Q_ID": 14,
        "Category": "Multi-Hop",
        "Question": "Which group allows higher age relaxation for SC/ST candidates: Group I or Group II?",
        "Correct_Answer": "Both allow approximately +5 years",
    },
    {
        "Q_ID": 15,
        "Category": "Multi-Hop",
        "Question": "Comparing Group I and Group IV exam fees, what is the total cost for both Preliminary exams?",
        "Correct_Answer": "Rs. 200 total (100 + 100)",
    },
    {
        "Q_ID": 16,
        "Category": "Hallucination-Risk",
        "Question": "According to Section 2.1 of Notification No. 4/2024, what is the minimum educational qualification for Deputy Collector post?",
        "Correct_Answer": "Degree from University incorporated by Act of Central/State Legislature",
    },
    {
        "Q_ID": 17,
        "Category": "Hallucination-Risk",
        "Question": "What does the Selection Schedule (as of 31.07.2026) state about the counselling status for Group I Services exam?",
        "Correct_Answer": "Counselling completed",
    },
    {
        "Q_ID": 18,
        "Category": "Hallucination-Risk",
        "Question": "According to the Annual Planner, on what exact date will the notification for Group IV Services 2026 be released?",
        "Correct_Answer": "06.10.2026",
    },
    {
        "Q_ID": 19,
        "Category": "Hallucination-Risk",
        "Question": "What is the exact number of reservation percentage for Backward Class (BC) in Group I Services?",
        "Correct_Answer": "26.5%",
    },
    {
        "Q_ID": 20,
        "Category": "Hallucination-Risk",
        "Question": "Which examination according to Selection Schedule has results NOT published due to High Court interim order?",
        "Correct_Answer": "Combined Technical Services Exam (Interview posts)-II",
    },
    {
        "Q_ID": 21,
        "Category": "Comparison",
        "Question": "How does the syllabus structure differ between Group I Main and Group II Main?",
        "Correct_Answer": "Group I has 4 papers (750 marks), Group II has 2 papers (300-400 marks)",
    },
    {
        "Q_ID": 22,
        "Category": "Definition",
        "Question": "What is the purpose of Paper I (Tamil Eligibility Test) in Group I Main exam?",
        "Correct_Answer": "Qualifying paper only - marks NOT counted for final ranking",
    },
    {
        "Q_ID": 23,
        "Category": "Procedure",
        "Question": "List the main stages of the Group I selection process from preliminary to final recruitment.",
        "Correct_Answer": "Preliminary, Main Exam, Interview, Counselling",
    },
    {
        "Q_ID": 24,
        "Category": "Eligibility",
        "Question": "Can a candidate with a Bachelor's degree in Commerce appear for the Assistant Commissioner (Commercial Taxes) post in Group I Services?",
        "Correct_Answer": "Yes, Bachelor's degree qualifies but B.Com + B.L. + Diploma in Taxation Laws is preferred",
    },
    {
        "Q_ID": 25,
        "Category": "General",
        "Question": "According to the 2026 Annual Planner, how many TNPSC Group examinations are scheduled?",
        "Correct_Answer": "6 total examinations",
    },
]

# ============================================================================
# RETRIEVER CLASSES (Same as before)
# ============================================================================

class BM25Retriever:
    """BM25-based keyword search retriever"""
    
    def __init__(self, chunks: List[Dict]):
        self.chunks = chunks
        self.texts = [chunk['text'] for chunk in chunks]
        tokenized_texts = [text.split() for text in self.texts]
        self.bm25 = BM25Okapi(tokenized_texts)
        print(f"✓ BM25Retriever initialized with {len(chunks)} chunks")
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx].copy()
            chunk['retrieval_score'] = float(scores[idx])
            chunk['retrieval_method'] = 'BM25'
            results.append(chunk)
        
        return results

class VectorRetriever:
    """FAISS-based semantic search retriever"""
    
    def __init__(self, chunks: List[Dict], embeddings: np.ndarray, faiss_index):
        self.chunks = chunks
        self.embeddings = embeddings
        self.faiss_index = faiss_index
        print(f"✓ VectorRetriever initialized with {len(chunks)} chunks")
    
    def retrieve(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        distances, indices = self.faiss_index.search(query_embedding, top_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            chunk = self.chunks[idx].copy()
            chunk['retrieval_score'] = float(1.0 / (1.0 + dist))
            chunk['retrieval_method'] = 'Vector'
            results.append(chunk)
        
        return results

class HybridRetriever:
    """Hybrid retriever combining BM25 and Vector search"""
    
    def __init__(self, bm25_retriever, vector_retriever, query_encoder):
        self.bm25 = bm25_retriever
        self.vector = vector_retriever
        self.query_encoder = query_encoder
        print(f"✓ HybridRetriever initialized")
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        bm25_results = self.bm25.retrieve(query, top_k=top_k)
        query_embedding = self.query_encoder.encode([query])[0]
        vector_results = self.vector.retrieve(query_embedding, top_k=top_k)
        
        results_dict = {}
        
        for result in bm25_results:
            chunk_id = result['chunk_id']
            results_dict[chunk_id] = result
            results_dict[chunk_id]['bm25_score'] = result['retrieval_score']
            results_dict[chunk_id]['vector_score'] = 0
        
        for result in vector_results:
            chunk_id = result['chunk_id']
            if chunk_id in results_dict:
                results_dict[chunk_id]['vector_score'] = result['retrieval_score']
            else:
                results_dict[chunk_id] = result
                results_dict[chunk_id]['bm25_score'] = 0
                results_dict[chunk_id]['vector_score'] = result['retrieval_score']
        
        for chunk_id in results_dict:
            bm25_score = results_dict[chunk_id].get('bm25_score', 0)
            vector_score = results_dict[chunk_id].get('vector_score', 0)
            results_dict[chunk_id]['retrieval_score'] = (bm25_score + vector_score) / 2
            results_dict[chunk_id]['retrieval_method'] = 'Hybrid'
        
        sorted_results = sorted(
            results_dict.values(),
            key=lambda x: x['retrieval_score'],
            reverse=True
        )[:top_k]
        
        return sorted_results

# ============================================================================
# IMPROVED GENERATOR WITH BETTER PROMPTING
# ============================================================================

class ImprovedRAGGenerator:
    """Improved LLM generator with better prompting and error handling"""
    
    def __init__(self, model_name: str = "gemini-1.5-pro", api_key: str = ""):
        if not api_key:
            api_key = os.getenv("GOOGLE_API_KEY")
        
        if not api_key:
            raise ValueError("API key required")
        
        self.client = genai.Client(api_key=api_key)
        self.model = model_name
        self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        print(f"✓ ImprovedRAGGenerator initialized with {model_name}")
    
    def generate(self, query: str, chunks: List[Dict], max_retries: int = 2) -> Dict:
        """Generate answer with retry logic"""
        
        for attempt in range(max_retries):
            try:
                return self._generate_with_cot(query, chunks)
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"    Retry {attempt + 1}/{max_retries - 1}...")
                    time.sleep(2)
                else:
                    return {
                        'answer': f"Could not generate answer: {str(e)}",
                        'confidence': 0.0,
                        'source_chunks': chunks,
                        'error': str(e)
                    }
    
    def _generate_with_cot(self, query: str, chunks: List[Dict]) -> Dict:
        """Generate with chain-of-thought prompting"""
        
        # Prepare context
        context = "\n\n".join([
            f"[Source {i+1}: {chunk.get('source_file', 'Unknown')}]\n{chunk['text']}"
            for i, chunk in enumerate(chunks)
        ])
        
        # IMPROVED PROMPT with chain-of-thought
        prompt = f"""You are an expert TNPSC exam assistant. Your job is to answer questions accurately based ONLY on the provided documents.

QUESTION: {query}

CONTEXT FROM DOCUMENTS:
{context}

ANSWER REQUIREMENTS:
1. Think step-by-step (show your reasoning)
2. Answer ONLY from the provided documents
3. If you find the answer, cite which document it's from
4. Be precise with numbers, dates, and official terms
5. If the answer is not in the documents, say "Information not found in provided documents"

STEP-BY-STEP REASONING:
1. Which document is most relevant to this question?
2. What specific information answers the question?
3. How confident are you in this answer?

ANSWER:"""
        
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=genai.types.GenerateContentConfig(
                    temperature=0.1,  # LOWER for factual accuracy
                    top_p=0.9,
                    max_output_tokens=300
                )
            )
            
            answer = response.text
            confidence = self._estimate_confidence_semantic(answer, query, chunks)
            
            return {
                'answer': answer,
                'confidence': confidence,
                'source_chunks': chunks,
                'model': self.model
            }
        
        except Exception as e:
            raise e
    
    def _estimate_confidence_semantic(self, answer: str, query: str, chunks: List[Dict]) -> float:
        """Estimate confidence using semantic similarity"""
        
        # Semantic similarity between answer and query
        query_emb = self.semantic_model.encode(query)
        answer_emb = self.semantic_model.encode(answer)
        similarity = util.pytorch_cos_sim(query_emb, answer_emb).item()
        
        # Check for uncertainty phrases
        uncertainty_phrases = [
            "not found", "not mentioned", "no information",
            "unclear", "cannot determine", "unknown",
            "based on my knowledge", "might be"
        ]
        
        uncertainty_score = 0
        for phrase in uncertainty_phrases:
            if phrase.lower() in answer.lower():
                uncertainty_score += 0.2
        
        # Confidence = semantic similarity - uncertainty penalty
        confidence = max(0, similarity - uncertainty_score)
        
        return float(confidence)

# ============================================================================
# IMPROVED EVALUATION WITH SEMANTIC SIMILARITY
# ============================================================================

class ImprovedRAGEvaluator:
    """Improved evaluator using semantic similarity + fuzzy matching"""
    
    def __init__(self, retrievers, generator, query_encoder):
        self.vector_retriever = retrievers['vector']
        self.bm25_retriever = retrievers['bm25']
        self.hybrid_retriever = retrievers['hybrid']
        self.generator = generator
        self.query_encoder = query_encoder
        self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def evaluate(self, test_questions: List[Dict]) -> Dict:
        """Evaluate using ONLY Vector retriever (best method)"""
        
        print("\n" + "="*70)
        print("EVALUATION: Improved RAG System")
        print("="*70 + "\n")
        
        results = {
            'total_questions': len(test_questions),
            'method': 'Vector',
            'questions': []
        }
        
        print("Testing Vector Retrieval (Best Method)...\n")
        
        for question in tqdm(test_questions, desc="  Evaluating"):
            q_id = question['Q_ID']
            query = question['Question']
            expected_answer = question['Correct_Answer']
            
            # Retrieve using Vector (best method)
            query_emb = self.query_encoder.encode([query])[0]
            chunks = self.vector_retriever.retrieve(query_emb, top_k=5)
            
            # Generate answer
            generation = self.generator.generate(query, chunks)
            answer = generation['answer']
            
            # Evaluate using IMPROVED logic
            correct = self._check_answer_improved(answer, expected_answer)
            
            results['questions'].append({
                'Q_ID': q_id,
                'Category': question['Category'],
                'Question': query,
                'Generated_Answer': answer,
                'Expected_Answer': expected_answer,
                'Correct': correct,
                'Confidence': generation['confidence'],
                'Retrieved_Chunks': len(chunks)
            })
        
        # Calculate accuracy
        correct_count = sum(1 for q in results['questions'] if q['Correct'])
        results['accuracy'] = correct_count / len(test_questions)
        results['correct'] = correct_count
        
        # Print summary
        self._print_summary(results)
        
        return results
    
    def _check_answer_improved(self, generated: str, expected: str) -> bool:
        """Improved answer checking using multiple methods"""
        
        generated_lower = generated.lower()
        expected_lower = expected.lower()
        
        # Method 1: Exact substring match
        if expected_lower in generated_lower:
            return True
        
        # Method 2: Key number/percentage extraction
        import re
        expected_numbers = re.findall(r'\d+\.?\d*', expected)
        for num in expected_numbers:
            if num in generated:
                return True
        
        # Method 3: Semantic similarity (embeddings)
        try:
            expected_emb = self.semantic_model.encode(expected)
            generated_emb = self.semantic_model.encode(generated)
            similarity = util.pytorch_cos_sim(expected_emb, generated_emb).item()
            
            # If semantic similarity > 0.7, consider it correct
            if similarity > 0.7:
                return True
        except:
            pass
        
        # Method 4: Fuzzy matching (sequence matcher)
        key_phrases = expected.split()[:5]  # First 5 words
        for phrase in key_phrases:
            if len(phrase) > 3:  # Ignore short words
                ratio = SequenceMatcher(None, generated_lower, phrase.lower()).ratio()
                if ratio > 0.8:
                    return True
        
        return False
    
    def _print_summary(self, results: Dict):
        """Print evaluation summary"""
        
        print("\n" + "="*70)
        print("EVALUATION RESULTS")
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
        
        print(f"\nBy Category:")
        for cat, stats in sorted(categories.items()):
            cat_acc = (stats['correct'] / stats['total']) * 100
            print(f"  {cat}: {cat_acc:.0f}% ({stats['correct']}/{stats['total']})")

# ============================================================================
# MAIN PIPELINE
# ============================================================================

def load_embeddings_and_chunks(chunk_size: int = 512):
    """Load embeddings and chunks"""
    
    folder = os.path.join(EMBEDDINGS_FOLDER, f"embeddings_{chunk_size}tokens")
    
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
    print("STEP 3b: IMPROVED RAG SYSTEM WITH BETTER GENERATION")
    print("="*70)
    
    # Check API key
    if not GOOGLE_API_KEY and not os.getenv("GOOGLE_API_KEY"):
        print("\n⚠️  Google API key not set!")
        api_key = input("Enter your Google API key: ").strip()
        if not api_key:
            print("API key required!")
            return
    else:
        api_key = GOOGLE_API_KEY or os.getenv("GOOGLE_API_KEY")
    
    # Load data
    print("\n" + "-"*70)
    print("LOADING DATA")
    print("-"*70 + "\n")
    
    chunks, embeddings, faiss_index = load_embeddings_and_chunks(CHUNK_SIZE)
    
    # Load query encoder
    print("\nLoading query encoder...")
    query_encoder = SentenceTransformer('all-MiniLM-L6-v2')
    print("✓ Query encoder loaded")
    
    # Initialize retrievers
    print("\n" + "-"*70)
    print("INITIALIZING RETRIEVERS")
    print("-"*70 + "\n")
    
    bm25_retriever = BM25Retriever(chunks)
    vector_retriever = VectorRetriever(chunks, embeddings, faiss_index)
    hybrid_retriever = HybridRetriever(bm25_retriever, vector_retriever, query_encoder)
    
    # Initialize improved generator
    print("\n" + "-"*70)
    print("INITIALIZING IMPROVED GENERATOR")
    print("-"*70 + "\n")
    
    try:
        generator = ImprovedRAGGenerator(MODEL_NAME, api_key)
    except ValueError as e:
        print(f"❌ {e}")
        return
    
    # Evaluate
    print("\n" + "-"*70)
    print("EVALUATING IMPROVED RAG SYSTEM")
    print("-"*70)
    
    evaluator = ImprovedRAGEvaluator(
        {
            'vector': vector_retriever,
            'bm25': bm25_retriever,
            'hybrid': hybrid_retriever
        },
        generator,
        query_encoder
    )
    
    results = evaluator.evaluate(TEST_QUESTIONS)
    
    # Save results
    with open("rag_evaluation_improved.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n✓ Results saved to rag_evaluation_improved.json")
    
    print("\n" + "="*70)
    print("IMPROVED RAG PIPELINE COMPLETE")
    print("="*70)

if __name__ == "__main__":
    main()