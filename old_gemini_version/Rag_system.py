#!/usr/bin/env python3
"""
STEP 3: Complete RAG System for TNPSC (FIXED VERSION)

Updated to use google.genai (new package) instead of deprecated google.generativeai

Install first:
pip install rank-bm25 faiss-cpu numpy google-genai

"""

import os
import json
import numpy as np
import time
from typing import List, Dict, Tuple
from tqdm import tqdm

# Import required libraries
try:
    from rank_bm25 import BM25Okapi
    import faiss
    import google.genai as genai 
except ImportError as e:
    print(f"❌ Missing library: {e}")
    print("\nInstall with:")
    print("  pip install rank-bm25 faiss-cpu numpy google-genai")
    exit(1)

# ============================================================================
# CONFIGURATION
# ============================================================================

EMBEDDINGS_FOLDER = "./embeddings"
CHUNK_SIZE = 512  # Use 512-token chunks (best balance)
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")  # Set your API key here
MODEL_NAME = "gemini-3.7-flash"  # New model name (or use "gemini-1.5-pro")
TOP_K = 5  # Retrieve top-5 chunks

# Test questions (from Step 0)
TEST_QUESTIONS = [
    {
        "Q_ID": 1,
        "Category": "Exact-Term",
        "Question": "What is the maximum age limit for Group I Services as on 01.07.2024?",
        "Correct_Answer": "34 years (35 years for ACCT with B.L. degree)",
        "Expected_Retrieval_Method": "BM25"
    },
    {
        "Q_ID": 2,
        "Category": "Exact-Term",
        "Question": "How many total vacancies are notified for Group I Services (Notification 4/2024)?",
        "Correct_Answer": "90 vacancies across 7 posts",
        "Expected_Retrieval_Method": "BM25"
    },
    {
        "Q_ID": 3,
        "Category": "Exact-Term",
        "Question": "What is the preliminary exam date for Group I Services?",
        "Correct_Answer": "13.07.2024, 09:30 AM - 12:30 PM",
        "Expected_Retrieval_Method": "BM25"
    },
    {
        "Q_ID": 4,
        "Category": "Exact-Term",
        "Question": "What is the passing score for Tamil Eligibility Test in Group I Main exam?",
        "Correct_Answer": "40 marks (minimum qualifying)",
        "Expected_Retrieval_Method": "BM25"
    },
    {
        "Q_ID": 5,
        "Category": "Exact-Term",
        "Question": "How many papers are there in Group I Main examination?",
        "Correct_Answer": "4 papers (Paper I-IV) + Interview",
        "Expected_Retrieval_Method": "BM25"
    },
    {
        "Q_ID": 6,
        "Category": "Exact-Term",
        "Question": "What is the total marks for Group I Main exam (written + interview)?",
        "Correct_Answer": "850 marks (750 written + 100 interview)",
        "Expected_Retrieval_Method": "BM25"
    },
    {
        "Q_ID": 7,
        "Category": "Exact-Term",
        "Question": "When is the next Group I exam scheduled according to Annual Planner 2026?",
        "Correct_Answer": "Notification: 23.06.2026, Exam commencement: 06.09.2026",
        "Expected_Retrieval_Method": "BM25"
    },
    {
        "Q_ID": 8,
        "Category": "Exact-Term",
        "Question": "What is the minimum qualifying score for General Studies in Group I Preliminary exam for SC/ST category?",
        "Correct_Answer": "90 marks",
        "Expected_Retrieval_Method": "BM25"
    },
    {
        "Q_ID": 9,
        "Category": "Exact-Term",
        "Question": "How many days of examination for Group IV Services as per Annual Planner?",
        "Correct_Answer": "1 day",
        "Expected_Retrieval_Method": "BM25"
    },
    {
        "Q_ID": 10,
        "Category": "Exact-Term",
        "Question": "What is the height requirement for DSP (Male) in Group I Services?",
        "Correct_Answer": "165 cm with 86 cm chest (normal) + 5 cm expansion",
        "Expected_Retrieval_Method": "BM25"
    },
    {
        "Q_ID": 11,
        "Category": "Multi-Hop",
        "Question": "What is the key difference in maximum age between Group I and Group IV services for general category?",
        "Correct_Answer": "Group I: 34 years, Group IV: 32 years",
        "Expected_Retrieval_Method": "Hybrid"
    },
    {
        "Q_ID": 12,
        "Category": "Multi-Hop",
        "Question": "Which examination has higher total written marks: Group I Main or Group II Main?",
        "Correct_Answer": "Group I: 750 marks, Group II: 300 marks",
        "Expected_Retrieval_Method": "Hybrid"
    },
    {
        "Q_ID": 13,
        "Category": "Multi-Hop",
        "Question": "How does the preliminary exam qualification percentage for SC/ST differ between Group I and Group II?",
        "Correct_Answer": "Group I: 90 marks, Group II: varies by classification",
        "Expected_Retrieval_Method": "Hybrid"
    },
    {
        "Q_ID": 14,
        "Category": "Multi-Hop",
        "Question": "Which group allows higher age relaxation for SC/ST candidates: Group I or Group II?",
        "Correct_Answer": "Both allow approximately +5 years",
        "Expected_Retrieval_Method": "Hybrid"
    },
    {
        "Q_ID": 15,
        "Category": "Multi-Hop",
        "Question": "Comparing Group I and Group IV exam fees, what is the total cost for both Preliminary exams?",
        "Correct_Answer": "Rs. 200 total (100 + 100)",
        "Expected_Retrieval_Method": "Hybrid"
    },
    {
        "Q_ID": 16,
        "Category": "Hallucination-Risk",
        "Question": "According to Section 2.1 of Notification No. 4/2024, what is the minimum educational qualification for Deputy Collector post?",
        "Correct_Answer": "Degree from University incorporated by Act of Central/State Legislature",
        "Expected_Retrieval_Method": "Exact Location Match"
    },
    {
        "Q_ID": 17,
        "Category": "Hallucination-Risk",
        "Question": "What does the Selection Schedule (as of 31.07.2026) state about the counselling status for Group I Services exam?",
        "Correct_Answer": "Counselling completed",
        "Expected_Retrieval_Method": "Exact Match"
    },
    {
        "Q_ID": 18,
        "Category": "Hallucination-Risk",
        "Question": "According to the Annual Planner, on what exact date will the notification for Group IV Services 2026 be released?",
        "Correct_Answer": "06.10.2026",
        "Expected_Retrieval_Method": "Date Extraction"
    },
    {
        "Q_ID": 19,
        "Category": "Hallucination-Risk",
        "Question": "What is the exact number of reservation percentage for Backward Class (BC) in Group I Services?",
        "Correct_Answer": "26.5%",
        "Expected_Retrieval_Method": "Exact Match"
    },
    {
        "Q_ID": 20,
        "Category": "Hallucination-Risk",
        "Question": "Which examination according to Selection Schedule has results NOT published due to High Court interim order?",
        "Correct_Answer": "Combined Technical Services Exam (Interview posts)-II",
        "Expected_Retrieval_Method": "Exact Match"
    },
    {
        "Q_ID": 21,
        "Category": "Comparison",
        "Question": "How does the syllabus structure differ between Group I Main and Group II Main?",
        "Correct_Answer": "Group I has 4 papers (750 marks), Group II has 2 papers (300-400 marks)",
        "Expected_Retrieval_Method": "Vector Search"
    },
    {
        "Q_ID": 22,
        "Category": "Definition",
        "Question": "What is the purpose of Paper I (Tamil Eligibility Test) in Group I Main exam?",
        "Correct_Answer": "Qualifying paper only - marks NOT counted for final ranking",
        "Expected_Retrieval_Method": "Vector Search"
    },
    {
        "Q_ID": 23,
        "Category": "Procedure",
        "Question": "List the main stages of the Group I selection process from preliminary to final recruitment.",
        "Correct_Answer": "Preliminary, Main Exam, Interview, Counselling",
        "Expected_Retrieval_Method": "Hybrid"
    },
    {
        "Q_ID": 24,
        "Category": "Eligibility",
        "Question": "Can a candidate with a Bachelor's degree in Commerce appear for the Assistant Commissioner (Commercial Taxes) post in Group I Services?",
        "Correct_Answer": "Yes, Bachelor's degree qualifies but B.Com + B.L. + Diploma in Taxation Laws is preferred",
        "Expected_Retrieval_Method": "Vector Search"
    },
    {
        "Q_ID": 25,
        "Category": "General",
        "Question": "According to the 2026 Annual Planner, how many TNPSC Group examinations are scheduled?",
        "Correct_Answer": "6 total examinations",
        "Expected_Retrieval_Method": "BM25"
    },
]

# ============================================================================
# RETRIEVER CLASSES
# ============================================================================

class BM25Retriever:
    """BM25-based keyword search retriever"""
    
    def __init__(self, chunks: List[Dict]):
        """Initialize BM25 retriever with chunks"""
        self.chunks = chunks
        self.texts = [chunk['text'] for chunk in chunks]
        
        # Tokenize (simple split on whitespace)
        tokenized_texts = [text.split() for text in self.texts]
        self.bm25 = BM25Okapi(tokenized_texts)
        
        print(f"✓ BM25Retriever initialized with {len(chunks)} chunks")
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """Retrieve top-k chunks using BM25"""
        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        # Return chunks with scores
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
        """Initialize Vector retriever with embeddings and FAISS index"""
        self.chunks = chunks
        self.embeddings = embeddings
        self.faiss_index = faiss_index
        
        print(f"✓ VectorRetriever initialized with {len(chunks)} chunks")
    
    def retrieve(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        """Retrieve top-k chunks using FAISS"""
        
        # Search FAISS index
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        distances, indices = self.faiss_index.search(query_embedding, top_k)
        
        # Return chunks with scores (lower distance = better match)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            chunk = self.chunks[idx].copy()
            chunk['retrieval_score'] = float(1.0 / (1.0 + dist))  # Convert distance to similarity
            chunk['retrieval_method'] = 'Vector'
            results.append(chunk)
        
        return results

class HybridRetriever:
    """Hybrid retriever combining BM25 and Vector search"""
    
    def __init__(self, bm25_retriever, vector_retriever, query_encoder):
        """Initialize Hybrid retriever"""
        self.bm25 = bm25_retriever
        self.vector = vector_retriever
        self.query_encoder = query_encoder
        
        print(f"✓ HybridRetriever initialized")
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """Retrieve using both methods and rerank"""
        
        # BM25 retrieval
        bm25_results = self.bm25.retrieve(query, top_k=top_k)
        
        # Vector retrieval (encode query first)
        query_embedding = self.query_encoder.encode([query])[0]
        vector_results = self.vector.retrieve(query_embedding, top_k=top_k)
        
        # Combine and deduplicate
        results_dict = {}
        
        # Add BM25 results
        for result in bm25_results:
            chunk_id = result['chunk_id']
            results_dict[chunk_id] = result
            results_dict[chunk_id]['bm25_score'] = result['retrieval_score']
            results_dict[chunk_id]['vector_score'] = 0
        
        # Add/update Vector results
        for result in vector_results:
            chunk_id = result['chunk_id']
            if chunk_id in results_dict:
                results_dict[chunk_id]['vector_score'] = result['retrieval_score']
            else:
                results_dict[chunk_id] = result
                results_dict[chunk_id]['bm25_score'] = 0
                results_dict[chunk_id]['vector_score'] = result['retrieval_score']
        
        # Rerank by combined score (average)
        for chunk_id in results_dict:
            bm25_score = results_dict[chunk_id].get('bm25_score', 0)
            vector_score = results_dict[chunk_id].get('vector_score', 0)
            results_dict[chunk_id]['retrieval_score'] = (bm25_score + vector_score) / 2
            results_dict[chunk_id]['retrieval_method'] = 'Hybrid'
        
        # Sort by combined score
        sorted_results = sorted(
            results_dict.values(),
            key=lambda x: x['retrieval_score'],
            reverse=True
        )[:top_k]
        
        return sorted_results

# ============================================================================
# GENERATOR
# ============================================================================

class RAGGenerator:
    """LLM-based answer generator"""
    
    def __init__(self, model_name: str = "gemini-2.0-flash", api_key: str = ""):
        """Initialize LLM generator"""
        
        if not api_key:
            api_key = os.getenv("GOOGLE_API_KEY")
        
        if not api_key:
            print("❌ Google API key not found!")
            print("Set it with: export GOOGLE_API_KEY='your_key_here'")
            print("Or pass it directly: RAGGenerator(api_key='your_key')")
            raise ValueError("API key required")
      
        self.client = genai.Client(api_key=api_key)
        self.model = model_name
        
        print(f"✓ RAGGenerator initialized with {model_name}")
    
    def generate(self, query: str, chunks: List[Dict]) -> Dict:
        """Generate answer based on query and retrieved chunks"""
        
        # Prepare context
        context = "\n\n".join([
            f"[Source: {chunk.get('source_file', 'Unknown')}, "
            f"Page: {chunk.get('page', 'N/A')}]\n{chunk['text']}"
            for chunk in chunks
        ])
        
        # Create prompt
        prompt = f"""You are a TNPSC exam assistant. Answer the following question based ONLY on the provided documents.

QUESTION: {query}

CONTEXT FROM DOCUMENTS:
{context}

INSTRUCTIONS:
1. Answer the question directly and concisely
2. If you find the answer in the context, cite which document it came from
3. If the answer is not in the context, say "Information not found in provided documents"
4. Be precise with numbers, dates, and official names

ANSWER:"""
        
        try:
            # Call Gemini API using the new google.genai package
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=genai.types.GenerateContentConfig(
                    temperature=0.3,  # Low temperature for factual answers
                    top_p=0.9,
                    max_output_tokens=500
                )
            )
            
            answer = response.text
            
            # Try to extract confidence (simple heuristic)
            confidence = self._estimate_confidence(answer)
            
            return {
                'answer': answer,
                'confidence': confidence,
                'source_chunks': chunks,
                'model': self.model
            }
        
        except Exception as e:
            return {
                'answer': f"Error generating answer: {str(e)}",
                'confidence': 0.0,
                'source_chunks': chunks,
                'error': str(e)
            }
    
    def _estimate_confidence(self, answer: str) -> float:
        """Estimate confidence based on answer patterns"""
        
        # Low confidence indicators
        if any(phrase in answer.lower() for phrase in [
            "not found", "not mentioned", "no information",
            "unclear", "cannot determine", "unknown"
        ]):
            return 0.3
        
        # High confidence indicators
        if any(phrase in answer.lower() for phrase in [
            "according to", "the document", "clearly states",
            "specified", "mentioned", "provided"
        ]):
            return 0.8
        
        # Default medium confidence
        return 0.6

# ============================================================================
# EVALUATION HARNESS
# ============================================================================

class RAGEvaluator:
    """Evaluate RAG system on test questions"""
    
    def __init__(self, bm25_retriever, vector_retriever, hybrid_retriever, 
                 query_encoder, generator):
        """Initialize evaluator with all components"""
        self.bm25 = bm25_retriever
        self.vector = vector_retriever
        self.hybrid = hybrid_retriever
        self.query_encoder = query_encoder
        self.generator = generator
    
    def evaluate(self, test_questions: List[Dict], methods: List[str] = None) -> Dict:
        """Evaluate RAG system on test questions"""
        
        if methods is None:
            methods = ['BM25', 'Vector', 'Hybrid']
        
        results = {
            'total_questions': len(test_questions),
            'methods': {},
            'by_category': {}
        }
        
        print("\n" + "="*70)
        print("EVALUATION: Testing RAG System")
        print("="*70 + "\n")
        
        for method in methods:
            results['methods'][method] = self._evaluate_method(
                test_questions, method
            )
        
        # Print summary
        self._print_summary(results)
        
        return results
    
    def _evaluate_method(self, test_questions: List[Dict], method: str) -> Dict:
        """Evaluate a single retrieval method"""
        
        print(f"Testing {method}...")
        
        method_results = {
            'total': len(test_questions),
            'correct': 0,
            'questions': []
        }
        
        for question in tqdm(test_questions, desc=f"  {method}", leave=False):
            q_id = question['Q_ID']
            query = question['Question']
            expected_answer = question['Correct_Answer']
            
            # Retrieve chunks
            if method == 'BM25':
                chunks = self.bm25.retrieve(query, top_k=5)
            elif method == 'Vector':
                query_emb = self.query_encoder.encode([query])[0]
                chunks = self.vector.retrieve(query_emb, top_k=5)
            elif method == 'Hybrid':
                chunks = self.hybrid.retrieve(query, top_k=5)
            
            # Generate answer
            generation = self.generator.generate(query, chunks)
            answer = generation['answer']
            
            # Evaluate (simple keyword matching)
            correct = self._check_answer(answer, expected_answer)
            
            method_results['questions'].append({
                'Q_ID': q_id,
                'Category': question['Category'],
                'Question': query,
                'Generated_Answer': answer,
                'Expected_Answer': expected_answer,
                'Correct': correct,
                'Confidence': generation['confidence'],
                'Retrieved_Chunks':chunks,
                'Retrieved_Count': len(chunks)
            })
            
            if correct:
                method_results['correct'] += 1
        
        method_results['accuracy'] = method_results['correct'] / method_results['total']
        
        return method_results
    
    def _check_answer(self, generated: str, expected: str) -> bool:
        """Simple answer checking (keyword matching)"""
        
        # Extract key numbers/phrases from expected
        key_phrases = expected.split()[:3]  # First 3 words
        
        # Check if any key phrase is in generated answer
        return any(phrase.lower() in generated.lower() for phrase in key_phrases)
    
    def _print_summary(self, results: Dict):
        """Print evaluation summary"""
        
        print("\n" + "="*70)
        print("EVALUATION RESULTS")
        print("="*70)
        
        for method, method_results in results['methods'].items():
            accuracy = method_results['accuracy'] * 100
            correct = method_results['correct']
            total = method_results['total']
            
            print(f"\n{method}:")
            print(f"  Accuracy: {accuracy:.1f}% ({correct}/{total})")
            
            # Show per-category breakdown
            categories = {}
            for q in method_results['questions']:
                cat = q['Category']
                if cat not in categories:
                    categories[cat] = {'correct': 0, 'total': 0}
                categories[cat]['total'] += 1
                if q['Correct']:
                    categories[cat]['correct'] += 1
            
            for cat, stats in sorted(categories.items()):
                cat_acc = (stats['correct'] / stats['total']) * 100
                print(f"    {cat}: {cat_acc:.0f}% ({stats['correct']}/{stats['total']})")

# ============================================================================
# MAIN RAG PIPELINE
# ============================================================================

def load_embeddings_and_chunks(chunk_size: int = 512):
    """Load embeddings, chunks, and FAISS index"""
    
    folder = os.path.join(EMBEDDINGS_FOLDER, f"embeddings_{chunk_size}tokens")
    
    print(f"Loading embeddings from {folder}...")
    
    # Load embeddings
    embeddings = np.load(os.path.join(folder, "embeddings.npy"))
    
    # Load FAISS index
    faiss_index = faiss.read_index(os.path.join(folder, "faiss_index.bin"))
    
    # Load chunks
    chunks = []
    with open(os.path.join(folder, "chunks_with_embeddings.jsonl")) as f:
        for line in f:
            chunk = json.loads(line)
            # Remove embedding from chunk (just keep text + metadata)
            if 'embedding' in chunk:
                del chunk['embedding']
            chunks.append(chunk)
    
    print(f"✓ Loaded {len(chunks)} chunks, {embeddings.shape} embeddings")
    
    return chunks, embeddings, faiss_index

def main():
    print("="*70)
    print("STEP 3: RAG SYSTEM - COMPLETE PIPELINE (FIXED)")
    print("="*70)
    
    # Check API key
    if not GOOGLE_API_KEY and not os.getenv("GOOGLE_API_KEY"):
        print("\n⚠️  WARNING: Google API key not set!")
        print("Set it with: export GOOGLE_API_KEY='your_key'")
        print("\nYou can still test retrieval without the API key.")
        api_key = input("\nEnter your Google API key (or press Enter to skip LLM testing): ").strip()
        if not api_key:
            print("Proceeding without LLM generation...")
    else:
        api_key = GOOGLE_API_KEY or os.getenv("GOOGLE_API_KEY")
    
    # Load data
    print("\n" + "-"*70)
    print("LOADING DATA")
    print("-"*70)
    
    chunks, embeddings, faiss_index = load_embeddings_and_chunks(CHUNK_SIZE)
    
    # Load query encoder (for vector retrieval)
    print("\nLoading query encoder...")
    from sentence_transformers import SentenceTransformer
    query_encoder = SentenceTransformer('all-MiniLM-L6-v2')
    print("✓ Query encoder loaded")
    
    # Initialize retrievers
    print("\n" + "-"*70)
    print("INITIALIZING RETRIEVERS")
    print("-"*70 + "\n")
    
    bm25_retriever = BM25Retriever(chunks)
    vector_retriever = VectorRetriever(chunks, embeddings, faiss_index)
    hybrid_retriever = HybridRetriever(bm25_retriever, vector_retriever, query_encoder)
    
    # Initialize generator
    print("\n" + "-"*70)
    print("INITIALIZING GENERATOR")
    print("-"*70 + "\n")
    
    try:
        generator = RAGGenerator(MODEL_NAME, api_key)
    except ValueError as e:
        print(f"⚠️  {e}")
        print("Skipping LLM testing. Retrieval-only evaluation will proceed.")
        generator = None
    
    # Evaluate
    if generator:
        print("\n" + "-"*70)
        print("EVALUATING RAG SYSTEM")
        print("-"*70)
        
        evaluator = RAGEvaluator(
            bm25_retriever,
            vector_retriever,
            hybrid_retriever,
            query_encoder,
            generator
        )
        
        results = evaluator.evaluate(TEST_QUESTIONS, methods=['BM25', 'Vector', 'Hybrid'])
        
        # Save results
        with open("rag_evaluation_results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\n✓ Results saved to rag_evaluation_results.json")
    
    else:
        print("\n⚠️  Skipping full evaluation without API key")
        print("\nTesting retrieval only...")
        
        sample_query = TEST_QUESTIONS[0]['Question']
        print(f"\nSample query: {sample_query}")
        
        print("\nBM25 Results:")
        bm25_results = bm25_retriever.retrieve(sample_query, top_k=3)
        for i, chunk in enumerate(bm25_results, 1):
            print(f"  {i}. {chunk['source_file']} (score: {chunk['retrieval_score']:.3f})")
    
    print("\n" + "="*70)
    print("RAG PIPELINE COMPLETE")
    print("="*70)

if __name__ == "__main__":
    main()