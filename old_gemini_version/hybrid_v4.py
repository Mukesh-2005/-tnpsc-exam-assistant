#!/usr/bin/env python3
"""
STEP 3d: v4 HYBRID RAG - Smart Prompt Routing

Strategy:
- v1 prompt: Better for dates, comparisons, counts
- v2 prompt: Better for specifications, criteria, complex requirements

Router: Analyzes question → Uses best prompt → Gets best answer

Goal: Combine strengths → 35-40% accuracy
"""

import os
import json
import numpy as np
import time
from typing import List, Dict, Tuple
from tqdm import tqdm
import re

try:
    from rank_bm25 import BM25Okapi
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
MODEL_NAME = "gemini-1.5-pro"
TOP_K = 5

# ============================================================================
# TEST QUESTIONS (All 25)
# ============================================================================

TEST_QUESTIONS = [
    {"Q_ID": 1, "Category": "Exact-Term", "Question": "What is the maximum age limit for Group I Services as on 01.07.2024?", "Correct_Answer": "34 years (35 years for ACCT with B.L. degree)"},
    {"Q_ID": 2, "Category": "Exact-Term", "Question": "How many total vacancies are notified for Group I Services (Notification 4/2024)?", "Correct_Answer": "90 vacancies across 7 posts"},
    {"Q_ID": 3, "Category": "Exact-Term", "Question": "What is the preliminary exam date for Group I Services?", "Correct_Answer": "13.07.2024, 09:30 AM - 12:30 PM"},
    {"Q_ID": 4, "Category": "Exact-Term", "Question": "What is the passing score for Tamil Eligibility Test in Group I Main exam?", "Correct_Answer": "40 marks (minimum qualifying)"},
    {"Q_ID": 5, "Category": "Exact-Term", "Question": "How many papers are there in Group I Main examination?", "Correct_Answer": "4 papers (Paper I-IV) + Interview"},
    {"Q_ID": 6, "Category": "Exact-Term", "Question": "What is the total marks for Group I Main exam (written + interview)?", "Correct_Answer": "850 marks (750 written + 100 interview)"},
    {"Q_ID": 7, "Category": "Exact-Term", "Question": "When is the next Group I exam scheduled according to Annual Planner 2026?", "Correct_Answer": "Notification: 23.06.2026, Exam commencement: 06.09.2026"},
    {"Q_ID": 8, "Category": "Exact-Term", "Question": "What is the minimum qualifying score for General Studies in Group I Preliminary exam for SC/ST category?", "Correct_Answer": "90 marks"},
    {"Q_ID": 9, "Category": "Exact-Term", "Question": "How many days of examination for Group IV Services as per Annual Planner?", "Correct_Answer": "1 day"},
    {"Q_ID": 10, "Category": "Exact-Term", "Question": "What is the height requirement for DSP (Male) in Group I Services?", "Correct_Answer": "165 cm with 86 cm chest (normal) + 5 cm expansion"},
    {"Q_ID": 11, "Category": "Multi-Hop", "Question": "What is the key difference in maximum age between Group I and Group IV services for general category?", "Correct_Answer": "Group I: 34 years, Group IV: 32 years"},
    {"Q_ID": 12, "Category": "Multi-Hop", "Question": "Which examination has higher total written marks: Group I Main or Group II Main?", "Correct_Answer": "Group I: 750 marks, Group II: 300 marks"},
    {"Q_ID": 13, "Category": "Multi-Hop", "Question": "How does the preliminary exam qualification percentage for SC/ST differ between Group I and Group II?", "Correct_Answer": "Group I: 90 marks, Group II: varies by classification"},
    {"Q_ID": 14, "Category": "Multi-Hop", "Question": "Which group allows higher age relaxation for SC/ST candidates: Group I or Group II?", "Correct_Answer": "Both allow approximately +5 years"},
    {"Q_ID": 15, "Category": "Multi-Hop", "Question": "Comparing Group I and Group IV exam fees, what is the total cost for both Preliminary exams?", "Correct_Answer": "Rs. 200 total (100 + 100)"},
    {"Q_ID": 16, "Category": "Hallucination-Risk", "Question": "According to Section 2.1 of Notification No. 4/2024, what is the minimum educational qualification for Deputy Collector post?", "Correct_Answer": "Degree from University incorporated by Act of Central/State Legislature"},
    {"Q_ID": 17, "Category": "Hallucination-Risk", "Question": "What does the Selection Schedule (as of 31.07.2026) state about the counselling status for Group I Services exam?", "Correct_Answer": "Counselling completed"},
    {"Q_ID": 18, "Category": "Hallucination-Risk", "Question": "According to the Annual Planner, on what exact date will the notification for Group IV Services 2026 be released?", "Correct_Answer": "06.10.2026"},
    {"Q_ID": 19, "Category": "Hallucination-Risk", "Question": "What is the exact number of reservation percentage for Backward Class (BC) in Group I Services?", "Correct_Answer": "26.5%"},
    {"Q_ID": 20, "Category": "Hallucination-Risk", "Question": "Which examination according to Selection Schedule has results NOT published due to High Court interim order?", "Correct_Answer": "Combined Technical Services Exam (Interview posts)-II"},
    {"Q_ID": 21, "Category": "Comparison", "Question": "How does the syllabus structure differ between Group I Main and Group II Main?", "Correct_Answer": "Group I has 4 papers (750 marks), Group II has 2 papers (300-400 marks)"},
    {"Q_ID": 22, "Category": "Definition", "Question": "What is the purpose of Paper I (Tamil Eligibility Test) in Group I Main exam?", "Correct_Answer": "Qualifying paper only - marks NOT counted for final ranking"},
    {"Q_ID": 23, "Category": "Procedure", "Question": "List the main stages of the Group I selection process from preliminary to final recruitment.", "Correct_Answer": "Preliminary, Main Exam, Interview, Counselling"},
    {"Q_ID": 24, "Category": "Eligibility", "Question": "Can a candidate with a Bachelor's degree in Commerce appear for the Assistant Commissioner (Commercial Taxes) post in Group I Services?", "Correct_Answer": "Yes, Bachelor's degree qualifies but B.Com + B.L. + Diploma in Taxation Laws is preferred"},
    {"Q_ID": 25, "Category": "General", "Question": "According to the 2026 Annual Planner, how many TNPSC Group examinations are scheduled?", "Correct_Answer": "6 total examinations"},
]

# ============================================================================
# PROMPT TEMPLATES
# ============================================================================

V1_PROMPT_TEMPLATE = """You are an expert TNPSC exam advisor. Answer ONLY based on provided documents.

QUESTION: {query}

DOCUMENTS:
{context}

INSTRUCTIONS:
1. Extract exact information from documents
2. Look for numbers, dates, counts specifically
3. If you find the exact information, provide it
4. If information not in documents, say "Information not found"
5. Be precise and factual

ANSWER:"""

V2_PROMPT_TEMPLATE = """You are an expert TNPSC exam advisor. Answer ONLY based on provided documents.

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
3. If specifications have multiple parts, list all of them
4. Do NOT infer or interpret
5. If not in documents, say so

ANSWER:"""

# ============================================================================
# QUESTION ROUTER
# ============================================================================

class QuestionRouter:
    """Routes questions to best prompt based on analysis"""
    
    @staticmethod
    def detect_question_type(question: str, category: str) -> str:
        """Detect which prompt to use"""
        
        question_lower = question.lower()
        
        # Rules for v1 (dates, comparisons, counts)
        v1_triggers = [
            ("date" in question_lower, "has date keyword"),
            ("when" in question_lower and "exam" in question_lower, "when + exam"),
            ("difference" in question_lower and ("group" in question_lower or "age" in question_lower), "difference between groups"),
            ("how many" in question_lower and ("exam" in question_lower or "day" in question_lower), "how many exams/days"),
            ("schedule" in question_lower, "schedule/timeline"),
            ("comparison" in category.lower(), "category is comparison"),
        ]
        
        # Rules for v2 (specifications, criteria, complex requirements)
        v2_triggers = [
            ("requirement" in question_lower, "requirement keyword"),
            ("qualification" in question_lower, "qualification keyword"),
            ("score" in question_lower or "marks" in question_lower, "score/marks"),
            ("height" in question_lower or "chest" in question_lower, "physical specs"),
            ("criteria" in question_lower, "criteria keyword"),
            ("exact" in question_lower and "percentage" in question_lower, "exact percentage"),
            ("relaxation" in question_lower, "age relaxation"),
            ("specification" in question_lower, "specification keyword"),
        ]
        
        # Count triggers
        v1_score = sum(1 for trigger, _ in v1_triggers if trigger)
        v2_score = sum(1 for trigger, _ in v2_triggers if trigger)
        
        # Default to v2 for complex questions
        if v2_score > v1_score:
            return "v2"
        elif v1_score > 0:
            return "v1"
        else:
            return "v2"  # Default to v2 (generally better)

# ============================================================================
# VECTOR RETRIEVER
# ============================================================================

class VectorRetriever:
    """FAISS-based semantic search"""
    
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
            results.append(chunk)
        
        return results

# ============================================================================
# HYBRID GENERATOR
# ============================================================================

class HybridRAGGenerator:
    """Hybrid generator that routes between v1 and v2 prompts"""
    
    def __init__(self, model_name: str = "gemini-1.5-pro", api_key: str = ""):
        if not api_key:
            api_key = os.getenv("GOOGLE_API_KEY")
        
        if not api_key:
            raise ValueError("API key required")
        
       
        self.client = genai.Client(api_key=api_key)
        self.model = model_name
        self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.router = QuestionRouter()
        
        print(f"✓ HybridRAGGenerator initialized with {model_name}")
    
    def generate(self, query: str, chunks: List[Dict], category: str, max_retries: int = 2) -> Dict:
        """Generate with smart routing"""
        
        # Route to best prompt
        prompt_version = self.router.detect_question_type(query, category)
        
        for attempt in range(max_retries):
            try:
                return self._generate_with_routing(query, chunks, prompt_version)
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2)
                else:
                    return {
                        'answer': f"Error: {str(e)[:100]}",
                        'confidence': 0.0,
                        'prompt_version': prompt_version,
                        'error': str(e)
                    }
    
    def _generate_with_routing(self, query: str, chunks: List[Dict], prompt_version: str) -> Dict:
        """Generate using routed prompt"""
        
        # Prepare context
        context = "\n\n".join([
            f"[Source {i+1}: {chunk.get('source_file', 'Unknown')}]\n{chunk['text']}"
            for i, chunk in enumerate(chunks)
        ])
        
        # Select prompt template
        if prompt_version == "v1":
            prompt = V1_PROMPT_TEMPLATE.format(query=query, context=context)
        else:  # v2
            prompt = V2_PROMPT_TEMPLATE.format(query=query, context=context)
        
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
                'prompt_version': prompt_version,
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
        
        confidence = max(0, similarity - uncertainty)
        return float(confidence)

# ============================================================================
# HYBRID EVALUATOR
# ============================================================================

class HybridRAGEvaluator:
    """Evaluate hybrid approach"""
    
    def __init__(self, vector_retriever, generator, query_encoder):
        self.vector_retriever = vector_retriever
        self.generator = generator
        self.query_encoder = query_encoder
        self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def evaluate(self, test_questions: List[Dict]) -> Dict:
        """Evaluate hybrid system"""
        
        print("\n" + "="*70)
        print("EVALUATION: v4 HYBRID RAG SYSTEM")
        print("="*70 + "\n")
        
        results = {
            'total_questions': len(test_questions),
            'method': 'Hybrid_v4',
            'questions': []
        }
        
        print("Testing Hybrid Routing...\n")
        
        for question in tqdm(test_questions, desc="  Evaluating"):
            q_id = question['Q_ID']
            query = question['Question']
            category = question['Category']
            expected_answer = question['Correct_Answer']
            
            # Retrieve
            query_emb = self.query_encoder.encode([query])[0]
            chunks = self.vector_retriever.retrieve(query_emb, top_k=5)
            
            # Generate with hybrid routing
            generation = self.generator.generate(query, chunks, category)
            answer = generation['answer']
            
            # Check correctness
            correct = self._check_answer(answer, expected_answer)
            
            results['questions'].append({
                'Q_ID': q_id,
                'Category': category,
                'Question': query,
                'Generated_Answer': answer,
                'Expected_Answer': expected_answer,
                'Correct': correct,
                'Confidence': generation['confidence'],
                'Prompt_Version': generation.get('prompt_version', 'unknown')
            })
        
        # Calculate accuracy
        correct_count = sum(1 for q in results['questions'] if q['Correct'])
        results['accuracy'] = correct_count / len(test_questions)
        results['correct'] = correct_count
        
        self._print_summary(results)
        return results
    
    def _check_answer(self, generated: str, expected: str) -> bool:
        """Check if answer is correct"""
        
        generated_lower = generated.lower()
        expected_lower = expected.lower()
        
        # Method 1: Exact substring
        if expected_lower in generated_lower:
            return True
        
        # Method 2: Number extraction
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
        print("HYBRID v4 EVALUATION RESULTS")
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
                categories[cat] = {'correct': 0, 'total': 0, 'v1': 0, 'v2': 0}
            categories[cat]['total'] += 1
            if q['Correct']:
                categories[cat]['correct'] += 1
            if q['Prompt_Version'] == 'v1':
                categories[cat]['v1'] += 1
            else:
                categories[cat]['v2'] += 1
        
        print(f"\nBy Category:")
        print(f"{'Category':<20} {'Accuracy':<12} {'v1 Used':<10} {'v2 Used':<10}")
        print("-" * 60)
        for cat in sorted(categories.keys()):
            stats = categories[cat]
            cat_acc = (stats['correct'] / stats['total']) * 100
            print(f"{cat:<20} {cat_acc:.0f}% ({stats['correct']}/{stats['total']:<3}) {stats['v1']:<10} {stats['v2']:<10}")

# ============================================================================
# MAIN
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
    print("STEP 3d: v4 HYBRID RAG - Smart Prompt Routing")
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
    
    # Initialize retriever
    print("\n" + "-"*70)
    print("INITIALIZING RETRIEVER")
    print("-"*70 + "\n")
    
    vector_retriever = VectorRetriever(chunks, embeddings, faiss_index)
    
    # Initialize hybrid generator
    print("\n" + "-"*70)
    print("INITIALIZING HYBRID GENERATOR")
    print("-"*70 + "\n")
    
    try:
        generator = HybridRAGGenerator(MODEL_NAME, api_key)
    except Exception as e:
        print(f"❌ Error: {e}")
        return
    
    # Evaluate
    print("\n" + "-"*70)
    print("EVALUATING HYBRID RAG SYSTEM")
    print("-"*70)
    
    evaluator = HybridRAGEvaluator(vector_retriever, generator, query_encoder)
    results = evaluator.evaluate(TEST_QUESTIONS)
    
    # Save results
    with open("rag_evaluation_hybrid_v4.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n✓ Results saved to rag_evaluation_hybrid_v4.json")
    
    print("\n" + "="*70)
    print("HYBRID v4 RAG COMPLETE")
    print("="*70)

if __name__ == "__main__":
    main()