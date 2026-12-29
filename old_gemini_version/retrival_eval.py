#!/usr/bin/env python3
"""
STEP 4a: Retrieval Quality Evaluation (No LLM Needed)

This script evaluates just the RETRIEVAL quality:
- Precision@5: Of top 5 chunks, how many have the answer?
- Recall@5: Of all answer chunks, did we find them?
- MRR: Mean Reciprocal Rank (at what position is first correct chunk?)

No LLM API calls needed!
"""

import os
import json
import numpy as np
from typing import List, Dict, Tuple
from tqdm import tqdm

# ============================================================================
# CONFIGURATION
# ============================================================================

EMBEDDINGS_FOLDER = "./embeddings"
CHUNK_SIZE = 512
RESULTS_FILE = "rag_evaluation_results.json"

# Test questions with their source documents
TEST_QUESTIONS_WITH_SOURCES = [
    {
        "Q_ID": 1,
        "Category": "Exact-Term",
        "Question": "What is the maximum age limit for Group I Services as on 01.07.2024?",
        "Correct_Answer": "34 years (35 years for ACCT with B.L. degree)",
        "Source_Documents": ["04_2024_GRP1_ENG_.pdf"],
        "Answer_Keywords": ["34 years", "maximum age"]
    },
    {
        "Q_ID": 2,
        "Category": "Exact-Term",
        "Question": "How many total vacancies are notified for Group I Services (Notification 4/2024)?",
        "Correct_Answer": "90 vacancies across 7 posts",
        "Source_Documents": ["04_2024_GRP1_ENG_.pdf"],
        "Answer_Keywords": ["90", "vacancies"]
    },
    {
        "Q_ID": 3,
        "Category": "Exact-Term",
        "Question": "What is the preliminary exam date for Group I Services?",
        "Correct_Answer": "13.07.2024, 09:30 AM - 12:30 PM",
        "Source_Documents": ["04_2024_GRP1_ENG_.pdf"],
        "Answer_Keywords": ["13.07.2024", "preliminary exam"]
    },
    {
        "Q_ID": 4,
        "Category": "Exact-Term",
        "Question": "What is the passing score for Tamil Eligibility Test in Group I Main exam?",
        "Correct_Answer": "40 marks (minimum qualifying)",
        "Source_Documents": ["04_2024_GRP1_ENG_.pdf"],
        "Answer_Keywords": ["40 marks", "Tamil Eligibility"]
    },
    {
        "Q_ID": 5,
        "Category": "Exact-Term",
        "Question": "How many papers are there in Group I Main examination?",
        "Correct_Answer": "4 papers (Paper I-IV) + Interview",
        "Source_Documents": ["04_2024_GRP1_ENG_.pdf"],
        "Answer_Keywords": ["4 papers", "Main examination"]
    },
    {
        "Q_ID": 6,
        "Category": "Exact-Term",
        "Question": "What is the total marks for Group I Main exam (written + interview)?",
        "Correct_Answer": "850 marks (750 written + 100 interview)",
        "Source_Documents": ["04_2024_GRP1_ENG_.pdf"],
        "Answer_Keywords": ["850", "total marks"]
    },
    {
        "Q_ID": 7,
        "Category": "Exact-Term",
        "Question": "When is the next Group I exam scheduled according to Annual Planner 2026?",
        "Correct_Answer": "Notification: 23.06.2026, Exam commencement: 06.09.2026",
        "Source_Documents": ["Annual planner.pdf"],
        "Answer_Keywords": ["23.06.2026", "06.09.2026"]
    },
    {
        "Q_ID": 8,
        "Category": "Exact-Term",
        "Question": "What is the minimum qualifying score for General Studies in Group I Preliminary exam for SC/ST category?",
        "Correct_Answer": "90 marks",
        "Source_Documents": ["04_2024_GRP1_ENG_.pdf"],
        "Answer_Keywords": ["90", "SC/ST"]
    },
    {
        "Q_ID": 9,
        "Category": "Exact-Term",
        "Question": "How many days of examination for Group IV Services as per Annual Planner?",
        "Correct_Answer": "1 day",
        "Source_Documents": ["Annual planner.pdf"],
        "Answer_Keywords": ["1 day", "Group IV"]
    },
    {
        "Q_ID": 10,
        "Category": "Exact-Term",
        "Question": "What is the height requirement for DSP (Male) in Group I Services?",
        "Correct_Answer": "165 cm with 86 cm chest (normal) + 5 cm expansion",
        "Source_Documents": ["04_2024_GRP1_ENG_.pdf"],
        "Answer_Keywords": ["165 cm", "DSP"]
    },
]

# ============================================================================
# RETRIEVAL EVALUATION FUNCTIONS
# ============================================================================

def load_results():
    """Load RAG evaluation results"""
    if not os.path.exists(RESULTS_FILE):
        print(f"❌ {RESULTS_FILE} not found!")
        return None
    
    with open(RESULTS_FILE) as f:
        return json.load(f)

def is_chunk_relevant(chunk: Dict, question_keywords: List[str]) -> bool:
    """
    Check if a chunk is relevant to the question
    
    A chunk is relevant if it contains keywords from the answer
    """
    chunk_text = chunk['text'].lower()
    
    # Check if any keyword is in the chunk
    for keyword in question_keywords:
        if keyword.lower() in chunk_text:
            return True
    
    return False

def evaluate_retrieval(results: Dict, test_questions: List[Dict]) -> Dict:
    """
    Evaluate retrieval quality across all methods
    
    Metrics:
    - Precision@5: Of top 5 retrieved, how many are relevant?
    - Recall@5: Of all relevant chunks, did we get top 5?
    - MRR: At what position is first relevant chunk?
    """
    
    print("\n" + "="*80)
    print("RETRIEVAL QUALITY EVALUATION")
    print("="*80)
    
    retrieval_metrics = {
        'BM25': {},
        'Vector': {},
        'Hybrid': {}
    }
    
    # For each method
    for method_name in ['BM25', 'Vector', 'Hybrid']:
        print(f"\n{'-'*80}")
        print(f"Evaluating {method_name}")
        print(f"{'-'*80}\n")
        
        method_data = results['methods'][method_name]
        
        precisions = []
        recalls = []
        mrrs = []
        
        for question_data in tqdm(method_data['questions'], desc=f"  {method_name}"):
            q_id = question_data['Q_ID']
            
            # Find corresponding test question
            test_q = next((q for q in test_questions if q['Q_ID'] == q_id), None)
            if not test_q:
                continue
            
            retrieved_chunks = question_data['Retrieved_Chunks']
            answer_keywords = test_q['Answer_Keywords']
            
            # Count relevant chunks
            relevant_count = sum(1 for chunk in retrieved_chunks if is_chunk_relevant(chunk, answer_keywords))
            
            # Precision@5 = relevant chunks / 5
            precision = relevant_count / 5.0
            precisions.append(precision)
            
            # MRR = position of first relevant chunk
            mrr = 0
            for i, chunk in enumerate(retrieved_chunks, 1):
                if is_chunk_relevant(chunk, answer_keywords):
                    mrr = 1.0 / i
                    break
            mrrs.append(mrr)
        
        # Calculate averages
        avg_precision = np.mean(precisions) if precisions else 0
        avg_mrr = np.mean(mrrs) if mrrs else 0
        
        retrieval_metrics[method_name] = {
            'precision_at_5': avg_precision,
            'mrr': avg_mrr,
            'precision_scores': precisions,
            'mrr_scores': mrrs
        }
        
        print(f"\nResults for {method_name}:")
        print(f"  Precision@5: {avg_precision:.3f}")
        print(f"  MRR: {avg_mrr:.3f}")
        print(f"  Questions evaluated: {len(precisions)}")
    
    return retrieval_metrics

def print_detailed_retrieval_analysis(results: Dict, test_questions: List[Dict]):
    """Print detailed retrieval analysis for each question"""
    
    print("\n" + "="*80)
    print("DETAILED RETRIEVAL ANALYSIS - BM25 METHOD")
    print("="*80)
    
    method_data = results['methods']['BM25']
    
    for question_data in method_data['questions'][:5]:  # Show first 5
        q_id = question_data['Q_ID']
        test_q = next((q for q in test_questions if q['Q_ID'] == q_id), None)
        if not test_q:
            continue
        
        print(f"\n{'-'*80}")
        print(f"Q{q_id} [{test_q['Category']}]: {test_q['Question'][:60]}...")
        print(f"{'-'*80}")
        
        retrieved_chunks = question_data['Retrieved_Chunks']
        answer_keywords = test_q['Answer_Keywords']
        
        print(f"\nExpected answer keywords: {answer_keywords}")
        print(f"\nRetrieved chunks:")
        
        for i, chunk in enumerate(retrieved_chunks, 1):
            is_relevant = is_chunk_relevant(chunk, answer_keywords)
            status = "✓ RELEVANT" if is_relevant else "✗ NOT RELEVANT"
            
            print(f"\n  {i}. {chunk['source_file']} (Page {chunk['page']}) {status}")
            print(f"     Score: {chunk['retrieval_score']:.3f}")
            print(f"     Text: {chunk['text'][:100]}...")

def print_method_comparison(retrieval_metrics: Dict):
    """Print comparison of retrieval methods"""
    
    print("\n" + "="*80)
    print("METHOD COMPARISON")
    print("="*80 + "\n")
    
    print(f"{'Method':<15} {'Precision@5':<15} {'MRR':<15}")
    print(f"{'-'*45}")
    
    for method in ['BM25', 'Vector', 'Hybrid']:
        metrics = retrieval_metrics[method]
        precision = metrics['precision_at_5']
        mrr = metrics['mrr']
        print(f"{method:<15} {precision:.3f}          {mrr:.3f}")
    
    # Determine best method
    best_method = max(retrieval_metrics.items(), 
                      key=lambda x: x[1]['precision_at_5'])[0]
    
    print(f"\n✅ Best method for this dataset: {best_method}")
    print(f"   (Highest Precision@5)")

def main():
    print("="*80)
    print("STEP 4a: RETRIEVAL QUALITY EVALUATION")
    print("="*80)
    
    # Load results
    results = load_results()
    if not results:
        print("Could not load results. Run step3_rag_system_fixed.py first.")
        return
    
    # Evaluate retrieval
    retrieval_metrics = evaluate_retrieval(results, TEST_QUESTIONS_WITH_SOURCES)
    
    # Print analysis
    print_detailed_retrieval_analysis(results, TEST_QUESTIONS_WITH_SOURCES)
    print_method_comparison(retrieval_metrics)
    
    # Save metrics
    metrics_output = {
        'BM25': {
            'precision_at_5': retrieval_metrics['BM25']['precision_at_5'],
            'mrr': retrieval_metrics['BM25']['mrr']
        },
        'Vector': {
            'precision_at_5': retrieval_metrics['Vector']['precision_at_5'],
            'mrr': retrieval_metrics['Vector']['mrr']
        },
        'Hybrid': {
            'precision_at_5': retrieval_metrics['Hybrid']['precision_at_5'],
            'mrr': retrieval_metrics['Hybrid']['mrr']
        }
    }
    
    with open("retrieval_metrics.json", "w") as f:
        json.dump(metrics_output, f, indent=2)
    
    print(f"\n✓ Metrics saved to retrieval_metrics.json")
    
    print("\n" + "="*80)
    print("RETRIEVAL EVALUATION COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()