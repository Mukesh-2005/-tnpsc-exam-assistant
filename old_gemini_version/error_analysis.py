#!/usr/bin/env python3
"""
STEP 4: Detailed Error Analysis

This script:
1. Shows actual generated answers vs expected
2. Shows retrieved chunks for each question
3. Diagnoses why each answer failed
4. Categorizes failures (retrieval? generation? evaluation?)

Run after step3_rag_system.py to analyze errors in detail
"""

import json
import os
from typing import Dict, List

# Load evaluation results
RESULTS_FILE = "rag_evaluation_improved.json"

def load_results():
    """Load evaluation results from JSON"""
    if not os.path.exists(RESULTS_FILE):
        print(f"❌ {RESULTS_FILE} not found!")
        print("Run step3_rag_system.py first")
        return None
    
    with open(RESULTS_FILE) as f:
        return json.load(f)

def check_retrieval_quality(chunks: List[Dict], expected_answer: str) -> bool:
    """
    Check if retrieved chunks actually contain the answer
    
    Returns True if chunks are relevant, False otherwise
    """
    combined_text = "\n".join([chunk['text'] for chunk in chunks])
    
    # Check if key words from expected answer are in chunks
    key_words = expected_answer.lower().split()[:5]  # First 5 words
    
    for word in key_words:
        if word.lower() in combined_text.lower():
            return True
    
    return False

def diagnose_failure(question: Dict, expected: str, generated: str, chunks: List[Dict]) -> Dict:
    """Diagnose why an answer failed"""
    
    diagnosis = {
        'question_id': question['Q_ID'],
        'category': question['Category'],
        'failure_type': 'UNKNOWN',
        'reason': ''
    }
    
    # Check 1: Did we retrieve relevant chunks?
    chunks_relevant = check_retrieval_quality(chunks, expected)
    
    if not chunks_relevant:
        diagnosis['failure_type'] = 'RETRIEVAL_FAILURE'
        diagnosis['reason'] = "Retrieved chunks don't contain answer keywords"
        return diagnosis
    
    # Check 2: Is the answer in the generated text?
    key_phrases = expected.lower().split()[:3]
    answer_found = any(phrase.lower() in generated.lower() for phrase in key_phrases)
    
    if not answer_found:
        diagnosis['failure_type'] = 'GENERATION_FAILURE'
        diagnosis['reason'] = "LLM didn't include expected keywords in answer"
        return diagnosis
    
    # Check 3: Did we evaluate too strictly?
    diagnosis['failure_type'] = 'EVALUATION_ISSUE'
    diagnosis['reason'] = "Answer likely correct but evaluation logic missed it"
    return diagnosis

def print_detailed_analysis(results: Dict):
    """Print detailed analysis of each failure"""
    
    print("\n" + "="*80)
    print("STEP 4: DETAILED ERROR ANALYSIS")
    print("="*80)
    
    # Analyze BM25 method
    bm25_results = results['methods']['BM25']
    questions = bm25_results['questions']
    
    failures = [q for q in questions if not q['Correct']]
    successes = [q for q in questions if q['Correct']]
    
    print(f"\n📊 SUMMARY: {len(successes)} correct, {len(failures)} failed")
    print(f"Accuracy: {(len(successes)/len(questions))*100:.1f}%\n")
    
    # Show successes first
    print("="*80)
    print("✅ SUCCESSFUL ANSWERS")
    print("="*80)
    
    for q in successes[:5]:  # Show first 5
        print(f"\nQ{q['Q_ID']} [{q['Category']}]: {q['Question'][:60]}...")
        print(f"Expected: {q['Expected_Answer'][:80]}...")
        print(f"Generated: {q['Generated_Answer'][:80]}...")
        print(f"✓ CORRECT (Confidence: {q['Confidence']:.2f})")
    
    # Show failures with diagnosis
    print("\n" + "="*80)
    print("❌ FAILED ANSWERS & DIAGNOSIS")
    print("="*80)
    
    failure_types = {
        'RETRIEVAL_FAILURE': [],
        'GENERATION_FAILURE': [],
        'EVALUATION_ISSUE': [],
        'UNKNOWN': []
    }
    
    for q in failures:
        diagnosis = diagnose_failure(
            {'Q_ID': q['Q_ID'], 'Category': q['Category']},
            q['Expected_Answer'],
            q['Generated_Answer'],
            q['Retrieved_Chunks']
        )
        
        failure_types[diagnosis['failure_type']].append({
            'question': q,
            'diagnosis': diagnosis
        })
    
    # Print by failure type
    for failure_type in ['RETRIEVAL_FAILURE', 'GENERATION_FAILURE', 'EVALUATION_ISSUE']:
        failures_of_type = failure_types[failure_type]
        
        if failures_of_type:
            print(f"\n{'-'*80}")
            print(f"{failure_type} ({len(failures_of_type)} questions)")
            print(f"{'-'*80}")
            
            for item in failures_of_type[:3]:  # Show first 3 of each type
                q = item['question']
                d = item['diagnosis']
                
                print(f"\nQ{q['Q_ID']} [{q['Category']}]:")
                print(f"Question: {q['Question']}")
                print(f"\nExpected: {q['Expected_Answer']}")
                print(f"\nGenerated: {q['Generated_Answer'][:150]}...")
                print(f"\nReason: {d['reason']}")
                print(f"Confidence: {q['Confidence']:.2f}")
    
    # Print summary by category
    print("\n" + "="*80)
    print("FAILURE DISTRIBUTION")
    print("="*80)
    
    print("\nBy Failure Type:")
    for failure_type, items in failure_types.items():
        if items:
            print(f"  {failure_type}: {len(items)} ({(len(items)/len(failures))*100:.0f}%)")
    
    print("\nBy Question Category:")
    category_stats = {}
    for q in questions:
        cat = q['Category']
        if cat not in category_stats:
            category_stats[cat] = {'total': 0, 'correct': 0}
        category_stats[cat]['total'] += 1
        if q['Correct']:
            category_stats[cat]['correct'] += 1
    
    for cat, stats in sorted(category_stats.items()):
        pct = (stats['correct'] / stats['total']) * 100
        print(f"  {cat}: {pct:.0f}% ({stats['correct']}/{stats['total']})")

def print_recommendations(results: Dict):
    """Print recommendations based on analysis"""
    
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)
    
    bm25_results = results['methods']['BM25']
    questions = bm25_results['questions']
    
    # Count failure types
    retrieval_failures = 0
    generation_failures = 0
    
    for q in questions:
        if not q['Correct']:
            diagnosis = diagnose_failure(
                {'Q_ID': q['Q_ID'], 'Category': q['Category']},
                q['Expected_Answer'],
                q['Generated_Answer'],
                q['Retrieved_Chunks']
            )
            
            if diagnosis['failure_type'] == 'RETRIEVAL_FAILURE':
                retrieval_failures += 1
            elif diagnosis['failure_type'] == 'GENERATION_FAILURE':
                generation_failures += 1
    
    print("\nBased on failure analysis:\n")
    
    if retrieval_failures > 5:
        print("🔴 RETRIEVAL is the main issue ({} failures)".format(retrieval_failures))
        print("   Actions:")
        print("   1. Increase chunk overlap (50 → 100 tokens)")
        print("   2. Try smaller chunks (512 → 256 tokens)")
        print("   3. Add query expansion (synonyms, related terms)")
        print("   4. Use hybrid retrieval (already enabled)")
    
    if generation_failures > 5:
        print("\n🔴 GENERATION is the main issue ({} failures)".format(generation_failures))
        print("   Actions:")
        print("   1. Better prompt engineering (add examples)")
        print("   2. Lower temperature (0.3 → 0.1, more deterministic)")
        print("   3. Add chain-of-thought reasoning")
        print("   4. Use stricter model instructions")
    
    print("\n🟡 EVALUATION logic may be too strict")
    print("   Actions:")
    print("   1. Use fuzzy matching instead of exact keywords")
    print("   2. Use semantic similarity (embeddings) for checking answers")
    print("   3. Manual review of 'failed' answers (might be correct)")
    
    print("\n🟢 NEXT STEPS:")
    print("   1. Pick ONE issue to fix (retrieval or generation)")
    print("   2. Re-run evaluation on just problematic questions")
    print("   3. Verify improvement")
    print("   4. Move to production once > 70% accuracy")

def main():
    results = load_results()
    
    if not results:
        return
    
    print_detailed_analysis(results)
    print_recommendations(results)
    
    print("\n" + "="*80)
    print("END OF ERROR ANALYSIS")
    print("="*80)

if __name__ == "__main__":
    main()