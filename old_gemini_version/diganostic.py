#!/usr/bin/env python3
"""
DIAGNOSTIC TOOL: Analyze Why Answers Are Wrong

Categorizes failures into:
1. RETRIEVAL_FAILURE: Retrieved chunks don't contain answer keywords
2. GENERATION_FAILURE: Chunks had answer but model ignored it
3. EVALUATION_FAILURE: Our checking logic too strict
4. MODEL_FAILURE: Hallucination or refusal to answer
"""

import json
import re
from typing import List, Dict
from collections import defaultdict

# ============================================================================
# FAILURE CLASSIFIER
# ============================================================================

class FailureDiagnostic:
    """Diagnose why each answer is wrong"""
    
    @staticmethod
    def diagnose(question: Dict, generated_answer: str, retrieved_chunks: List[Dict]) -> Dict:
        """Classify failure type"""
        
        expected = question['Correct_Answer'].lower()
        generated = generated_answer.lower()
        
        # Check for model refusal
        refusal_phrases = [
            "information not found",
            "not mentioned",
            "cannot find",
            "not available",
            "could not generate",
            "error",
            "503",
            "404"
        ]
        
        if any(phrase in generated for phrase in refusal_phrases):
            return {
                'Q_ID': question['Q_ID'],
                'Failure_Type': 'MODEL_FAILURE',
                'Subtype': 'Refusal',
                'Expected': expected[:100],
                'Generated': generated[:100],
                'Reason': 'Model refused or errored out',
                'Chunks_Checked': len(retrieved_chunks)
            }
        
        # Extract keywords from expected answer
        expected_keywords = FailureDiagnostic._extract_keywords(expected)
        
        # Check if keywords in chunks
        chunk_texts = [chunk['text'].lower() for chunk in retrieved_chunks]
        combined_chunks = " ".join(chunk_texts)
        
        keywords_in_chunks = sum(1 for kw in expected_keywords if kw in combined_chunks)
        coverage = keywords_in_chunks / len(expected_keywords) if expected_keywords else 0
        
        # If keywords not in chunks
        if coverage < 0.3:  # Less than 30% of keywords
            return {
                'Q_ID': question['Q_ID'],
                'Failure_Type': 'RETRIEVAL_FAILURE',
                'Subtype': 'Keywords_Not_in_Chunks',
                'Expected': expected[:100],
                'Generated': generated[:100],
                'Reason': f'Only {keywords_in_chunks}/{len(expected_keywords)} keywords found in chunks',
                'Keywords_Found': keywords_in_chunks,
                'Keywords_Total': len(expected_keywords),
                'Coverage': coverage
            }
        
        # Keywords in chunks but not in answer
        keywords_in_answer = sum(1 for kw in expected_keywords if kw in generated)
        answer_coverage = keywords_in_answer / len(expected_keywords) if expected_keywords else 0
        
        if answer_coverage < 0.3 and coverage >= 0.3:
            return {
                'Q_ID': question['Q_ID'],
                'Failure_Type': 'GENERATION_FAILURE',
                'Subtype': 'Ignored_Retrieved_Keywords',
                'Expected': expected[:100],
                'Generated': generated[:100],
                'Reason': f'Chunks had keywords but model ignored them',
                'Keywords_in_Chunks': keywords_in_chunks,
                'Keywords_in_Answer': keywords_in_answer,
                'Chunk_Coverage': coverage,
                'Answer_Coverage': answer_coverage
            }
        
        # Model hallucinated
        if coverage >= 0.3 and answer_coverage < 0.3:
            return {
                'Q_ID': question['Q_ID'],
                'Failure_Type': 'GENERATION_FAILURE',
                'Subtype': 'Hallucination',
                'Expected': expected[:100],
                'Generated': generated[:100],
                'Reason': 'Model ignored chunks and made up answer',
                'Chunk_Coverage': coverage,
                'Answer_Coverage': answer_coverage
            }
        
        # Shouldn't reach here, but fallback
        return {
            'Q_ID': question['Q_ID'],
            'Failure_Type': 'UNKNOWN',
            'Expected': expected[:100],
            'Generated': generated[:100],
            'Reason': 'Unknown failure pattern'
        }
    
    @staticmethod
    def _extract_keywords(text: str) -> List[str]:
        """Extract important keywords from text"""
        # Remove common words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'is', 'are', 'was', 'were', 'in', 'on', 'at', 'to', 'for', 'of'}
        
        # Split by whitespace and punctuation
        words = re.findall(r'\b[a-z]+\b', text)
        
        # Filter: keep long words and numbers
        keywords = [w for w in words if len(w) > 3 or w.isdigit()]
        keywords = [w for w in keywords if w not in stop_words]
        
        return list(set(keywords))  # Unique keywords

# ============================================================================
# ANALYSIS PRINTER
# ============================================================================

class DiagnosticReporter:
    """Generate diagnostic reports"""
    
    @staticmethod
    def analyze_results(results: Dict, test_questions: Dict) -> Dict:
        """Analyze all results and categorize failures"""
        
        print("\n" + "="*80)
        print("DIAGNOSTIC ANALYSIS")
        print("="*80)
        
        test_qs = {q['Q_ID']: q for q in test_questions}
        
        failures = defaultdict(list)
        successes = []
        
        for result in results['questions']:
            q_id = result['Q_ID']
            test_q = test_qs.get(q_id)
            
            if result['Correct']:
                successes.append(q_id)
            else:
                # Diagnose failure
                if 'Retrieved_Chunks' in result:
                    chunks = result['Retrieved_Chunks']
                else:
                    chunks = []
                
                diagnosis = FailureDiagnostic.diagnose(
                    test_q,
                    result['Generated_Answer'],
                    chunks
                )
                
                failures[diagnosis['Failure_Type']].append(diagnosis)
        
        # Print summary
        print(f"\n✅ SUCCESSES: {len(successes)}/{len(results['questions'])}")
        if successes:
            print(f"   Questions: {sorted(successes)}")
        
        print(f"\n❌ FAILURES: {len(results['questions']) - len(successes)}/{len(results['questions'])}")
        
        # Print by failure type
        for failure_type in sorted(failures.keys()):
            count = len(failures[failure_type])
            pct = 100 * count / (len(results['questions']) - len(successes))
            print(f"\n  {failure_type}: {count} ({pct:.0f}%)")
            
            # Sample a few failures
            for failure in failures[failure_type][:3]:
                print(f"    Q{failure['Q_ID']}: {failure['Reason'][:60]}...")
        
        return {
            'successes': len(successes),
            'total': len(results['questions']),
            'accuracy': len(successes) / len(results['questions']),
            'failures_by_type': {ft: len(fs) for ft, fs in failures.items()},
            'failure_details': dict(failures)
        }
    
    @staticmethod
    def print_detailed_failures(failures: Dict):
        """Print detailed failure analysis"""
        
        print("\n" + "="*80)
        print("DETAILED FAILURE ANALYSIS")
        print("="*80)
        
        for failure_type, failure_list in sorted(failures.items()):
            print(f"\n{failure_type} ({len(failure_list)} cases)")
            print("-" * 80)
            
            for failure in failure_list[:5]:  # Show first 5
                print(f"\nQ{failure['Q_ID']}:")
                print(f"  Expected: {failure['Expected']}")
                print(f"  Generated: {failure['Generated']}")
                print(f"  Reason: {failure['Reason']}")
                
                if 'Coverage' in failure:
                    print(f"  Coverage: {failure['Coverage']:.0%}")

# ============================================================================
# MAIN
# ============================================================================

def analyze_single_result(results_file: str, test_questions_file: str):
    """Analyze a single result file"""
    
    print(f"\nAnalyzing: {results_file}")
    
    # Load results
    with open(results_file) as f:
        results = json.load(f)
    
    # Load test questions
    with open(test_questions_file) as f:
        test_questions = json.load(f)
    
    # Analyze
    analysis = DiagnosticReporter.analyze_results(results, test_questions)
    
    # Print
    DiagnosticReporter.print_detailed_failures(analysis['failure_details'])
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Accuracy: {analysis['accuracy']*100:.1f}% ({analysis['successes']}/{analysis['total']})")
    print(f"\nFailures by type:")
    for ft, count in analysis['failures_by_type'].items():
        pct = 100 * count / (analysis['total'] - analysis['successes'])
        print(f"  {ft}: {count} ({pct:.0f}%)")
    
    return analysis

# ============================================================================
# COMPARE APPROACHES
# ============================================================================

def compare_approaches(results_files: List[str], test_questions_file: str):
    """Compare diagnostic analysis across approaches"""
    
    print("\n" + "="*80)
    print("COMPARING FAILURE PATTERNS ACROSS APPROACHES")
    print("="*80)
    
    with open(test_questions_file) as f:
        test_questions = json.load(f)
    
    analyses = {}
    for results_file in results_files:
        try:
            with open(results_file) as f:
                results = json.load(f)
            
            analysis = DiagnosticReporter.analyze_results(results, test_questions)
            name = results_file.replace('rag_evaluation_', '').replace('.json', '')
            analyses[name] = analysis
        except Exception as e:
            print(f"⚠️  Could not analyze {results_file}: {e}")
    
    # Compare
    print("\n" + "="*80)
    print("FAILURE TYPE DISTRIBUTION")
    print("="*80)
    
    all_failure_types = set()
    for analysis in analyses.values():
        all_failure_types.update(analysis['failures_by_type'].keys())
    
    print(f"\n{'Approach':<20} ", end="")
    for ft in sorted(all_failure_types):
        print(f"{ft:<20} ", end="")
    print()
    print("-" * (20 + len(all_failure_types) * 22))
    
    for name, analysis in sorted(analyses.items()):
        print(f"{name:<20} ", end="")
        total_failures = analysis['total'] - analysis['successes']
        for ft in sorted(all_failure_types):
            count = analysis['failures_by_type'].get(ft, 0)
            pct = 100 * count / total_failures if total_failures > 0 else 0
            print(f"{count} ({pct:.0f}%)      ", end="")
        print()

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "compare":
            # Compare multiple approaches
            results_files = [
                'rag_evaluation_results.json',
                'rag_evaluation_improved.json',
                'rag_evaluation_ultimate.json',
                'rag_evaluation_hybrid_v4.json',
                'rag_evaluation_optimized_v2.json'
            ]
            compare_approaches(results_files, 'expanded_test_questions.json')
        else:
            # Analyze single file
            analyze_single_result(sys.argv[1], 'expanded_test_questions.json')
    else:
        print("Usage: python diagnostic_tool.py [results_file.json | 'compare']")
        print("\nExamples:")
        print("  python diagnostic_tool.py rag_evaluation_results.json")
        print("  python diagnostic_tool.py compare")