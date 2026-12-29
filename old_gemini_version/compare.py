#!/usr/bin/env python3
"""
Compare ALL three RAG approaches side-by-side

Shows:
1. Which questions each got RIGHT
2. Which questions each got WRONG
3. Are they different?
4. Which approach is better at specific categories?
5. Cumulative: if we combined all three, would it be better?
"""

import json
import pandas as pd
from collections import defaultdict

# ============================================================================
# LOAD ALL RESULTS
# ============================================================================

def load_results(filename):
    """Load evaluation results"""
    try:
        with open(filename) as f:
            data = json.load(f)
            return data
    except FileNotFoundError:
        print(f"❌ {filename} not found!")
        return None

print("="*80)
print("COMPARING ALL THREE RAG APPROACHES")
print("="*80)

# Load all three
print("\nLoading results...")
rag_v1 = load_results("rag_evaluation_results.json")  # Rag_system.py
rag_v2 = load_results("rag_evaluation_improved.json")  # improved_rag.py
rag_v3 = load_results("rag_evaluation_ultimate.json")  # ultimate_rag.py

if not rag_v1 or not rag_v2 or not rag_v3:
    print("Missing results files!")
    exit(1)

print(f"✓ Loaded v1 (Rag_system.py)")
print(f"✓ Loaded v2 (improved_rag.py)")
print(f"✓ Loaded v3 (ultimate_rag.py)")

# ============================================================================
# EXTRACT RESULTS BY QUESTION
# ============================================================================

def get_question_results(data):
    """Extract which questions were correct"""
    results = {}
    
    # Different data structures for each
    if 'method' in data and data['method'] == 'Vector':
        # improved_rag.py format
        for q in data.get('questions', []):
            results[q['Q_ID']] = {
                'correct': q['Correct'],
                'category': q['Category'],
                'answer': q['Generated_Answer'][:100],
                'expected': q['Expected_Answer'][:100]
            }
    elif 'methods' in data:
        # Original format - use Vector method only
        for q in data['methods']['Vector']['questions']:
            results[q['Q_ID']] = {
                'correct': q['Correct'],
                'category': q['Category'],
                'answer': q['Generated_Answer'][:100] if 'Generated_Answer' in q else 'N/A',
                'expected': q['Expected_Answer'][:100]
            }
    else:
        # ultimate_rag format
        for q in data.get('questions', []):
            results[q['Q_ID']] = {
                'correct': q['Correct'],
                'category': q['Category'],
                'answer': q['Generated_Answer'][:100],
                'expected': q['Expected_Answer'][:100]
            }
    
    return results

results_v1 = get_question_results(rag_v1)
results_v2 = get_question_results(rag_v2)
results_v3 = get_question_results(rag_v3)

print(f"\n✓ Extracted v1: {len(results_v1)} questions")
print(f"✓ Extracted v2: {len(results_v2)} questions")
print(f"✓ Extracted v3: {len(results_v3)} questions")

# ============================================================================
# COMPARISON ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("ACCURACY COMPARISON")
print("="*80)

v1_correct = sum(1 for q in results_v1.values() if q['correct'])
v2_correct = sum(1 for q in results_v2.values() if q['correct'])
v3_correct = sum(1 for q in results_v3.values() if q['correct'])

v1_total = len(results_v1)
v2_total = len(results_v2)
v3_total = len(results_v3)

print(f"\nRag_system.py (v1):   {v1_correct}/{v1_total} = {100*v1_correct/v1_total:.1f}%")
print(f"improved_rag.py (v2): {v2_correct}/{v2_total} = {100*v2_correct/v2_total:.1f}%")
print(f"ultimate_rag.py (v3): {v3_correct}/{v3_total} = {100*v3_correct/v3_total:.1f}%")

# ============================================================================
# DETAILED QUESTION-BY-QUESTION COMPARISON
# ============================================================================

print("\n" + "="*80)
print("QUESTION-BY-QUESTION BREAKDOWN")
print("="*80)

print(f"\n{'Q_ID':<5} {'Category':<20} {'v1':<5} {'v2':<5} {'v3':<5} {'Agreement'}")
print("-"*80)

agreement_both_right = []
agreement_both_wrong = []
disagree = []

for q_id in sorted(results_v1.keys()):
    v1 = results_v1[q_id]['correct']
    v2 = results_v2[q_id]['correct']
    v3 = results_v3[q_id]['correct']
    cat = results_v1[q_id]['category']
    
    v1_str = "✓" if v1 else "✗"
    v2_str = "✓" if v2 else "✗"
    v3_str = "✓" if v3 else "✗"
    
    # Determine agreement
    if v1 == v2 == v3:
        if v1:
            agreement = "ALL RIGHT ✓✓✓"
            agreement_both_right.append(q_id)
        else:
            agreement = "ALL WRONG ✗✗✗"
            agreement_both_wrong.append(q_id)
    else:
        agreement = "DISAGREE!"
        disagree.append((q_id, v1, v2, v3))
    
    print(f"{q_id:<5} {cat:<20} {v1_str:<5} {v2_str:<5} {v3_str:<5} {agreement}")

# ============================================================================
# ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("DETAILED ANALYSIS")
print("="*80)

print(f"\n✓ Questions ALL THREE got right: {len(agreement_both_right)}")
if agreement_both_right:
    for q_id in agreement_both_right:
        cat = results_v1[q_id]['category']
        print(f"  Q{q_id} [{cat}]")

print(f"\n✗ Questions ALL THREE got wrong: {len(agreement_both_wrong)}")
if agreement_both_wrong:
    for q_id in agreement_both_wrong:
        cat = results_v1[q_id]['category']
        print(f"  Q{q_id} [{cat}]")

print(f"\n⚠️  Questions with DISAGREEMENT: {len(disagree)}")
if disagree:
    print("\n  These show different approaches work for different questions!")
    print(f"  {'Q_ID':<5} {'v1':<5} {'v2':<5} {'v3':<5} {'Category'}")
    print("  " + "-"*40)
    for q_id, v1, v2, v3 in disagree:
        v1_str = "✓" if v1 else "✗"
        v2_str = "✓" if v2 else "✗"
        v3_str = "✓" if v3 else "✗"
        cat = results_v1[q_id]['category']
        print(f"  {q_id:<5} {v1_str:<5} {v2_str:<5} {v3_str:<5} {cat}")

# ============================================================================
# CATEGORY BREAKDOWN
# ============================================================================

print("\n" + "="*80)
print("BY CATEGORY COMPARISON")
print("="*80)

categories = defaultdict(lambda: {'v1': 0, 'v2': 0, 'v3': 0, 'v1_total': 0, 'v2_total': 0, 'v3_total': 0})

for q_id, q_data in results_v1.items():
    cat = q_data['category']
    categories[cat]['v1_total'] += 1
    if q_data['correct']:
        categories[cat]['v1'] += 1

for q_id, q_data in results_v2.items():
    cat = q_data['category']
    categories[cat]['v2_total'] += 1
    if q_data['correct']:
        categories[cat]['v2'] += 1

for q_id, q_data in results_v3.items():
    cat = q_data['category']
    categories[cat]['v3_total'] += 1
    if q_data['correct']:
        categories[cat]['v3'] += 1

print(f"\n{'Category':<20} {'v1':<10} {'v2':<10} {'v3':<10} {'Best'}")
print("-"*60)

for cat in sorted(categories.keys()):
    stats = categories[cat]
    v1_pct = 100 * stats['v1'] / stats['v1_total'] if stats['v1_total'] > 0 else 0
    v2_pct = 100 * stats['v2'] / stats['v2_total'] if stats['v2_total'] > 0 else 0
    v3_pct = 100 * stats['v3'] / stats['v3_total'] if stats['v3_total'] > 0 else 0
    
    v1_str = f"{stats['v1']}/{stats['v1_total']} ({v1_pct:.0f}%)"
    v2_str = f"{stats['v2']}/{stats['v2_total']} ({v2_pct:.0f}%)"
    v3_str = f"{stats['v3']}/{stats['v3_total']} ({v3_pct:.0f}%)"
    
    best = "v1" if v1_pct >= v2_pct and v1_pct >= v3_pct else ("v2" if v2_pct >= v3_pct else "v3")
    
    print(f"{cat:<20} {v1_str:<10} {v2_str:<10} {v3_str:<10} {best}")

# ============================================================================
# KEY INSIGHTS
# ============================================================================

print("\n" + "="*80)
print("KEY INSIGHTS")
print("="*80)

# Which questions only v2 got right
v1_wrong_v2_right = [q for q in results_v1.keys() 
                      if not results_v1[q]['correct'] and results_v2[q]['correct']]

v2_wrong_v1_right = [q for q in results_v1.keys() 
                      if results_v1[q]['correct'] and not results_v2[q]['correct']]

if v1_wrong_v2_right:
    print(f"\n✓ Questions improved_rag (v2) got RIGHT but v1 got WRONG: {v1_wrong_v2_right}")
    print("  This shows improved_rag is BETTER on these!")
    for q_id in v1_wrong_v2_right:
        cat = results_v2[q_id]['category']
        expected = results_v2[q_id]['expected']
        answer = results_v2[q_id]['answer']
        print(f"\n  Q{q_id} [{cat}]")
        print(f"  Expected: {expected}")
        print(f"  Generated: {answer}")

if v2_wrong_v1_right:
    print(f"\n✗ Questions v1 got RIGHT but improved_rag (v2) got WRONG: {v2_wrong_v1_right}")
    print("  This shows v1 is BETTER on these!")

# Could we ensemble them?
ensemble_correct = []
for q_id in results_v1.keys():
    if results_v1[q_id]['correct'] or results_v2[q_id]['correct']:
        ensemble_correct.append(q_id)

ensemble_accuracy = len(ensemble_correct) / len(results_v1)
print(f"\n💡 ENSEMBLE (if we used BOTH v1 and v2): {len(ensemble_correct)}/{len(results_v1)} = {100*ensemble_accuracy:.1f}%")
print("   This would pick the better answer from either approach!")

# ============================================================================
# CONCLUSION
# ============================================================================

print("\n" + "="*80)
print("CONCLUSION")
print("="*80)

if v1_wrong_v2_right or v2_wrong_v1_right:
    print("\n✓ The approaches ARE DIFFERENT!")
    print("  They fail on different questions")
    print("  This means improved_rag IS worth studying")
else:
    print("\n✗ The approaches got the SAME questions right/wrong")
    print("  Just cosmetic improvements, not fundamental")

if ensemble_accuracy > max(v1_correct/v1_total, v2_correct/v2_total):
    print(f"\n💡 Ensemble would improve to {100*ensemble_accuracy:.1f}%!")
    print("   But this requires perfectly combining two broken approaches")

print("\n" + "="*80)