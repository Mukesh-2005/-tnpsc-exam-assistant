#!/usr/bin/env python3
"""
STEP 4 (Claude version): Batch-evaluate the Claude RAG system against the
TNPSC test question bank (expended_txt.EXPANDED_TEST_QUESTIONS).

Two scorers are available:
  --scorer keywords (default): free, deterministic, no LLM call. Checks the
    generated answer against curated "required facts" per question
    (answer_keys.ANSWER_KEYS) via keyword_scorer.py. Also reports which
    questions are "ocr_gated" (sourced from the 14 scanned PDFs with no
    extracted text) separately from genuine failures.
  --scorer geval: claude_judge.judge_correctness — a DeepEval GEval
    (LLM-as-a-judge) metric backed by Claude. Costs one extra API call per
    question; useful as a spot-check or for questions the keyword list
    doesn't cover well (open-ended Definition/Procedure/General categories).

Each question costs one Claude API call for generation (plus one more for
judging if --scorer geval), so a --n limit is used by default to keep runs
cheap. Pass --all to run the full question bank.

Usage:
  python evaluate_claude.py                    # first 10 questions, free keyword scorer
  python evaluate_claude.py --n 25
  python evaluate_claude.py --all --method vector
  python evaluate_claude.py --scorer geval --n 10
  python evaluate_claude.py --rescore rag_evaluation_claude.json   # re-score existing
                                                                    # answers, no new
                                                                    # generation calls
"""

import argparse
import json
import time

from rag_system_claude import ClaudeRAG
from expended_txt import EXPANDED_TEST_QUESTIONS
from answer_keys import ANSWER_KEYS
import keyword_scorer


def _score(scorer, q_id, question, generated, expected):
    """Returns (is_correct, ocr_gated, score, reason)."""
    if scorer == "keywords":
        ok, ocr_gated = keyword_scorer.score(q_id, generated, ANSWER_KEYS)
        return ok, ocr_gated, (1.0 if ok else 0.0), None
    else:
        from claude_judge import judge_correctness  # imported lazily: pulls in deepeval/anthropic

        ok, score, reason = judge_correctness(question, generated, expected)
        ocr_gated = ANSWER_KEYS.get(q_id, {}).get("ocr_gated", False)
        return ok, ocr_gated, score, reason


def evaluate(questions, method, scorer, out_path):
    calls = "1 generation call" if scorer == "keywords" else "1 generation + 1 judge call"
    print(f"Evaluating {len(questions)} questions with method={method}, scorer={scorer} ({calls} each)...")

    rag = ClaudeRAG()
    results = []

    for q in questions:
        result = rag.answer(q["Question"], method=method)
        ok, ocr_gated, score, reason = _score(scorer, q["Q_ID"], q["Question"], result["answer"], q["Correct_Answer"])
        results.append(
            {
                "Q_ID": q["Q_ID"],
                "Category": q["Category"],
                "Question": q["Question"],
                "Expected": q["Correct_Answer"],
                "Generated": result["answer"],
                "Sources": sorted(set(c["source_file"] for c in result["retrieved_chunks"])),
                "Correct": ok,
                "OCR_Gated": ocr_gated,
                "Score": score,
                "Reason": reason,
            }
        )
        flag = " [OCR-GATED]" if ocr_gated else ""
        print(f"  Q{q['Q_ID']} [{q['Category']}] -> {'correct' if ok else 'wrong'}{flag}")
        if scorer == "geval":
            time.sleep(0.3)

    save(results, method, rag.model, scorer, out_path)


def rescore(in_path, scorer):
    """Re-score an existing eval file's (Question, Generated, Expected) triples
    without calling the RAG system again."""
    with open(in_path, encoding="utf-8") as f:
        data = json.load(f)

    print(f"Re-scoring {len(data['questions'])} already-generated answers from {in_path} with scorer={scorer}...")

    for q in data["questions"]:
        ok, ocr_gated, score, reason = _score(scorer, q["Q_ID"], q["Question"], q["Generated"], q["Expected"])
        q["Correct"], q["OCR_Gated"], q["Score"], q["Reason"] = ok, ocr_gated, score, reason
        flag = " [OCR-GATED]" if ocr_gated else ""
        print(f"  Q{q['Q_ID']} [{q['Category']}] -> {'correct' if ok else 'wrong'}{flag}")

    save(data["questions"], data.get("method", "unknown"), data.get("model", "unknown"), scorer, in_path)


def save(results, method, model, scorer, out_path):
    correct = sum(1 for r in results if r["Correct"])
    accuracy = correct / len(results) if results else 0

    answerable = [r for r in results if not r["OCR_Gated"]]
    answerable_correct = sum(1 for r in answerable if r["Correct"])
    answerable_accuracy = answerable_correct / len(answerable) if answerable else 0

    output = {
        "total_questions": len(results),
        "method": method,
        "model": model,
        "scorer": scorer,
        "correct": correct,
        "accuracy": accuracy,
        "answerable_total": len(answerable),
        "answerable_correct": answerable_correct,
        "answerable_accuracy": answerable_accuracy,
        "questions": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nRaw accuracy: {accuracy:.1%} ({correct}/{len(results)})")
    print(f"Answerable accuracy (excluding OCR-gated): {answerable_accuracy:.1%} ({answerable_correct}/{len(answerable)})")
    print(f"Saved to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="Number of questions to evaluate (default 10)")
    parser.add_argument("--all", action="store_true", help="Evaluate all questions in the bank")
    parser.add_argument("--method", default="hybrid", choices=["bm25", "vector", "hybrid"])
    parser.add_argument("--scorer", default="keywords", choices=["keywords", "geval"])
    parser.add_argument("--out", default="rag_evaluation_claude.json")
    parser.add_argument("--rescore", metavar="FILE", help="Re-score an existing eval file's answers only")
    args = parser.parse_args()

    if args.rescore:
        rescore(args.rescore, args.scorer)
        return

    questions = EXPANDED_TEST_QUESTIONS if args.all else EXPANDED_TEST_QUESTIONS[: args.n]
    evaluate(questions, args.method, args.scorer, args.out)


if __name__ == "__main__":
    main()
