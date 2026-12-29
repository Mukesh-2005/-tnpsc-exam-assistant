#!/usr/bin/env python3
"""
Curated "must-contain" facts for each question in expended_txt.EXPANDED_TEST_QUESTIONS,
used by keyword_scorer.py for free, deterministic evaluation (no LLM judge call).

Each entry maps Q_ID -> {"required": [...], "ocr_gated": bool}.

"required" is a list of facts; each fact is a list of acceptable alternative
substrings (any one alternative present = that fact satisfied). An answer is
correct only if EVERY fact is satisfied. This curates what the QUESTION
actually asks for, which is narrower than everything in Correct_Answer — e.g.
Q6 asks for total marks only, so "850" is required but the "750 written +
100 interview" breakdown is not, even though it's in the reference answer.

"ocr_gated": True marks questions sourced from Annual planner.pdf or
selection schedule.pdf — both are scanned/image-only PDFs with no extracted
text (OCR was deferred), so these are structurally unanswerable right now.
A correct system should refuse on these, not match "required" facts; they're
flagged so evaluate_claude.py can report them separately instead of counting
a correct refusal as a failure.
"""

ANSWER_KEYS = {
    # ====== EXACT-TERM ======
    1: {"required": [["34"]], "ocr_gated": False},
    2: {"required": [["90"]], "ocr_gated": False},
    3: {"required": [["13.07.2024"]], "ocr_gated": False},
    4: {"required": [["40"]], "ocr_gated": False},
    5: {"required": [["4 papers", "four papers"]], "ocr_gated": False},
    6: {"required": [["850"]], "ocr_gated": False},
    7: {"required": [["23.06.2026", "06.09.2026"]], "ocr_gated": True},
    8: {"required": [["90"]], "ocr_gated": False},
    9: {"required": [["1 day", "one day"]], "ocr_gated": True},
    10: {"required": [["165"]], "ocr_gated": False},
    11: {"required": [["32"]], "ocr_gated": False},
    12: {"required": [["100"]], "ocr_gated": False},
    13: {"required": [["2 posts", "two posts"]], "ocr_gated": False},
    14: {"required": [["5 years"]], "ocr_gated": False},
    15: {"required": [["01.07.2024"]], "ocr_gated": False},

    # ====== MULTI-HOP ======
    16: {"required": [["34"], ["32"]], "ocr_gated": False},
    17: {"required": [["750"], ["300"]], "ocr_gated": False},
    18: {"required": [["90"]], "ocr_gated": False},
    19: {"required": [["5 years"]], "ocr_gated": False},
    20: {"required": [["200"]], "ocr_gated": False},
    21: {"required": [["4 papers", "four papers"], ["2 papers", "two papers"]], "ocr_gated": False},
    22: {"required": [["850"], ["400"]], "ocr_gated": False},
    23: {"required": [["100"]], "ocr_gated": False},
    24: {"required": [["13.07.2024"]], "ocr_gated": False},
    25: {"required": [["90"]], "ocr_gated": False},

    # ====== HALLUCINATION-RISK ======
    26: {"required": [["degree"], ["university"]], "ocr_gated": False},
    27: {"required": [["counselling", "counseling"], ["completed"]], "ocr_gated": True},
    28: {"required": [["06.10.2026"]], "ocr_gated": True},
    29: {"required": [["26.5"]], "ocr_gated": False},
    30: {"required": [["technical services"]], "ocr_gated": True},
    31: {"required": [["8%"]], "ocr_gated": False},
    32: {"required": [["3 years"]], "ocr_gated": False},
    33: {"required": [["1%"]], "ocr_gated": False},
    34: {"required": [["not separately specified", "varies", "not specified", "no specific"]], "ocr_gated": False},
    35: {"required": [["general studies"], ["general aptitude"]], "ocr_gated": False},

    # ====== COMPARISON ======
    36: {"required": [["4 papers", "four papers"], ["2 papers", "two papers"]], "ocr_gated": False},
    37: {"required": [["objective", "mcq"], ["descriptive", "essay"]], "ocr_gated": False},
    38: {"required": [["degree"], ["12th", "plus two", "higher secondary"]], "ocr_gated": False},
    39: {"required": [["prelim"], ["main"], ["interview"]], "ocr_gated": False},
    40: {"required": [["once", "annually", "annual"]], "ocr_gated": False},

    # ====== DEFINITION ======
    41: {"required": [["qualifying"]], "ocr_gated": False},
    42: {"required": [["disability"]], "ocr_gated": False},
    43: {"required": [["choice", "optional"], ["paper iv", "paper 4"]], "ocr_gated": False},
    44: {"required": [["widow"], ["1%"]], "ocr_gated": False},
    45: {"required": [["objective", "mcq"]], "ocr_gated": False},

    # ====== PROCEDURE ======
    46: {"required": [["preliminary", "prelim"], ["main"], ["interview"], ["counselling", "counseling"]], "ocr_gated": False},
    47: {"required": [["online"]], "ocr_gated": False},
    48: {"required": [["merit"], ["counselling", "counseling"]], "ocr_gated": False},
    49: {"required": [["verif"], ["document"]], "ocr_gated": False},
    50: {"required": [["cancel"]], "ocr_gated": False},

    # ====== ELIGIBILITY ======
    51: {"required": [["yes"], ["degree"]], "ocr_gated": False},
    52: {"required": [["degree"]], "ocr_gated": False},
    53: {"required": [["yes"], ["10 years"]], "ocr_gated": False},
    54: {"required": [["no"], ["citizenship", "indian"]], "ocr_gated": False},
    55: {"required": [["21 years"]], "ocr_gated": False},

    # ====== GENERAL ======
    56: {"required": [["6 examinations", "six examinations", "6 exams", "6 total"]], "ocr_gated": True},
    57: {"required": [["tamil nadu public service commission"]], "ocr_gated": False},
    58: {"required": [["once", "annually", "annual"]], "ocr_gated": True},
    59: {"required": [["recruitment"]], "ocr_gated": False},
    60: {"required": [["4 groups", "four groups", "4 main groups"]], "ocr_gated": False},
}
