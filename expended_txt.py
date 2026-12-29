#!/usr/bin/env python3
"""
Expanded Test Set: 50+ TNPSC Questions
Categories: Exact-Term, Multi-Hop, Hallucination-Risk, Comparison, Definition, Procedure, Eligibility, General
"""

EXPANDED_TEST_QUESTIONS = [
    # ====== EXACT-TERM (15 questions) ======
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
    {"Q_ID": 11, "Category": "Exact-Term", "Question": "What is the maximum age limit for Group IV Services?", "Correct_Answer": "32 years"},
    {"Q_ID": 12, "Category": "Exact-Term", "Question": "What is the exam fee for Group I Preliminary?", "Correct_Answer": "Rs. 100"},
    {"Q_ID": 13, "Category": "Exact-Term", "Question": "How many posts of Deputy Secretary are vacated in Group I?", "Correct_Answer": "2 posts"},
    {"Q_ID": 14, "Category": "Exact-Term", "Question": "What is the age relaxation for SC/ST candidates in Group I?", "Correct_Answer": "5 years"},
    {"Q_ID": 15, "Category": "Exact-Term", "Question": "What is the cut-off date for calculating age in Group I Services?", "Correct_Answer": "01.07.2024"},
    
    # ====== MULTI-HOP (10 questions) ======
    {"Q_ID": 16, "Category": "Multi-Hop", "Question": "What is the key difference in maximum age between Group I and Group IV services for general category?", "Correct_Answer": "Group I: 34 years, Group IV: 32 years"},
    {"Q_ID": 17, "Category": "Multi-Hop", "Question": "Which examination has higher total written marks: Group I Main or Group II Main?", "Correct_Answer": "Group I: 750 marks, Group II: 300 marks"},
    {"Q_ID": 18, "Category": "Multi-Hop", "Question": "How does the preliminary exam qualification percentage for SC/ST differ between Group I and Group II?", "Correct_Answer": "Group I: 90 marks, Group II: varies by classification"},
    {"Q_ID": 19, "Category": "Multi-Hop", "Question": "Which group allows higher age relaxation for SC/ST candidates: Group I or Group II?", "Correct_Answer": "Both allow approximately +5 years"},
    {"Q_ID": 20, "Category": "Multi-Hop", "Question": "Comparing Group I and Group IV exam fees, what is the total cost for both Preliminary exams?", "Correct_Answer": "Rs. 200 total (100 + 100)"},
    {"Q_ID": 21, "Category": "Multi-Hop", "Question": "Which Group has more papers in Main exam: Group I or Group II?", "Correct_Answer": "Group I has 4 papers, Group II has 2 papers"},
    {"Q_ID": 22, "Category": "Multi-Hop", "Question": "What is the difference in total marks between Group I Main and Group II Main?", "Correct_Answer": "Group I: 850 marks, Group II: 400 marks"},
    {"Q_ID": 23, "Category": "Multi-Hop", "Question": "How does the interview marks differ between Group I and Group II?", "Correct_Answer": "Group I: 100 marks, Group II: 100 marks (same)"},
    {"Q_ID": 24, "Category": "Multi-Hop", "Question": "Which exam is held first: Group I Prelim or Group IV Prelim?", "Correct_Answer": "Group I is held first (13.07.2024)"},
    {"Q_ID": 25, "Category": "Multi-Hop", "Question": "Between Group I and Group IV, which has higher qualifying marks for Prelim?", "Correct_Answer": "Group I: 90 marks for SC/ST, Group IV: varies"},
    
    # ====== HALLUCINATION-RISK (10 questions) ======
    {"Q_ID": 26, "Category": "Hallucination-Risk", "Question": "According to Section 2.1 of Notification No. 4/2024, what is the minimum educational qualification for Deputy Collector post?", "Correct_Answer": "Degree from University incorporated by Act of Central/State Legislature"},
    {"Q_ID": 27, "Category": "Hallucination-Risk", "Question": "What does the Selection Schedule (as of 31.07.2026) state about the counselling status for Group I Services exam?", "Correct_Answer": "Counselling completed"},
    {"Q_ID": 28, "Category": "Hallucination-Risk", "Question": "According to the Annual Planner, on what exact date will the notification for Group IV Services 2026 be released?", "Correct_Answer": "06.10.2026"},
    {"Q_ID": 29, "Category": "Hallucination-Risk", "Question": "What is the exact number of reservation percentage for Backward Class (BC) in Group I Services?", "Correct_Answer": "26.5%"},
    {"Q_ID": 30, "Category": "Hallucination-Risk", "Question": "Which examination according to Selection Schedule has results NOT published due to High Court interim order?", "Correct_Answer": "Combined Technical Services Exam (Interview posts)-II"},
    {"Q_ID": 31, "Category": "Hallucination-Risk", "Question": "What is the exact reservation percentage for ST (Scheduled Tribe) in Group I?", "Correct_Answer": "8%"},
    {"Q_ID": 32, "Category": "Hallucination-Risk", "Question": "According to guidelines, what is the maximum age relaxation for OBC candidates?", "Correct_Answer": "3 years"},
    {"Q_ID": 33, "Category": "Hallucination-Risk", "Question": "What is the exact percentage of Destitute Widow (DW) reservation?", "Correct_Answer": "1%"},
    {"Q_ID": 34, "Category": "Hallucination-Risk", "Question": "According to the notification, what is the cutoff marks for General category Prelim?", "Correct_Answer": "Not separately specified (varies by performance)"},
    {"Q_ID": 35, "Category": "Hallucination-Risk", "Question": "What is the specific name of Paper II in Group I Main exam?", "Correct_Answer": "General Studies and General Aptitude"},
    
    # ====== COMPARISON (5 questions) ======
    {"Q_ID": 36, "Category": "Comparison", "Question": "How does the syllabus structure differ between Group I Main and Group II Main?", "Correct_Answer": "Group I has 4 papers (750 marks), Group II has 2 papers (300-400 marks)"},
    {"Q_ID": 37, "Category": "Comparison", "Question": "What is the key difference between Group I Prelim and Group I Main exam?", "Correct_Answer": "Prelim is objective (MCQ), Main is descriptive essay-based"},
    {"Q_ID": 38, "Category": "Comparison", "Question": "How do the eligibility requirements differ for Group I and Group IV?", "Correct_Answer": "Group I requires degree, Group IV requires 12th pass"},
    {"Q_ID": 39, "Category": "Comparison", "Question": "What is the difference in exam pattern between Group I and Group II?", "Correct_Answer": "Group I: Prelim + Main + Interview, Group II: Prelim + Main + Interview (same pattern)"},
    {"Q_ID": 40, "Category": "Comparison", "Question": "How does the notification process differ for Group I vs Group IV?", "Correct_Answer": "Group I is notified once annually, Group IV may vary"},
    
    # ====== DEFINITION (5 questions) ======
    {"Q_ID": 41, "Category": "Definition", "Question": "What is the purpose of Paper I (Tamil Eligibility Test) in Group I Main exam?", "Correct_Answer": "Qualifying paper only - marks NOT counted for final ranking"},
    {"Q_ID": 42, "Category": "Definition", "Question": "What does 'Benchmark Disability' mean in TNPSC context?", "Correct_Answer": "Physical or visual disability as per specified criteria"},
    {"Q_ID": 43, "Category": "Definition", "Question": "What is the significance of 'Optional Subject' in Group I Main exam?", "Correct_Answer": "Choice of specialized subject for Paper IV"},
    {"Q_ID": 44, "Category": "Definition", "Question": "What does 'Destitute Widow' category refer to in reservations?", "Correct_Answer": "Widow without means of support, eligible for 1% reservation"},
    {"Q_ID": 45, "Category": "Definition", "Question": "What is meant by 'Preliminary Examination'?", "Correct_Answer": "First stage of selection involving objective type questions (MCQ)"},
    
    # ====== PROCEDURE (5 questions) ======
    {"Q_ID": 46, "Category": "Procedure", "Question": "List the main stages of the Group I selection process from preliminary to final recruitment.", "Correct_Answer": "Preliminary, Main Exam, Interview, Counselling"},
    {"Q_ID": 47, "Category": "Procedure", "Question": "What is the procedure for applying for Group I Services?", "Correct_Answer": "Online application through TNPSC website, fee payment, document upload"},
    {"Q_ID": 48, "Category": "Procedure", "Question": "How are qualified candidates selected after Main exam?", "Correct_Answer": "Based on merit list prepared from Main + Interview marks, followed by counselling"},
    {"Q_ID": 49, "Category": "Procedure", "Question": "What is the document verification process after Main exam?", "Correct_Answer": "Shortlisted candidates verify educational and eligibility documents before interview"},
    {"Q_ID": 50, "Category": "Procedure", "Question": "What happens if a candidate fails to appear for interview?", "Correct_Answer": "Candidature cancelled, cannot be considered for recruitment"},
    
    # ====== ELIGIBILITY (5 questions) ======
    {"Q_ID": 51, "Category": "Eligibility", "Question": "Can a candidate with a Bachelor's degree in Commerce appear for the Assistant Commissioner (Commercial Taxes) post in Group I Services?", "Correct_Answer": "Yes, Bachelor's degree qualifies but B.Com + B.L. + Diploma in Taxation Laws is preferred"},
    {"Q_ID": 52, "Category": "Eligibility", "Question": "What is the minimum educational qualification for Group I Services?", "Correct_Answer": "Bachelor's degree from recognized university"},
    {"Q_ID": 53, "Category": "Eligibility", "Question": "Are PWD (Person with Disability) candidates exempt from age limit?", "Correct_Answer": "Yes, age relaxation of 10 years granted"},
    {"Q_ID": 54, "Category": "Eligibility", "Question": "Can a person with citizenship of another country appear for Group I?", "Correct_Answer": "No, Indian citizenship required"},
    {"Q_ID": 55, "Category": "Eligibility", "Question": "What is the minimum age limit for appearing in Group I Services?", "Correct_Answer": "21 years"},
    
    # ====== GENERAL (5 questions) ======
    {"Q_ID": 56, "Category": "General", "Question": "According to the 2026 Annual Planner, how many TNPSC Group examinations are scheduled?", "Correct_Answer": "6 total examinations"},
    {"Q_ID": 57, "Category": "General", "Question": "What is the full form of TNPSC?", "Correct_Answer": "Tamil Nadu Public Service Commission"},
    {"Q_ID": 58, "Category": "General", "Question": "How often is Group I exam conducted according to Annual Planner?", "Correct_Answer": "Once per year"},
    {"Q_ID": 59, "Category": "General", "Question": "What is the purpose of TNPSC exams?", "Correct_Answer": "Recruitment of candidates for Tamil Nadu government services"},
    {"Q_ID": 60, "Category": "General", "Question": "How many TNPSC service groups exist?", "Correct_Answer": "4 main groups (Group I, II, III, IV)"},
]

if __name__ == "__main__":
    import json
    print(f"Expanded Test Set: {len(EXPANDED_TEST_QUESTIONS)} questions")
    print(f"\nBy Category:")
    categories = {}
    for q in EXPANDED_TEST_QUESTIONS:
        cat = q['Category']
        categories[cat] = categories.get(cat, 0) + 1
    
    for cat in sorted(categories.keys()):
        print(f"  {cat}: {categories[cat]}")
    
    # Save to JSON
    with open('expanded_test_questions.json', 'w') as f:
        json.dump(EXPANDED_TEST_QUESTIONS, f, indent=2)
    
    print(f"\n✓ Saved to expanded_test_questions.json")