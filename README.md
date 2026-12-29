# TNPSC RAG

A Retrieval-Augmented Generation (RAG) system that answers questions about TNPSC (Tamil Nadu Public Service Commission) exam notifications — age limits, vacancies, exam dates, marks, syllabus, reservations — grounded in official TNPSC PDF documents, powered by the Claude API.

> `old_gemini_version/` is an archived first attempt at this project built on the Google Gemini API. It's kept for history only — it's not used by, or compatible with, anything described below. Everything in the repo root is the current, active Claude-based system.

## Pipeline

```
PDFs ──extract_pdf.py──▶ extracted_text/ ──chunk_text.py──▶ chunks/ ──embending.py──▶ embeddings/
                                                                                          │
                                                                                          ▼
                                                                      rag_core.py (BM25 + FAISS hybrid retrieval)
                                                                                          │
                                                                                          ▼
                                                                  rag_system_claude.py (Claude generation)
```

| Stage | Script | What it does |
|---|---|---|
| Extract | `extract_pdf.py` | pdfplumber text + table extraction, with dedup for pdfplumber's table-fragmentation noise |
| Chunk | `chunk_text.py` | Token-based chunking, tagged with section heading, document identity (Group/notification number), and a live download URL where one is known |
| Embed | `embending.py` | SentenceTransformer (`all-MiniLM-L6-v2`) + FAISS flat index |
| Retrieve | `rag_core.py` | Hybrid BM25 + vector search |
| Generate | `rag_system_claude.py` | Claude answers from retrieved context only, cites its source, refuses when the answer isn't in the documents |
| Evaluate | `evaluate_claude.py` | Batch-tests against a curated question bank, scored for free by `keyword_scorer.py` (or optionally by `claude_judge.py`'s LLM-as-judge) |
| Acquire | `tnpsc_scraper.py` | Scrapes tnpsc.gov.in directly — live Annual Planner/Selection Schedule tables, and a notification-number → PDF-URL map, as an alternative to manual downloads |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in ANTHROPIC_API_KEY
```

Place TNPSC PDFs in `./pdfs` (or set `TNPSC_PDF_FOLDER` in `.env` to another folder), then run the pipeline in order:

```bash
python extract_pdf.py
python chunk_text.py
python embending.py
```

## Usage

```bash
python rag_system_claude.py "What is the maximum age limit for Group I Services?"
python rag_system_claude.py              # interactive mode

python evaluate_claude.py --n 10         # free keyword-scored eval
python evaluate_claude.py --all --scorer geval   # full bank, LLM-judge scored
```

Optional: `python tnpsc_scraper.py --scrape-live-tables --build-source-urls` to pull the Annual Planner/Selection Schedule live and build the download-link map.

## Known limitations

- A subset of source PDFs are scanned/image-only; OCR is not yet implemented, so anything sourced only from those is currently unanswerable.
- Download-link citation only works for documents whose notification number or exact filename is matched against the live site — most question papers, answer keys, and syllabi aren't numbered this way and are left untagged rather than guessed.
- `tnpsc_scraper.py`'s PDF-discovery functions list available links but don't bulk-download; review before pulling in bulk.
