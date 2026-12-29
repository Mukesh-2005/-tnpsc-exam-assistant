#!/usr/bin/env python3
"""
STEP 3 (Claude version): RAG system for TNPSC using Anthropic Claude for generation.

Retrieval: BM25 + FAISS hybrid over ./embeddings (unchanged, local, no API calls).
Generation: Anthropic Messages API.

Set your API key as an environment variable before running (never hardcode it):
  bash:       export ANTHROPIC_API_KEY=sk-ant-...
  PowerShell: $env:ANTHROPIC_API_KEY = "sk-ant-..."

Usage:
  python rag_system_claude.py                # interactive Q&A
  python rag_system_claude.py "your question"  # single question
"""

import os
import sys
import anthropic
from dotenv import load_dotenv

from rag_core import Retriever
from anthropic_utils import extract_text

load_dotenv()


MODEL_NAME = os.getenv("CLAUDE_MODEL", "claude-sonnet-5")
CHUNK_SIZE = 512
TOP_K = 20  # widened from 5: correct chunks for cross-document (Group I vs II/IV)
            # questions were ranking in the 10-20 range after retrieval fixes,
            # not consistently top-5 — cheaper to send more context than to keep
            # squeezing the ranking further

SYSTEM_PROMPT = """You are an expert TNPSC (Tamil Nadu Public Service Commission) exam advisor.
Answer the user's question using ONLY the provided context excerpts from official TNPSC documents.

Rules:
- If the answer is not in the context, say "I could not find this in the provided documents." Do not guess or use outside knowledge.
- Be precise: quote exact numbers, dates, and figures exactly as written in the context.
- Cite the source document for your answer, e.g. (Source: 04_2024_GRP1_ENG_.pdf).
- If a chunk is tagged "[Download: <url>]", that is the official live download link for that document — share it verbatim when the user asks where to download or find the PDF. If no chunk in context carries a [Download:] tag for the document they're asking about, say you don't have a verified link rather than guessing or constructing one.
- Keep answers concise (2-4 sentences) unless the question requires a list."""


def build_context(chunks):
    parts = [f"[Chunk {i} | Source: {c['source_file']}]\n{c['text']}" for i, c in enumerate(chunks, 1)]
    return "\n\n---\n\n".join(parts)


class ClaudeRAG:
    def __init__(self, api_key=None, model=MODEL_NAME, chunk_size=CHUNK_SIZE, top_k=TOP_K):
        api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Set it as an environment variable before running "
                "(see the module docstring in rag_system_claude.py)."
            )
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.top_k = top_k

        print(f"Loading retriever (chunk_size={chunk_size})...")
        self.retriever = Retriever(chunk_size=chunk_size)

    def answer(self, question, method="hybrid"):
        chunks = self.retriever.retrieve(question, method=method, top_k=self.top_k)
        context = build_context(chunks)

        message = self.client.messages.create(
            model=self.model,
            max_tokens=500,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
        )
        answer_text = extract_text(message)

        return {
            "question": question,
            "answer": answer_text,
            "retrieved_chunks": chunks,
            "method": method,
        }


def main():
    rag = ClaudeRAG()

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        result = rag.answer(question)
        print(f"\nA: {result['answer']}\n")
        print("Sources:", ", ".join(sorted(set(c["source_file"] for c in result["retrieved_chunks"]))))
        return

    print("\nTNPSC RAG (Claude) — type a question, or 'quit' to exit.\n")
    while True:
        try:
            question = input("Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in ("quit", "exit"):
            break
        result = rag.answer(question)
        print(f"\nA: {result['answer']}\n")
        print("Sources:", ", ".join(sorted(set(c["source_file"] for c in result["retrieved_chunks"]))))
        print()


if __name__ == "__main__":
    main()
