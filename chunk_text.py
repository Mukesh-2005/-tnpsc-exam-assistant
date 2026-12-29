#!/usr/bin/env python3
"""
STEP 1b: Chunk Extracted Text for RAG

This script:
1. Reads cleaned text files
2. Chunks them into 256, 512, and 1024 token pieces
3. Saves chunks with metadata (source, page, chunk index)
4. Creates a chunks.jsonl file for easy loading

Input: ./extracted_text/ (from step1_extract_pdfs.py)
Output: ./chunks/ folder with different chunk sizes
"""

import os
import json
import re
import bisect
from pathlib import Path
from tqdm import tqdm

# CONFIGURATION

EXTRACTED_FOLDER = "./extracted_text"
OUTPUT_FOLDER = "./chunks"
CHUNK_SIZES = [256, 512, 1024]  # tokens (approximate)
CHUNK_OVERLAP = 50  # tokens of overlap between chunks

# Approximate conversion: 1 token ≈ 4 characters (rough estimate)
CHARS_PER_TOKEN = 4

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# CHUNKING FUNCTIONS

def estimate_tokens(text):
    """Estimate token count (rough: 1 token ≈ 4 chars)"""
    return len(text) // CHARS_PER_TOKEN

# Matches numbered section headings like "4.1. Age Limit: (as on 01.07.2024)"
# or "3. Posts and Vacancies:" — requires a colon after the title so numbered
# table rows ("1. Deputy Collector 34") aren't misclassified as headings.
HEADING_RE = re.compile(r'^\d+(?:\.\d+)*\.?\s+[A-Za-z][A-Za-z /&,\-]{2,60}:')

def find_headings(text):
    """
    Return [(char_offset, heading_text), ...] for numbered section headings,
    scanning raw lines of the ORIGINAL text (not sentence fragments). This
    matters because the sentence splitter below breaks a heading like
    "4.1. Age Limit:" apart right at "4.1." (it ends in a period followed by
    whitespace, same as any other sentence boundary) — scanning intact lines
    first is what lets the regex ever see the heading whole.
    """
    headings = []
    offset = 0
    for line in text.split('\n'):
        stripped = line.strip()
        if HEADING_RE.match(stripped):
            headings.append((offset, stripped))
        offset += len(line) + 1  # +1 for the '\n' consumed by split()
    return headings

def heading_for_offset(headings, offset):
    """Last heading at or before `offset` (None if there isn't one yet)."""
    idx = bisect.bisect_right(headings, (offset, chr(0x10FFFF))) - 1
    return headings[idx][1] if idx >= 0 else None

def _iter_sentences_with_offsets(text):
    """
    Yield (start_offset, sentence_text) for the same split the original
    chunker used (re.split on sentence-ending punctuation), but keeping each
    piece's true position in `text`. Since every piece is an exact substring
    of `text` in document order, this find() always succeeds — unlike
    re-locating an already-accumulated, whitespace-rejoined chunk after the
    fact, which can silently fail to match anything.
    """
    pos = 0
    for part in re.split(r'(?<=[.!?])\s+', text):
        if not part:
            continue
        idx = text.find(part, pos)
        if idx == -1:
            idx = pos
        yield idx, part
        pos = idx + len(part)

# Captures the notification's service identity ("Group-I Services", "Group II Services", ...)
# and its notification number, so that identity is visible to BM25/embedding search on every
# chunk from that file — not just buried in the filename metadata, which retrieval never reads.
GROUP_RE = re.compile(
    r'Group[\s\-]*(?:[IVXLC]+|[0-9]+)[A-Za-z]?(?:\s+and\s+(?:[IVXLC]+|[0-9]+)[A-Za-z]?)?\s+Services',
    re.IGNORECASE,
)
NOTIFICATION_RE = re.compile(r'Notification\s+No\.?\s*[:\-]?\s*\d+\s*/\s*\d{4}', re.IGNORECASE)

def detect_document_identity(text, scan_chars=6000):
    """Look near the start of the document for its service/group identity and
    notification number (e.g. 'Group-I Services — Notification No. 4/2024')."""
    scope = text[:scan_chars]
    group_match = GROUP_RE.search(scope)
    notif_match = NOTIFICATION_RE.search(scope)

    parts = []
    if group_match:
        parts.append(re.sub(r'\s+', ' ', group_match.group(0)).strip())
    if notif_match:
        parts.append(re.sub(r'\s+', ' ', notif_match.group(0)).strip())

    return ' — '.join(parts) if parts else None

def tag_chunks_with_document_identity(chunks, identity):
    if not identity:
        return chunks
    return [chunk if identity in chunk else f"[Document: {identity}]\n{chunk}" for chunk in chunks]

def extract_notification_number(text, scan_chars=6000):
    """'4/2024' from 'Notification No. 4 / 2024' in the first `scan_chars`
    of a document, normalized (leading zeros stripped) to match
    tnpsc_scraper.py's source_urls.json key format."""
    match = NOTIFICATION_RE.search(text[:scan_chars])
    if not match:
        return None
    num_match = re.search(r'(\d+)\s*/\s*(\d{4})', match.group(0))
    return f"{int(num_match.group(1))}/{num_match.group(2)}" if num_match else None

def load_source_urls(path="./source_urls.json"):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def find_download_url(source_filename, text, source_urls):
    """Look up a document's live download URL: by exact filename first
    (covers the two scraped HTML-table sources), then by notification
    number parsed from its own text (covers official notification PDFs).
    Returns None if source_urls.json hasn't been built, or no match is
    found — most locally-downloaded files (question papers, answer keys,
    syllabi, instructions) carry no notification number and aren't matched;
    guessing a link for them risks citing a wrong one, so we don't."""
    if not source_urls:
        return None
    by_filename = source_urls.get("by_filename", {})
    if source_filename in by_filename:
        return by_filename[source_filename]
    notif_num = extract_notification_number(text)
    if notif_num:
        return source_urls.get("by_notification_number", {}).get(notif_num)
    return None

def tag_chunks_with_download_url(chunks, url):
    """Always add the structured tag, even if the bare URL already appears
    elsewhere in the chunk's prose (e.g. the live-scraped pages mention
    their own source URL in a "(Source: live page ...)" line) — Claude is
    instructed to look specifically for the "[Download: <url>]" tag form,
    not any mention of the URL."""
    if not url:
        return chunks
    tag = f"[Download: {url}]"
    return [chunk if tag in chunk else f"{tag}\n{chunk}" for chunk in chunks]

def chunk_text(text, chunk_size_tokens, overlap_tokens=50):
    """
    Split text into chunks with overlap, tagging each chunk with the nearest
    preceding section heading (e.g. "[Section: 4.1. Age Limit: (as on
    01.07.2024)]").

    Fixed-size chunking can split a table's numbers away from the heading
    that gives them meaning (e.g. "4.1. Age Limit:" ends up in one chunk,
    the "Deputy Collector ... 34" table in the next), which makes the table
    chunk look like generic numbers to BM25/embedding search. Headings are
    located from the original, unsplit text (find_headings) and matched to
    each sentence by its real character offset (_iter_sentences_with_offsets)
    — not by re-searching for an already-accumulated, whitespace-rejoined
    chunk afterward, which can silently fail to find a match at all.

    Args:
        text: Full text to chunk
        chunk_size_tokens: Target chunk size in tokens
        overlap_tokens: Overlap between chunks in tokens

    Returns:
        List of chunks with metadata
    """

    chunk_size_chars = chunk_size_tokens * CHARS_PER_TOKEN
    overlap_chars = overlap_tokens * CHARS_PER_TOKEN

    headings = find_headings(text)

    chunks = []
    chunk_headings = []
    current_chunk = ""
    current_heading = None

    for offset, sentence in _iter_sentences_with_offsets(text):
        current_heading = heading_for_offset(headings, offset)

        # Add sentence to current chunk
        if len(current_chunk) + len(sentence) < chunk_size_chars:
            current_chunk += " " + sentence if current_chunk else sentence
        else:
            # Chunk is full, save it (tagged with whatever heading is in
            # effect as of this point in the document)
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
                chunk_headings.append(current_heading)

            # Start new chunk (with overlap from previous)
            # Take last ~overlap_chars from previous chunk
            if len(current_chunk) > overlap_chars:
                current_chunk = current_chunk[-overlap_chars:] + " " + sentence
            else:
                current_chunk = sentence

    # Add final chunk
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
        chunk_headings.append(current_heading)

    tagged = []
    for chunk, heading in zip(chunks, chunk_headings):
        if heading and heading not in chunk:
            tagged.append(f"[Section: {heading}]\n{chunk}")
        else:
            tagged.append(chunk)
    return tagged

def create_chunk_metadata(chunks, source_file, page_number=None):
    """Create metadata for chunks"""

    chunk_docs = []
    for idx, chunk in enumerate(chunks):
        doc = {
            'chunk_id': f"{source_file.replace('.pdf', '')}_{idx}",
            'source_file': source_file,
            'page': page_number,
            'chunk_index': idx,
            'text': chunk,
            'tokens': estimate_tokens(chunk),
            'chars': len(chunk)
        }
        chunk_docs.append(doc)

    return chunk_docs

# MAIN CHUNKING

def chunk_all_files():
    """Process all extracted text files and create chunks"""

    print("="*70)
    print("STEP 1b: CHUNK TEXT FOR RAG")
    print("="*70)

    # Find all text files
    text_files = []
    for file in os.listdir(EXTRACTED_FOLDER):
        if file.endswith('_text.txt'):
            text_files.append(file)

    print(f"\n✓ Found {len(text_files)} text files to chunk")

    if not text_files:
        print("❌ No text files found!")
        return

    # For each chunk size, create a separate directory
    all_chunks = {size: [] for size in CHUNK_SIZES}

    source_urls = load_source_urls()
    if source_urls is None:
        print("\n(No source_urls.json found — run tnpsc_scraper.py --build-source-urls to enable [Download:] tags)")

    print(f"\nChunking with sizes: {CHUNK_SIZES} tokens\n")

    # Process each text file
    matched_files = 0
    for text_file in tqdm(text_files, desc="Chunking"):
        source_filename = text_file.replace('_text.txt', '.pdf')
        text_path = os.path.join(EXTRACTED_FOLDER, text_file)

        # Read text
        with open(text_path, 'r', encoding='utf-8') as f:
            text = f.read()

        identity = detect_document_identity(text)
        download_url = find_download_url(source_filename, text, source_urls)
        if download_url:
            matched_files += 1

        # Create chunks for each size
        for chunk_size in CHUNK_SIZES:
            chunks = chunk_text(text, chunk_size, CHUNK_OVERLAP)
            chunks = tag_chunks_with_document_identity(chunks, identity)
            chunks = tag_chunks_with_download_url(chunks, download_url)
            chunk_docs = create_chunk_metadata(chunks, source_filename)
            all_chunks[chunk_size].extend(chunk_docs)

    if source_urls is not None:
        print(f"\n✓ Matched {matched_files}/{len(text_files)} source files to a live download URL")

    # Save chunks for each size
    print("\nSaving chunks...")

    total_chunks = 0
    for chunk_size in CHUNK_SIZES:
        chunks = all_chunks[chunk_size]
        total_chunks += len(chunks)

        # Create folder
        folder = os.path.join(OUTPUT_FOLDER, f"chunks_{chunk_size}tokens")
        os.makedirs(folder, exist_ok=True)

        # Save as JSONL (one chunk per line)
        jsonl_path = os.path.join(folder, "chunks.jsonl")
        with open(jsonl_path, 'w', encoding='utf-8') as f:
            for chunk in chunks:
                f.write(json.dumps(chunk) + '\n')

        # Save summary
        summary = {
            'chunk_size_tokens': chunk_size,
            'total_chunks': len(chunks),
            'avg_tokens_per_chunk': sum(c['tokens'] for c in chunks) / len(chunks) if chunks else 0,
            'min_tokens': min((c['tokens'] for c in chunks), default=0),
            'max_tokens': max((c['tokens'] for c in chunks), default=0)
        }

        summary_path = os.path.join(folder, "summary.json")
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)

        print(f"  ✓ {chunk_size} tokens: {len(chunks)} chunks")

    # Summary
    print("\n" + "="*70)
    print("CHUNKING COMPLETE")
    print("="*70)
    print(f"\n✓ Total chunks created: {total_chunks:,}")
    print(f"✓ Output folder: {OUTPUT_FOLDER}/")
    print(f"\nChunk distributions:")

    for chunk_size in CHUNK_SIZES:
        chunks = all_chunks[chunk_size]
        avg_tokens = sum(c['tokens'] for c in chunks) / len(chunks) if chunks else 0
        print(f"  - {chunk_size} token size: {len(chunks):,} chunks (avg {avg_tokens:.0f} tokens)")

    print(f"\nNext step: Generate embeddings from chunks")
    print("="*70)

if __name__ == "__main__":
    chunk_all_files()
