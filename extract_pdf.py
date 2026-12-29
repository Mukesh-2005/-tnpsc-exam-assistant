
"""
STEP 1: Extract & Clean Text from TNPSC PDFs

This script:
1. Reads all PDFs from the TNPSC folder
2. Extracts text + tables
3. Cleans noise (footers, page numbers, extra whitespace)
4. Saves as structured text files

"""

import os
import pdfplumber
import re
from pathlib import Path
from tqdm import tqdm
import json
from dotenv import load_dotenv

load_dotenv()

# CONFIGURATION

PDF_FOLDER = os.getenv("TNPSC_PDF_FOLDER", "./pdfs")  # folder of downloaded TNPSC PDFs; set TNPSC_PDF_FOLDER in .env to override
OUTPUT_FOLDER = "./extracted_text"  # Where to save cleaned text

# Create output folder if it doesn't exist
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# TEXT CLEANING FUNCTIONS

def remove_page_numbers(text):
    """Remove page numbers (e.g., '- 1 -', 'Page 5', etc.)"""
    # Pattern: "- N -" or "Page N" or just numbers at end of lines
    text = re.sub(r'^\s*-?\s*\d+\s*-?\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'Page\s+\d+', '', text, flags=re.IGNORECASE)
    return text

def remove_footers_headers(text):
    """Remove common footer/header patterns"""
    lines = text.split('\n')
    cleaned = []
    
    for line in lines:
        # Skip lines that look like footers
        # (usually very short, repeated, or just symbols)
        if line.strip() == '':
            cleaned.append(line)
        elif len(line.strip()) < 3 and not line.strip().isalnum():
            # Skip if it's just symbols or very short
            continue
        elif any(x in line for x in ['©', '™', '®', 'Page', 'Copyright']):
            # Skip copyright/footer lines
            continue
        else:
            cleaned.append(line)
    
    return '\n'.join(cleaned)

def clean_whitespace(text):
    """Clean excessive whitespace"""
    # Remove multiple spaces
    text = re.sub(r'  +', ' ', text)
    
    # Remove multiple newlines (keep max 2)
    text = re.sub(r'\n\n\n+', '\n\n', text)
    
    # Remove trailing whitespace from lines
    lines = [line.rstrip() for line in text.split('\n')]
    text = '\n'.join(lines)
    
    return text.strip()

def clean_text(text):
    """Apply all cleaning functions"""
    text = remove_page_numbers(text)
    text = remove_footers_headers(text)
    text = clean_whitespace(text)
    return text

def render_table(table):
    """
    Render a pdfplumber table (list of rows, each a list of cell strings/None)
    as a readable row-per-line block, e.g.:
        Deputy Collector | Minimum Age: (blank) | Maximum Age: 34
    This keeps column headers attached to their values, which plain
    page.extract_text() loses for multi-column tables.
    """
    rows = []
    for row in table:
        cells = [str(c).strip().replace('\n', ' ') if c is not None else '' for c in row]
        if any(cells):
            rows.append(' | '.join(cells))
    if not rows:
        return ''
    return '[TABLE]\n' + '\n'.join(rows) + '\n[/TABLE]'

def is_degenerate_table(table):
    """
    pdfplumber frequently mis-splits one visual table (with wrapped/merged
    header cells) into several fragments — e.g. a "Ex-Servicemen" header cell
    detected as its own separate 3-row, single-column "table": [['Ex-'],
    ['Service'], ['men']]. These fragments carry no relational information of
    their own (whatever they say is already inside a real cell of another
    detected table on the page) and just repeat a phrase a few times, which
    inflates keyword-search relevance for chunks that have nothing to do with
    the query. A table where every row has at most one non-empty cell is
    such a fragment, not real tabular data.
    """
    for row in table:
        non_empty = sum(1 for c in row if c is not None and str(c).strip())
        if non_empty > 1:
            return False
    return True

# MAIN EXTRACTION

def extract_from_pdf(pdf_path):
    """Extract text from a single PDF file"""
    
    extracted = {
        'filename': os.path.basename(pdf_path),
        'pages': [],
        'tables': [],
        'total_text': ''
    }
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            # Extract from each page
            for page_num, page in enumerate(pdf.pages, 1):
                # Extract text
                text = page.extract_text()
                if text:
                    text = clean_text(text)

                # Extract tables (if any) and render them as readable, column-labeled blocks
                # so numeric values (e.g. "Maximum Age: 34") aren't lost when extract_text()
                # flattens a multi-column table into ambiguous plain text.
                tables = page.extract_tables()
                table_blocks = []
                if tables:
                    for table_idx, table in enumerate(tables):
                        extracted['tables'].append({
                            'page': page_num,
                            'table_index': table_idx,
                            'data': table
                        })
                        if is_degenerate_table(table):
                            continue
                        rendered = render_table(table)
                        if rendered and rendered not in table_blocks:
                            table_blocks.append(rendered)

                page_text = text or ''
                if table_blocks:
                    page_text = (page_text + '\n\n' + '\n\n'.join(table_blocks)).strip()

                if page_text:
                    extracted['pages'].append({
                        'page': page_num,
                        'text': page_text
                    })
                    extracted['total_text'] += f"\n\n--- Page {page_num} ---\n\n{page_text}"
    
    except Exception as e:
        print(f"  ❌ Error reading {pdf_path}: {e}")
        return None
    
    return extracted

def save_extracted_text(extracted, output_folder):
    """Save extracted text to files"""
    
    if not extracted:
        return
    
    filename = extracted['filename']
    base_name = filename.replace('.pdf', '')
    
    # Save main text file
    text_file = os.path.join(output_folder, f"{base_name}_text.txt")
    with open(text_file, 'w', encoding='utf-8') as f:
        f.write(extracted['total_text'])
    
    # Save metadata (page breakdown)
    metadata_file = os.path.join(output_folder, f"{base_name}_metadata.json")
    metadata = {
        'filename': filename,
        'total_pages': len(extracted['pages']),
        'total_tables': len(extracted['tables']),
        'total_chars': len(extracted['total_text'])
    }
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

# PROCESS ALL PDFs

def main():
    print("="*70)
    print("STEP 1: EXTRACT & CLEAN TEXT FROM TNPSC PDFs")
    print("="*70)
    
    # Find all PDFs
    pdf_files = []
    for root, dirs, files in os.walk(PDF_FOLDER):
        for file in files:
            if file.endswith('.pdf'):
                pdf_files.append(os.path.join(root, file))
    
    print(f"\n✓ Found {len(pdf_files)} PDF files")
    
    if not pdf_files:
        print("❌ No PDFs found! Check PDF_FOLDER path.")
        return
    
    # Process each PDF
    successful = 0
    failed = 0
    total_chars = 0
    
    print(f"\nProcessing PDFs...\n")
    
    for pdf_path in tqdm(pdf_files, desc="Extracting"):
        # Extract
        extracted = extract_from_pdf(pdf_path)
        
        if extracted:
            # Save
            save_extracted_text(extracted, OUTPUT_FOLDER)
            successful += 1
            total_chars += len(extracted['total_text'])
        else:
            failed += 1
    
    # Summary
    print("\n" + "="*70)
    print("EXTRACTION COMPLETE")
    print("="*70)
    print(f"\n✓ Successfully extracted: {successful} PDFs")
    print(f"❌ Failed: {failed} PDFs")
    print(f"✓ Total text: {total_chars:,} characters")
    print(f"✓ Output folder: {OUTPUT_FOLDER}/")
    print(f"\nNext step: Review extracted text files (check for quality)")
    print("="*70)

if __name__ == "__main__":
    main()