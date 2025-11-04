# src/doc_loader.py
import os
import pymupdf as fitz  # PyMuPDF

import re

def clean_text(text: str) -> str:
    """
    Clean noisy text:
    - Remove duplicate consecutive words (e.g., "method method method" → "method")
    - Normalize whitespace
    """
    text = re.sub(r'\b(\w+)( \1\b)+', r'\1', text)  # collapse duplicates
    text = re.sub(r'\s+', ' ', text).strip()        # normalize spaces
    return text


def load_txts_line_level(txt_folder: str):
    """
    Extracts each line from TXT files with line metadata.
    Cleans each line using clean_text().
    Returns a list of (content, source_with_line).
    """
    entries = []
    for filename in os.listdir(txt_folder):
        if filename.endswith(".txt"):
            txt_path = os.path.join(txt_folder, filename)
            with open(txt_path, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, start=1):
                    line = clean_text(line.strip())
                    if line:  # skip empty lines
                        source = f"{filename} (Line {line_num})"
                        entries.append((line, source))
    return entries


def load_pdfs_line_level(pdf_folder: str):
    """
    Extracts each line from PDFs with page + line metadata.
    Cleans each line using clean_text().
    Returns a list of (content, source_with_page_line).
    """
    entries = []
    for filename in os.listdir(pdf_folder):
        if filename.endswith(".pdf"):
            pdf_path = os.path.join(pdf_folder, filename)
            doc = fitz.open(pdf_path)

            for page_num, page in enumerate(doc, start=1):
                text = page.get_text("text")
                for line_num, line in enumerate(text.split("\n"), start=1):
                    line = clean_text(line.strip())
                    if line:
                        source = f"{filename} (Page {page_num}, Line {line_num})"
                        entries.append((line, source))
    return entries


def load_documents(txt_folder: str, pdf_folder: str):
    """
    Loads both TXT and PDF documents line-level.
    Cleans each line.
    Returns a single combined list of (content, source).
    """
    txt_entries = load_txts_line_level(txt_folder)
    pdf_entries = load_pdfs_line_level(pdf_folder)
    return txt_entries + pdf_entries


