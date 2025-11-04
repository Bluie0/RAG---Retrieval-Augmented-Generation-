# src/chunking.py
from typing import List, Tuple
import os
from pypdf import PdfReader

def load_text_file(file_path: str) -> str:
    """Read plain text files."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def load_pdf_file(file_path: str) -> str:
    """Extract text from a PDF file."""
    pdf = PdfReader(file_path)
    text = ""
    for page in pdf.pages:
        text += page.extract_text() or ""  # handle empty pages
        text += "\n"
    return text

def load_all_documents(txt_folder: str, pdf_folder: str) -> List[Tuple[str, str]]:
    """
    Loads all .txt and .pdf files from given folders.
    Returns a list of (text, source_name).
    """
    docs = []

    # Load all txt files
    for filename in os.listdir(txt_folder):
        if filename.endswith(".txt"):
            path = os.path.join(txt_folder, filename)
            docs.append((load_text_file(path), filename))

    # Load all pdf files
    for filename in os.listdir(pdf_folder):
        if filename.endswith(".pdf"):
            path = os.path.join(pdf_folder, filename)
            docs.append((load_pdf_file(path), filename))

    return docs

def chunk_text(text: str, source: str, chunk_size: int = 100, overlap: int = 40) -> List[Tuple[str, str]]:
    """Splits text into overlapping chunks and keeps track of source file."""
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk = words[i:i + chunk_size]
        chunks.append((" ".join(chunk), source))
    
    return chunks
