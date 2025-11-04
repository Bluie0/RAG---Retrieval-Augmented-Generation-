from src.chunking import load_all_documents, chunk_text

if __name__ == "__main__":
    # ✅ Change these to your actual folders
    txt_folder = "data/txt"
    pdf_folder = "data/pdf"

    # 1. Load documents
    documents = load_all_documents(txt_folder, pdf_folder)
    print(f"[INFO] Loaded {len(documents)} documents")

    # 2. Chunk all documents with sources
    all_chunks = []
    for doc_text, source in documents:
        chunks = chunk_text(doc_text, source, chunk_size=100, overlap=40)
        all_chunks.extend(chunks)
        print(f"[INFO] {len(chunks)} chunks created from {source}")

    # 3. Print total
    print(f"[INFO] Created {len(all_chunks)} total chunks across all documents")
