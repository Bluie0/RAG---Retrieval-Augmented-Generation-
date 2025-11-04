# # src/test_retrieval.py
# from chunking import load_all_documents, chunk_text
# from vectorstore import VectorStore

# TXT_FOLDER = "data/txt"
# PDF_FOLDER = "data/pdf"

# # 1. Load documents
# documents = load_all_documents(TXT_FOLDER, PDF_FOLDER)
# print(f"Loaded {len(documents)} documents")

# # 2. Chunk all documents with sources
# all_chunks = []
# for doc_text, source in documents:
#     chunks = chunk_text(doc_text, source, chunk_size=100, overlap=20)
#     all_chunks.extend(chunks)

# print(f"Created {len(all_chunks)} total chunks")

# # 3. Build FAISS index
# vs = VectorStore()
# vs.build_index(all_chunks)

# # 4. Test query
# query = "java is better or python is better?"
# results = vs.search(query, top_k=3)

# print("\n🔎 Retrieval Results:")
# for chunk, source, dist in results:
#     print(f"\n[Source: {source} | Distance: {dist:.4f}]\n{chunk}")


# src/test_retrieval.py
from chunking import load_all_documents, chunk_text
from vectorstore import VectorStore

TXT_FOLDER = "data/txt"
PDF_FOLDER = "data/pdf"

if __name__ == "__main__":
    # 1. Load documents
    documents = load_all_documents(TXT_FOLDER, PDF_FOLDER)
    print(f"[INFO] Loaded {len(documents)} documents")

    # 2. Chunk all documents with sources
    all_chunks = []
    for doc_text, source in documents:
        chunks = chunk_text(doc_text, source, chunk_size=100, overlap=20)
        all_chunks.extend(chunks)
        print(f"[INFO] {len(chunks)} chunks created from {source}")

    print(f"[INFO] Created {len(all_chunks)} total chunks across all documents")

    # 3. Build FAISS index
    vs = VectorStore()
    vs.build_index(all_chunks)

    # 4. Test query
    query = "explain about java?"
    results = vs.search(query, top_k=3)

    # 5. Sort results by similarity (highest first)
    results_sorted = sorted(results, key=lambda x: x[2], reverse=True)

    print("\n🔎 Retrieval Results (sorted by relevance):")
    for chunk, source, dist in results_sorted:
        print(f"\n[Source: {source} | Score: {dist:.4f}]\n{chunk}")
