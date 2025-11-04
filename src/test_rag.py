

# src/test_rag.py
from chunking import load_all_documents, chunk_text
from vectorstore import VectorStore
from llm import OllamaLLM
from rag_pipeline import RAGPipeline

TXT_FOLDER = "data/txt"
PDF_FOLDER = "data/pdf"

# Load and chunk documents
print("[INFO] Loading documents...")
documents = load_all_documents(TXT_FOLDER, PDF_FOLDER)

all_chunks = []
for doc_text, source in documents:
    all_chunks.extend(chunk_text(doc_text, source, chunk_size=100, overlap=40))

print(f"[INFO] Loaded {len(documents)} documents")
print(f"[INFO] Created {len(all_chunks)} total chunks")

# Build vectorstore
vs = VectorStore()
vs.build_index(all_chunks)

# Initialize LLM + pipeline
llm = OllamaLLM(model_name="llama3.2:1b")  # Make sure this matches your Ollama model tag
rag = RAGPipeline(vs, llm)

# === Interactive Q&A ===
print("\n[INFO] Ask me anything (type 'exit' to quit)\n")

while True:
    try:
        query = input("🔎 Question: ")
        if not query.strip():
            continue
        if query.lower() in ["exit", "quit", "q"]:
            print("👋 Exiting.")
            break

        answer = rag.answer(query)

        print("\n💡 Answer:\n", answer)

        # Check if fallback happened
        if "❌ Sorry" in answer:
            print("\n[INFO] Response was a fallback (no relevant info found).")
        else:
            print("\n[INFO] Response was based on document context.")

    except KeyboardInterrupt:
        print("\n👋 Exiting.")
        break
