from vectorstore import VectorStore
from doc_loader import load_documents

if __name__ == "__main__":
    txt_folder = "data/txt"
    pdf_folder = "data/pdf"

    doc_entries = load_documents(txt_folder, pdf_folder)

    vs = VectorStore()
    vs.build_index(doc_entries)

    print(f"✅ Built FAISS index with {len(doc_entries)} entries (txt + pdf)")
