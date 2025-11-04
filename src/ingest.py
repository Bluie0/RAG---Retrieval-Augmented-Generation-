# src/ingest.py
import argparse
import os
from doc_loader import load_documents  # assumes doc_loader.py in src/
from vectorstore import VectorStore

def main(txt_folder, pdf_folder, out_dir, model_name):
    print("[INFO] Loading documents...")
    chunks = load_documents(txt_folder, pdf_folder)
    print(f"[INFO] Loaded {len(chunks)} chunks.")

    vs = VectorStore(model_name=model_name)
    print("[INFO] Building vector index...")
    vs.build_index(chunks)

    os.makedirs(out_dir, exist_ok=True)
    index_path = os.path.join(out_dir, "faiss_index.bin")
    metadata_path = os.path.join(out_dir, "entries.json")
    vs.save(index_path, metadata_path)
    print("[INFO] Ingestion complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--txt_folder", default="data/txt", help="Folder containing txt files")
    parser.add_argument("--pdf_folder", default="data/pdf", help="Folder containing pdf files")
    parser.add_argument("--code_folder", default="data/python", help="Folder containing code txt/py files (optional)")
    parser.add_argument("--out_dir", default="indexes", help="Output folder to save index/metadata")
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="SentenceTransformer model for embeddings")
    args = parser.parse_args()

    main(args.txt_folder, args.pdf_folder, args.out_dir, args.model)
