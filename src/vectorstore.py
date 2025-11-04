# src/vectorstore.py
import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class VectorStore:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.entries = []  # list of (text, source)

    def build_index(self, chunk_entries):
        """
        chunk_entries: list of (chunk_text, source)
        Build FAISS index (IndexFlatIP) using normalized embeddings (cosine sim).
        """
        if not chunk_entries:
            raise ValueError("No chunks to index.")

        self.entries = chunk_entries
        texts = [c[0] for c in chunk_entries]

        # Create embeddings (normalized so inner product ≈ cosine)
        embeddings = self.model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        ).astype('float32')

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # inner product
        self.index.add(embeddings)
        print(f"[INFO] Built FAISS index with {len(texts)} vectors (dim={dimension}).")

    def save(self, index_path: str, metadata_path: str):
        """
        Persist the FAISS index and entries metadata.
        - index_path: file path e.g. 'indexes/faiss_index.bin'
        - metadata_path: JSON file path e.g. 'indexes/entries.json'
        """
        os.makedirs(os.path.dirname(index_path) or ".", exist_ok=True)
        # Save FAISS index
        if self.index is None:
            raise ValueError("Index not built - nothing to save.")
        faiss.write_index(self.index, index_path)
        # Save entries
        meta = [{"text": t, "source": s} for t, s in self.entries]
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Saved index to {index_path} and metadata to {metadata_path}.")

    def load(self, index_path: str, metadata_path: str):
        """
        Load FAISS index and metadata into this VectorStore.
        """
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index file not found: {index_path}")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        self.index = faiss.read_index(index_path)
        with open(metadata_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.entries = [(m["text"], m["source"]) for m in meta]
        print(f"[INFO] Loaded FAISS index from {index_path} with {len(self.entries)} entries.")

    def search(self, query, top_k=5, min_score: float = 0.0):
        """
        Search the index and return list of (text, source, score).
        - top_k: number of candidates to return
        - min_score: filter out results below this score (inner product)
        """
        if self.index is None:
            raise ValueError("FAISS index is not loaded or built. Call build_index() or load().")

        q_emb = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype('float32')
        scores, indices = self.index.search(q_emb, top_k)
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:
                continue
            if float(score) < min_score:
                continue
            text, source = self.entries[idx]
            results.append((text, source, float(score)))
        return results

    def count(self):
        return len(self.entries)
