# src/embeddings.py
from sentence_transformers import SentenceTransformer
import numpy as np

class EmbeddingModel:
    def __init__(self, model_name="all-MiniLM-L6-v2", device="cpu"):
        """
        Wrapper around sentence-transformers embedding model.
        """
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts, batch_size=32):
        """
        Compute L2-normalized embeddings for a list of texts.
        Returns numpy array of shape (len(texts), dim).
        """
        embs = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        # Normalize embeddings for cosine similarity
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        embs = embs / norms
        return embs

    def similarity(self, emb1, emb2):
        """
        Cosine similarity between two embeddings.
        """
        return float(np.dot(emb1, emb2))
