# test_embeddings.py
from src.embeddings import EmbeddingModel
import numpy as np

def main():
    model = EmbeddingModel("all-MiniLM-L6-v2")

    sentences = [
        "The cat sits on the mat.",
        "A cat is sitting on a rug.",
        "The sun is shining brightly today.",
    ]

    # Compute embeddings
    embs = model.embed(sentences)

    # Compare first two sentences (similar) vs. third (different)
    sim_1_2 = model.similarity(embs[0], embs[1])
    sim_1_3 = model.similarity(embs[0], embs[2])

    print("Sentence 1:", sentences[0])
    print("Sentence 2:", sentences[1])
    print("Sentence 3:", sentences[2])
    print("\nSimilarity (1 vs 2):", sim_1_2)
    print("Similarity (1 vs 3):", sim_1_3)

if __name__ == "__main__":
    main()
