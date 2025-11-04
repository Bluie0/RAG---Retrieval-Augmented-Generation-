# src/rag_pipeline.py
from vectorstore import VectorStore
from llm import OllamaLLM
import re

class RAGPipeline:
    def __init__(self, vectorstore: VectorStore, llm: OllamaLLM):
        self.vectorstore = vectorstore
        self.llm = llm
        self.chat_history = []   # store tuples of (question, answer)
        self.cache = {}          # simple in-memory cache

    def _rewrite_query(self, query: str):
        """
        Handle vague follow-up queries like 'explain more'.
        Returns (rewritten_query, top_k).
        """
        vague_triggers = ["elaborate more", "tell me more", "expand", "explain more"]
        lowered = query.strip().lower()

        if any(trigger in lowered for trigger in vague_triggers) and self.chat_history:
            # Take the last non-empty question from history
            for past_q, _ in reversed(self.chat_history):
                if past_q.strip():
                    return f"Provide more details about: {past_q}", 5

        return query, 5  # default top_k = 5

    def _clean_chunk(self, chunk: str) -> str:
        """
        Remove formatting artifacts like dots, page numbers, extra spaces.
        """
        chunk = re.sub(r"\.{2,}", " ", chunk)  # Remove sequences of dots
        chunk = re.sub(r"^\s*\d+\s*", "", chunk, flags=re.MULTILINE)  # Remove section/page numbers
        chunk = re.sub(r"\s+", " ", chunk)  # Normalize spaces
        return chunk.strip()

    def _extract_sentences(self, chunk: str, query: str, top_n: int = 3) -> str:
        """
        Extract top-n relevant sentences from a chunk without paraphrasing.
        """
        chunk = self._clean_chunk(chunk)
        sentences = re.split(r'(?<=[.!?]) +', chunk)
        query_terms = query.lower().split()

        ranked = sorted(
            sentences,
            key=lambda s: sum(1 for t in query_terms if t in s.lower()),
            reverse=True
        )

        selected = ranked[:top_n]
        cleaned = " ".join(s.strip() for s in selected if s.strip())
        return cleaned

    def answer(self, query: str, top_k: int = 5) -> str:
        # Step 0: Rewrite query if vague/follow-up
        rewritten_query, top_k = self._rewrite_query(query)

        # Step 0.5: Determine "topic key" for cache
        # Vague follow-ups reference last non-vague question
        if rewritten_query != query:
            topic_key = self.chat_history[-1][0]  # last real question
        else:
            topic_key = rewritten_query  # normal question

        # Step 1: Check cache using topic_key + rewritten_query
        cache_key = (topic_key, rewritten_query)
        if cache_key in self.cache:
            print("[CACHE HIT] Returning cached answer.")
            return self.cache[cache_key]


        # Step 2: Retrieve top-k chunks from vector store
        results = self.vectorstore.search(rewritten_query, top_k=top_k)

        print("\n[DEBUG] Retrieved results:")
        for chunk, source, score in results:
            print(f"[Source: {source} | Score: {score:.4f}] {chunk[:120]}...\n")

        if not results:
            fallback = "❌ Sorry, I couldn’t find relevant information in the provided documents."
            self.chat_history.append((query, fallback))
            self.cache[rewritten_query] = fallback
            return fallback

        # Step 3: Sort by score (high to low)
        results = sorted(results, key=lambda x: x[2], reverse=True)[:top_k]

        # Step 4: Extractive mode for definition-type queries
        if rewritten_query.lower().startswith(("what is", "define", "explain")):
            best_chunk, best_source, _ = results[0]
            best_sentences = self._extract_sentences(best_chunk, rewritten_query, top_n=3)

            prompt = f"""
Extract a concise, clean definition of the following concept from the text below.
Do not include page numbers, section numbers, or formatting artifacts.
Rules:
- You must only answer using the provided context.

Text: {best_sentences}

Definition:"""
            clean_definition = self.llm.generate(prompt).strip()

            final = f"{clean_definition}\n\n📖 Source: {best_source}"
            self.chat_history.append((query, final))
            self.cache[rewritten_query] = final
            return final

        # Step 5: Prepare context for other queries (still uses LLM)
        context = "\n\n".join([f"(From {src}) {self._clean_chunk(chunk)}" for chunk, src, _ in results])
        sources = ", ".join({src for _, src, _ in results})

        # Step 6: Strict system prompt
        prompt = f"""
You are an educational assistant for students. 
Rules:
- You must only answer using the provided context.
- Prefer quoting or paraphrasing the retrieved text directly.
- If the question is unrelated (e.g., celebrities, movies, sports), reply strictly:  
"❌ Sorry, I couldn’t find relevant information in the provided documents." 

Context:
{context}

Question: {rewritten_query}

Answer:"""

        # Step 7: Get response from LLM
        response = self.llm.generate(prompt).strip()

        # Step 8: Store final answer in history + cache
        final = f"{response}\n\n📖 Sources: {sources}"
        self.chat_history.append((query, final))
        self.cache[cache_key] = final

        return final
