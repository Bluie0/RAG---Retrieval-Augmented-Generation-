# src/app.py
import streamlit as st
from chunking import load_all_documents, chunk_text
from vectorstore import VectorStore
from llm import OllamaLLM
from rag_pipeline import RAGPipeline

# ---------- Page config ----------
st.set_page_config(page_title="RAG Q&A Assistant", page_icon="📘", layout="wide")

# ---------- Pipeline initialization ----------
@st.cache_resource
def initialize_pipeline(txt_folder: str = "data/txt", pdf_folder: str = "data/pdf"):
    documents = load_all_documents(txt_folder, pdf_folder)

    all_chunks = []
    for doc_text, source in documents:
        all_chunks.extend(chunk_text(doc_text, source, chunk_size=100, overlap=40))

    vs = VectorStore()
    vs.build_index(all_chunks)

    llm = OllamaLLM(model_name="llama3.2:1b")
    rag = RAGPipeline(vs, llm)
    return rag

rag = initialize_pipeline()

# ---------- Sidebar ----------
st.sidebar.header("Settings")
top_k = st.sidebar.slider("Top-K (retrieval)", min_value=1, max_value=10, value=5, step=1)
clear_history_btn = st.sidebar.button("Clear chat history")

# ---------- Page header ----------
st.title("💡 RAG Q&A Assistant")
# st.write("Ask questions based on the documents in `data/txt` and `data/pdf`.")

# ---------- Session state ----------
if "history" not in st.session_state:
    st.session_state.history = []

if clear_history_btn:
    st.session_state.history = []

# ---------- Layout ----------
chat_col, _ = st.columns([3, 1])  # Removed sources column

with chat_col:
    st.subheader("Conversation")
    user_query = st.chat_input("Type your question and press Enter...")

    if user_query:
        st.session_state.history.append({"role": "user", "content": user_query})
        answer = rag.answer(user_query, top_k=top_k)
        # Remove any lines starting with "📖" (source info)
        lines = answer.split("\n")
        display_lines = [line for line in lines if not line.strip().startswith("📖")]
        display_answer = "\n".join(display_lines).strip()
        st.session_state.history.append({"role": "assistant", "content":  display_answer})

# 🔥 Show most recent Q&A first (latest question before answer)
for i in range(len(st.session_state.history) - 2, -1, -2):
    user_msg = st.session_state.history[i]
    assistant_msg = st.session_state.history[i + 1]

    with st.chat_message("user"):
        st.write(user_msg["content"])

    with st.chat_message("assistant"):
        st.markdown(assistant_msg["content"])  # ✅ No scrollbar

st.markdown(
    "<small>Note: answers are produced by your local Ollama model and the documents indexed in this project.</small>",
    unsafe_allow_html=True,
)
