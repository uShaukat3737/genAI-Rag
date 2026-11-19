"""Streamlit interface for the research-paper RAG system."""

from __future__ import annotations

import os

import chromadb
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_K = 4
DEFAULT_THRESHOLD = 0.35
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"

SAMPLE_PROMPTS = [
    "What are the main security risks of LLM agents?",
    "How does Physical AI connect perception and action?",
    "How are foundation models changing software engineering?",
    "What safeguards are recommended for agentic systems?",
]
META_QUESTIONS = (
    "what are you aware of",
    "what do you know",
    "what can you answer",
    "what is your knowledge",
)
CORPUS_SCOPE = (
    "I can answer only from the indexed research papers: "
    "LLM Agent Security, Physical AI, and Rethinking Software Engineering in the Era of Foundation Models."
)

st.set_page_config(page_title="Research Paper RAG", page_icon="◈", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #f7f8fc; color: #334155; }
    .block-container { max-width: 1180px; padding-top: 2.2rem; }
    [data-testid="stSidebar"] { background: #eef1f7; border-right: 1px solid #e4e8f0; }
    [data-testid="stSidebar"] * { color: #334155; }
    .hero { background: #eef0ff; color: #293056; padding: 1.75rem 2.1rem;
            border: 1px solid #dfe3fb; border-radius: 18px; margin-bottom: 1.2rem; }
    .hero h1 { margin: 0 0 .35rem 0; font-size: 2.05rem; color: #293056; }
    .hero p { margin: 0; color: #58627d; font-size: 1.03rem; }
    .eyebrow { text-transform: uppercase; letter-spacing: .12em; font-size: .7rem;
               font-weight: 700; color: #7168b5; margin-bottom: .55rem; }
    .prompt-label { color: #59657d; font-weight: 700; margin: .8rem 0 .45rem; }
    div.stButton > button { border-radius: 11px; border: 1px solid #d9deeb; min-height: 2.8rem;
                            background: #ffffff; color: #39445d; text-align: left;
                            box-shadow: 0 1px 2px rgba(51, 65, 85, .04); }
    div.stButton > button:hover { border-color: #a9a4e8; background: #fafaff; color: #4f46a5; }
    div.stButton > button[kind="primary"] { background: #6d68b5; color: #ffffff;
                                              border-color: #6d68b5; text-align: center; }
    div.stButton > button[kind="primary"]:hover { background: #5d589f; border-color: #5d589f; }
    [data-testid="stMetric"] { background: #ffffff; border: 1px solid #e4e8f0;
                                 padding: .8rem; border-radius: 14px; box-shadow: none; }
    [data-testid="stTextArea"] textarea { background: #ffffff; color: #334155;
                                           border: 1px solid #d9deeb; border-radius: 12px; }
    [data-testid="stTextArea"] textarea:focus { border-color: #9d98df; box-shadow: 0 0 0 1px #9d98df; }
    [data-testid="stExpander"] { background: #ffffff; border: 1px solid #e4e8f0; border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def resources():
    load_dotenv()
    model = SentenceTransformer(EMBEDDING_MODEL)
    collection = chromadb.PersistentClient(path="chroma_db").get_collection("research_papers")
    return model, collection, Groq(api_key=os.environ["GROQ_API_KEY"])


def retrieve(question: str, k: int = DEFAULT_K):
    model, collection, _ = resources()
    result = collection.query(query_embeddings=[model.encode(question).tolist()], n_results=k)
    items = []
    for document, metadata, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        items.append({"text": document, "metadata": metadata, "similarity": 1 - distance})
    return items


def answer(question: str, chunks: list[dict]) -> str:
    _, _, groq = resources()
    context = "\n\n".join(f"[{c['metadata']['source']}, p. {c['metadata']['page']}]\n{c['text']}" for c in chunks)
    model_name = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    # llama-3.3-70b-versatile may still be present in older .env files but is
    # not available to every Groq project. Use the broadly available model.
    if model_name == "llama-3.3-70b-versatile":
        model_name = DEFAULT_GROQ_MODEL
    response = groq.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": open("prompts.txt", encoding="utf-8").read()},
            {"role": "user", "content": f"Question: {question}\n\nRetrieved context:\n{context}"},
        ],
        temperature=0,
    )
    return response.choices[0].message.content


def effective_model() -> str:
    configured = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    return DEFAULT_GROQ_MODEL if configured == "llama-3.3-70b-versatile" else configured


@st.cache_data
def corpus_count() -> int:
    try:
        return resources()[1].count()
    except Exception:
        return 0


st.markdown(
    '<div class="hero"><div class="eyebrow">Generative AI · Assignment #3</div>'
    '<h1>Research Paper RAG</h1>'
    '<p>Ask grounded questions across the indexed papers and inspect every page citation.</p></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## RAG controls")
    st.caption("Tune retrieval before asking a question.")
    k = st.slider("Chunks to retrieve (k)", min_value=2, max_value=8, value=DEFAULT_K)
    threshold = st.slider("Minimum similarity", min_value=0.10, max_value=0.90, value=DEFAULT_THRESHOLD, step=0.05)
    st.divider()
    st.markdown("### System info")
    st.caption("Corpus: 3 research papers")
    st.caption(f"Indexed chunks: {corpus_count()}")
    st.caption(f"Embeddings: `{EMBEDDING_MODEL}`")
    st.caption(f"Answer model: `{effective_model()}`")
    st.caption("Store: local ChromaDB")

left, right = st.columns([3, 1])
with left:
    st.markdown('<div class="prompt-label">Try a sample prompt</div>', unsafe_allow_html=True)
    prompt_cols = st.columns(2)
    for index, prompt in enumerate(SAMPLE_PROMPTS):
        with prompt_cols[index % 2]:
            if st.button(prompt, key=f"sample_{index}", use_container_width=True):
                st.session_state.question = prompt

with right:
    st.metric("Indexed chunks", corpus_count())
    st.caption("Page-aware retrieval")

question = st.text_area(
    "Your question",
    key="question",
    height=90,
    placeholder="Ask about the research papers...",
    label_visibility="visible",
)
ask = st.button("Ask the research assistant", type="primary", use_container_width=True)

if ask and question.strip():
    try:
        normalized_question = question.strip().lower()
        if any(phrase in normalized_question for phrase in META_QUESTIONS):
            st.markdown("### Answer")
            st.info(CORPUS_SCOPE)
            st.caption("This response describes the app's source scope; it does not use outside knowledge.")
            st.stop()
        with st.spinner("Searching the papers and drafting a cited answer..."):
            chunks = retrieve(question.strip(), k=k)
        if not chunks or chunks[0]["similarity"] < threshold:
            st.warning("I don't have that information.")
        else:
            st.markdown("### Answer")
            generated_answer = answer(question.strip(), chunks).replace("<br>", "\n")
            st.markdown(generated_answer)
            with st.expander(f"Sources · {len(chunks)} retrieved chunks", expanded=True):
                for chunk in chunks:
                    st.markdown(f"**{chunk['metadata']['source']} · page {chunk['metadata']['page']}** · similarity `{chunk['similarity']:.3f}`")
                    st.caption(chunk["text"])
    except Exception as exc:
        st.error(f"Setup error: {exc}")
elif ask:
    st.info("Enter a question or choose one of the sample prompts above.")

