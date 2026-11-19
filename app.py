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

SAMPLE_PROMPTS = [
    "What are the main security risks of LLM agents?",
    "How does Physical AI connect perception and action?",
    "How are foundation models changing software engineering?",
    "What safeguards are recommended for agentic systems?",
]

st.set_page_config(page_title="Research Paper RAG", page_icon="◈", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #f7f8fc; }
    .block-container { max-width: 1180px; padding-top: 2.2rem; }
    .hero { background: linear-gradient(135deg, #172554 0%, #312e81 100%); color: white;
            padding: 2.1rem 2.3rem; border-radius: 22px; margin-bottom: 1.2rem;
            box-shadow: 0 12px 30px rgba(30, 41, 99, .18); }
    .hero h1 { margin: 0 0 .35rem 0; font-size: 2.15rem; }
    .hero p { margin: 0; color: #dbeafe; font-size: 1.03rem; }
    .eyebrow { text-transform: uppercase; letter-spacing: .14em; font-size: .72rem;
               font-weight: 700; color: #a5b4fc; margin-bottom: .6rem; }
    .prompt-label { color: #475569; font-weight: 700; margin: .8rem 0 .45rem; }
    div.stButton > button { border-radius: 12px; border: 1px solid #dbe3f0; min-height: 3rem;
                            background: white; color: #1e293b; text-align: left; }
    div.stButton > button:hover { border-color: #6366f1; color: #3730a3; }
    [data-testid="stMetric"] { background: white; border: 1px solid #e2e8f0;
                                 padding: .8rem; border-radius: 14px; }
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
    response = groq.chat.completions.create(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        messages=[
            {"role": "system", "content": open("prompts.txt", encoding="utf-8").read()},
            {"role": "user", "content": f"Question: {question}\n\nRetrieved context:\n{context}"},
        ],
        temperature=0,
    )
    return response.choices[0].message.content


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
    st.markdown("## Retrieval settings")
    k = st.slider("Chunks to retrieve (k)", min_value=2, max_value=8, value=DEFAULT_K)
    threshold = st.slider("Minimum similarity", min_value=0.10, max_value=0.90, value=DEFAULT_THRESHOLD, step=0.05)
    st.divider()
    st.caption(f"Embedding model: `{EMBEDDING_MODEL}`")
    st.caption(f"Generation model: `{os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile')}`")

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
        with st.spinner("Searching the papers and drafting a cited answer..."):
            chunks = retrieve(question.strip(), k=k)
        if not chunks or chunks[0]["similarity"] < threshold:
            st.warning("I don't have that information.")
        else:
            st.markdown("### Answer")
            st.markdown(answer(question.strip(), chunks))
            with st.expander(f"Sources · {len(chunks)} retrieved chunks", expanded=True):
                for chunk in chunks:
                    st.markdown(f"**{chunk['metadata']['source']} · page {chunk['metadata']['page']}** · similarity `{chunk['similarity']:.3f}`")
                    st.caption(chunk["text"])
    except Exception as exc:
        st.error(f"Setup error: {exc}")
elif ask:
    st.info("Enter a question or choose one of the sample prompts above.")

