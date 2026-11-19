"""Streamlit interface for the research-paper RAG system."""

from __future__ import annotations

import os
from pathlib import Path

import chromadb
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_K = 4
SIMILARITY_THRESHOLD = 0.35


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


st.title("Research Paper RAG")
question = st.text_input("Ask a question about the indexed research papers")
if st.button("Ask") and question:
    try:
        chunks = retrieve(question)
        if not chunks or chunks[0]["similarity"] < SIMILARITY_THRESHOLD:
            st.warning("I don't have that information.")
        else:
            st.subheader("Answer")
            st.write(answer(question, chunks))
            with st.expander("Sources (page refs)"):
                for chunk in chunks:
                    st.markdown(f"**{chunk['metadata']['source']} — page {chunk['metadata']['page']}** (similarity {chunk['similarity']:.3f})")
                    st.caption(chunk["text"])
    except Exception as exc:
        st.error(f"Setup error: {exc}")

