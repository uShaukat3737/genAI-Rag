# Research Paper RAG

Assignment #3: a local retrieval-augmented generation system for answering questions about research papers with page citations.

## Setup

1. Create a virtual environment and install dependencies from `requirements.txt`.
2. Copy `.env.example` to `.env` and add your `GROQ_API_KEY`.
3. Put the PDF corpus in `data/papers/`.
4. Run `python ingest.py` to build the persistent ChromaDB index.
5. Run `streamlit run app.py` to ask questions.

Groq is used only for answer generation. Embeddings are generated locally with `all-MiniLM-L6-v2`.

## Files

- `ingest.py`: page-aware PDF extraction, chunking, embeddings, and indexing.
- `app.py`: retrieval, threshold checking, Groq answer generation, and source display.
- `evaluate.py`: precision@k evaluation from a labeled JSON file.
- `prompts.txt`: system and inference prompts submitted with the assignment.

