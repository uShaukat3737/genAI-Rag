"""Extract, chunk, embed, and persist the research-paper corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

CHUNK_WORDS = 600
OVERLAP_WORDS = 120
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def chunk_page(text: str, chunk_words: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_words - overlap)
    return [" ".join(words[i : i + chunk_words]) for i in range(0, len(words), step)]


def build_index(pdf_dir: Path, db_dir: Path) -> int:
    model = SentenceTransformer(EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection("research_papers")
    total = 0

    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for chunk_number, chunk in enumerate(chunk_page(text), start=1):
                chunk_id = f"{pdf_path.stem}-p{page_number}-c{chunk_number}"
                collection.upsert(
                    ids=[chunk_id],
                    documents=[chunk],
                    embeddings=[model.encode(chunk).tolist()],
                    metadatas=[{"source": pdf_path.name, "page": page_number}],
                )
                total += 1
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/papers"))
    parser.add_argument("--db-dir", type=Path, default=Path("chroma_db"))
    args = parser.parse_args()
    print(f"Indexed {build_index(args.pdf_dir, args.db_dir)} chunks.")

