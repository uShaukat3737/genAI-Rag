# Research Paper RAG

Retrieval-Augmented Generation system for answering questions about research papers with page-level citations. This is the Generative AI Assignment #3 implementation.

## What the app does

The app indexes the three papers in `data/papers/`, retrieves the most relevant chunks for a question, and asks a Groq-hosted language model to answer using only those chunks. Each answer is grounded with paper and page references. Questions with weak retrieval scores are rejected instead of being answered from general knowledge.

## Application flow

```mermaid
flowchart TD
    A[PDF corpus] --> B[Extract text page by page]
    B --> C[Chunk text with overlap]
    C --> D[Local sentence-transformer embeddings]
    D --> E[(Persistent ChromaDB index)]
    Q[User question] --> F[Embed query locally]
    F --> G[Cosine-similarity retrieval]
    E --> G
    G --> H{Best score above threshold?}
    H -- No --> I[Return: I don't have that information.]
    H -- Yes --> J[Build grounded prompt with page metadata]
    J --> K[Groq chat model]
    K --> L[Answer with page citations]
    G --> M[Show source chunks in the UI]
```

## Papers included

- `LLM Agent Security.pdf`
- `Physical AI.pdf`
- `Rethinking software engineering in the era of foundation models.pdf`

## Setup in VS Code

Open the project in VS Code and use its PowerShell terminal:

```powershell
cd "C:\Users\PC\Documents\projects\genAI-Rag"
& "C:\Users\PC\AppData\Local\Programs\Python\Python313\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Groq key:

```env
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

The actual `.env` file is ignored by Git. Never commit the key.

## Build the index

The first run downloads the local `all-MiniLM-L6-v2` embedding model. If Hugging Face downloads stall on Windows, use direct-download mode:

```powershell
$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HUB_ENABLE_HF_TRANSFER = "0"
python ingest.py --pdf-dir data\papers --db-dir chroma_db
```

The command creates the local `chroma_db/` directory. It is ignored by Git and can be rebuilt at any time.

## Run the interface

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

## Using the interface

### 1. Choose a sample prompt or write your own

The home screen contains sample prompt cards. Clicking one fills the question box so the app can be demonstrated quickly.

![Research Paper RAG home screen](docs/screenshots/01-home.png)

### 2. Ask the question

Click `Ask the research assistant`. The app embeds the question, retrieves the configured number of chunks, checks the similarity threshold, and sends the grounded context to Groq.

![Sample prompt selected](docs/screenshots/02-sample-prompt.png)

### 3. Inspect the answer and sources

The answer panel contains page citations. Expand `Sources` to inspect the retrieved text, source filename, page number, and similarity score.

![Answer and page-cited sources](docs/screenshots/03-answer-sources.png)

The sidebar exposes the two retrieval settings used in the assignment:

- `k`: number of chunks retrieved
- `Minimum similarity`: rejection threshold for weak matches

### 4. Demonstrate grounding and refusal behavior

For the evaluator, demonstrate both supported and unsupported questions:

- Supported: `What are the main security risks of LLM agents?`
- Scope check: `What are you aware of?` This reports only the three indexed papers.
- Unsupported: `What is the capital of France?` This should return `I don't have that information.` when the retrieved similarity is below the threshold.

The answer prompt also forbids outside knowledge, unsupported claims, and HTML output. Every factual answer must carry a paper and page citation.

## Evaluation

Create a JSON file containing questions and the pages that should be relevant:

```json
[
  {
    "question": "What are the main security risks of LLM agents?",
    "relevant_pages": [
      {"source": "LLM Agent Security.pdf", "page": 4}
    ]
  }
]
```

Then calculate mean precision@k:

```powershell
python evaluate.py evaluation.json -k 4
```

## Project files

- `ingest.py`: page-aware PDF extraction, chunking, local embeddings, and ChromaDB indexing.
- `app.py`: Streamlit UI, retrieval, threshold checking, Groq generation, and source display.
- `evaluate.py`: precision@k calculation from labeled questions.
- `prompts.txt`: system and inference prompts.
- `data/papers/`: research-paper corpus.
- `docs/screenshots/`: screenshots used in the submission walkthrough.
- `report/assignment3_note.pdf`: the required 1-2 page assignment note.

## Troubleshooting

### Groq model not found

Use a model available to your Groq project, for example:

```env
GROQ_MODEL=openai/gpt-oss-20b
```

The application also falls back from the old `llama-3.3-70b-versatile` setting to `openai/gpt-oss-20b`.

### Missing ChromaDB collection

Run the index command again before starting Streamlit:

```powershell
python ingest.py --pdf-dir data\papers --db-dir chroma_db
```
