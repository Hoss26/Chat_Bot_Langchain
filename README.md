# Tableau Course Q&A Chatbot (RAG with LangChain)

A Retrieval-Augmented Generation (RAG) chatbot that answers student questions about an *Introduction to Tableau* course. It ingests the course transcript from a PDF, cleans it with an LLM, indexes it in a vector database, and answers questions using **only** the retrieved course content, citing the section and lecture the answer came from.

---

## Table of Contents

- [Features](#features)
- [How It Works](#how-it-works)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [License](#license)

---

## Features

- **PDF ingestion** of the full course transcript.
- **LLM-based transcript cleanup**: paragraph splitting, punctuation fixes and correction of mistranscribed words (for example "tableaux" to "Tableau").
- **Structure-aware chunking** using Markdown headers, so every chunk keeps its section and lecture titles as metadata.
- **Semantic search** with local `sentence-transformers` embeddings stored in a persistent **Chroma** vector store.
- **MMR retrieval** (Maximal Marginal Relevance) for relevant but non-redundant context.
- **Grounded answers**: the model is instructed to answer only from the provided context and to list its sources.
- **Streaming responses** through LangChain Expression Language (LCEL).

---

## How It Works

```
Introduction_to_Tableau.pdf
        |
        v
  PyPDFLoader  --->  concatenate pages
        |
        v
  MarkdownHeaderTextSplitter   (# Section Title, ## Lecture Title)
        |
        v
  LLM formatting chain (Groq)  --->  cleaned transcript chunks
        |
        v
  TokenTextSplitter (500 tokens, 50 overlap)
        |
        v
  HuggingFace embeddings  --->  Chroma vector store (persisted)
                                      |
Student question  --->  prompt  --->  MMR retriever (k=2)
                                      |
                                      v
                          format_context (adds titles)
                                      |
                                      v
                          chat prompt  --->  LLM  --->  answer + resources
```

### Question format

Each student question has three parts, combined into one search query:

| Field | Description |
|-------|-------------|
| `question_lecture` | The lecture the question refers to |
| `question_title` | Short title of the question |
| `question_body` | Full question text |

---

## Tech Stack

| Component | Choice |
|-----------|--------|
| Orchestration | LangChain (LCEL) |
| LLM | `openai/gpt-oss-20b` via Groq (`langchain-groq`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (`langchain-huggingface`) |
| Vector store | Chroma (`langchain-chroma`) |
| PDF loading | `PyPDFLoader` (`langchain-community`) |
| Text splitting | `MarkdownHeaderTextSplitter`, `TokenTextSplitter` (`langchain-text-splitters`) |
| Environment | Python 3.14, Jupyter Notebook, WSL |

---

## Project Structure

```
Chatbot_Langchain/
├── Introduction_to_Tableau.pdf   # Source course transcript
├── notebook.ipynb                # Ingestion + RAG pipeline (name may differ)
├── intro-to-tableau/             # Persisted Chroma vector store (generated)
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.12+ (developed on 3.14)
- A free [Groq API key](https://console.groq.com/keys)
- About 2 GB of free disk space (CPU-only PyTorch is enough)

### Installation

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd Chatbot_Langchain

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
python -m pip install \
  langchain-core langchain-community langchain-text-splitters \
  langchain-groq langchain-huggingface langchain-chroma \
  sentence-transformers pypdf tiktoken ipykernel ipywidgets
```

If `transformers` complains about the `kernels` package, install a compatible version:

```bash
python -m pip install "kernels==0.19.1"
```

### Set your API key

```bash
export GROQ_API_KEY="your_key_here"
```

Optionally set `HF_TOKEN` to remove the Hugging Face unauthenticated-request warning.

---

## Usage

Run the notebook cells in order:

1. **Load and split** the PDF into header-based chunks.
2. **Clean the transcript** with the formatting chain (rate limited, see below).
3. **Chunk by tokens** and **build the Chroma store** (done once, then reused).
4. **Ask a question**:

```python
result_streamed = chain_retrieving_improved.stream({
    "question_lecture": "Adding a custom calculation.",
    "question_title": "Why are we using SUM here? It's unclear to me.",
    "question_body": "This question refers to calculating the GM%.",
})

for chunk in result_streamed:
    print(chunk, end="")
```


### Example output

```
The SUM functions make sure Tableau divides total Gross Profit by total Revenue
rather than computing a ratio for every individual row...

Resources:
Section: <Section Title>, Lecture: <Lecture Title>
```

---

## Configuration

| Setting | Where | Default |
|---------|-------|---------|
| LLM model | `ChatGroq(model=...)` | `openai/gpt-oss-20b` |
| Temperature / seed | `ChatGroq(...)` | `0` / `365` |
| Rate limit | `InMemoryRateLimiter` | 0.2 requests/second |
| Chunk size / overlap | `TokenTextSplitter` | 500 / 50 tokens |
| Retrieval | `as_retriever(...)` | MMR, `k=2`, `lambda_mult=0.7` |
| Vector store path | `Chroma.from_documents(persist_directory=...)` | `./intro-to-tableau` |
| Embedding model | `HuggingFaceEmbeddings(model_name=...)` | `all-MiniLM-L6-v2` |

---

## Troubleshooting

| Problem | Cause and fix |
|---------|---------------|
| `RateLimitError 429` from Groq | Free tier token limit. Use `max_concurrency=1`, an `InMemoryRateLimiter`, smaller chunks, or upgrade the Groq tier. |
| `Could not import sentence_transformers` | Often a broken `transformers` install. Reinstall `transformers` inside the venv and restart the kernel. |
| `Kernels are not available` | Run `python -m pip install "kernels==0.19.1"` and restart the kernel. |
| `KeyError: 'Lecture Title'` | Some chunks lack that metadata. Check that the transcript has `#` and `##` headers, delete `./intro-to-tableau`, and rebuild the store. |
| `Input should be callable` / `AddableDict has no attribute 'replace'` | Chain wiring bug: use `RunnablePassthrough()` with parentheses and do not repeat the `{context, question}` step. |
| `externally-managed-environment` | Activate the project's virtual environment before running `pip`. |
| Read-only file system / I/O errors in WSL | Usually a full `C:` drive. Free space, run `wsl --shutdown`, and reopen WSL. |
| Edited a function but the error persists | Rebuild the chain and create a new `result_streamed`; old chains and generators keep the previous function. |

---

## Roadmap

- [ ] Move the pipeline from the notebook into a Python package with a CLI
- [ ] Add a web UI (Streamlit or Gradio)
- [ ] Add evaluation of answer quality and source accuracy
- [ ] Support multiple courses and PDFs
- [ ] Add conversation memory

---

## License

Released under the MIT License. See `LICENSE` for details.