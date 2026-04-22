# Project Report — RAG Pipeline using Locally Hosted LLM (Ollama + LangChain)

---

## 1. Project Overview

This project is a **Retrieval-Augmented Generation (RAG) pipeline** built entirely on locally hosted infrastructure — no OpenAI API, no cloud LLM costs. It allows users to ask questions about their own PDF documents and get accurate, context-grounded answers from a locally running LLM (`llama3` via Ollama).

The system is exposed through a **Streamlit chatbot UI** and supports two modes:
- **Sagemaker mode** — direct RAG chain over ingested PDF documents
- **Agent mode** — LangChain agent that intelligently routes questions to the right tool

---

## 2. Problem Statement

Standard LLMs (like GPT or LLaMA) are trained on general data and have a knowledge cutoff. They cannot answer questions about:
- Your private/internal documents
- Domain-specific or proprietary content
- Recent or updated information not in their training data

RAG solves this by **retrieving relevant chunks from your own documents** at query time and injecting them as context into the LLM prompt — so the model answers based on YOUR data, not just its training.

---

## 3. Tech Stack

| Component | Technology |
|---|---|
| LLM | `llama3` via Ollama (locally hosted) |
| Embeddings | `OllamaEmbeddings` (llama3) |
| Vector Store | ChromaDB (persistent, local) |
| RAG Framework | LangChain |
| PDF Parsing | PyPDF2 |
| Text Splitting | LangChain `CharacterTextSplitter` |
| Agent | LangChain `create_openai_functions_agent` + `AgentExecutor` |
| UI | Streamlit |
| Config | python-dotenv (.env file) |
| Language | Python 3.10 |

---

## 4. Architecture — End to End

```
PDF Documents
     │
     ▼
[create_database_from_pdf.py]
  - PyPDF2 reads raw text
  - CharacterTextSplitter chunks text (size=1300, overlap=300)
  - OllamaEmbeddings (llama3) converts chunks → vectors
  - ChromaDB stores vectors persistently
     │
     ▼
ChromaDB (chroma_db/Sagemaker/)
     │
     ▼
[chatbot.py] — at query time
  - User query → OllamaEmbeddings → query vector
  - ChromaDB similarity_search_by_vector → top relevant chunks
  - Chunks formatted as context
  - ChatPromptTemplate: system prompt + context + user question
  - ChatOllama (llama3) generates answer
  - StrOutputParser returns clean string
     │
     ▼
[agent.py] — optional routing layer
  - LangChain Agent decides: is this a Sagemaker question?
  - If yes → calls sagemaker_chain tool
  - If no → responds "I don't know"
     │
     ▼
[chat_bot_ui.py] — Streamlit UI
  - User selects mode: Agent or Sagemaker
  - Sends query to appropriate chain/agent
  - Displays answer + "How was this generated" explanation panel
```

---

## 5. File-by-File Breakdown

### `int_host_emd.py` — Embedding Setup
- Initializes `OllamaEmbeddings` with `llama3` model
- This embedding object (`ollama_emb`) is imported and reused across all other files
- Used for both: ingesting documents (embed chunks) and querying (embed user query)
- Key insight: **same embedding model must be used for both ingestion and retrieval** — otherwise vector similarity won't work

### `create_database_from_pdf.py` — PDF Ingestion Pipeline
- Reads PDF using `PyPDF2.PdfReader`, extracts raw text page by page
- Splits text using `CharacterTextSplitter`:
  - `chunk_size=1300` characters
  - `chunk_overlap=300` characters (overlap ensures context isn't lost at chunk boundaries)
  - separator is newline `\n`
- Handles two cases:
  - Single PDF file path
  - Directory of PDFs (walks directory, processes each `.pdf`)
- Smart DB logic: if ChromaDB already exists for that path, it **loads and appends** new chunks instead of recreating from scratch
- Caps initial creation at 300 chunks if document is very large (performance guard)
- Configured via `.env`: `DATA`, `CHROMA_DIR`, `REVIEWS_CHROMA_PATHS`

### `chatbot.py` — RAG Chain
- Loads ChromaDB from disk using the same `ollama_emb` embedding function
- `retrieve_by_vector(vector_db, embedding_fn, query)`:
  - Embeds the user query into a vector
  - Calls `similarity_search_by_vector` on ChromaDB
  - Returns top matching document chunks
- `format_docs(docs)`: joins retrieved chunks into a single context string
- Prompt design:
  - **System prompt**: "You are a Sagemaker expert. Answer ONLY from the context below. If you can't find the answer, say I don't know."
  - **Human prompt**: the user's question
  - Uses `ChatPromptTemplate` with `SystemMessagePromptTemplate` + `HumanMessagePromptTemplate`
- `sagemaker_chain` is a LangChain LCEL (LangChain Expression Language) pipeline:
  ```
  retrieve_by_vector → format_docs → prompt_template → ChatOllama → StrOutputParser
  ```
- The chain uses `RunnablePassthrough` to pass the question through unchanged while context is fetched in parallel

### `agent.py` — LangChain Agent
- Wraps `sagemaker_chain` as a LangChain `Tool` named `"sagemakers"`
- Uses `create_openai_functions_agent` — this agent type uses function-calling style reasoning to decide which tool to invoke
- Custom `agent_prompt` tells the agent:
  - Route Sagemaker questions → `sagemakers` tool
  - For anything else → respond "I don't know"
- `AgentExecutor` runs the agent with `return_intermediate_steps=True` (so the UI can show reasoning steps)
- `verbose=True` prints agent's thought process to console for debugging

### `chat_bot_ui.py` — Streamlit UI
- Sidebar: mode selector (`Agent` or `Sagemaker`) + example questions
- Chat interface with message history stored in `st.session_state`
- **Sagemaker mode**: directly calls `sagemaker_chain.invoke(prompt)`, shows retrieved context in "How was this generated" expander
- **Agent mode**: calls `agent_executor.invoke({"question": data})`, shows intermediate reasoning steps in expander
- Graceful error handling if chain/agent fails

### `utils.py` — Path Utility
- `process_path(path)`: checks if a given path is a valid PDF file or a directory
- Returns `True` for valid PDF, `"dir"` for directory, `None` for invalid
- Used by `create_database_from_pdf.py` to decide ingestion strategy

---

## 6. Key Concepts Explained

### What is RAG?
RAG = Retrieval-Augmented Generation. Instead of relying solely on the LLM's training data, you:
1. Store your documents as vector embeddings in a vector database
2. At query time, retrieve the most semantically similar chunks to the user's question
3. Inject those chunks as context into the LLM prompt
4. The LLM generates an answer grounded in YOUR documents

### What are Embeddings?
Embeddings are numerical vector representations of text. Semantically similar text produces vectors that are close together in high-dimensional space. This allows similarity search — "find chunks most similar to this query" — without exact keyword matching.

### What is ChromaDB?
ChromaDB is an open-source vector database. It stores text chunks alongside their embedding vectors and supports fast similarity search. In this project it's used in **persistent mode** — data is saved to disk (`chroma_db/`) and reloaded on startup.

### What is LangChain LCEL?
LCEL (LangChain Expression Language) is a declarative way to chain components using the `|` pipe operator. Each component takes input, transforms it, and passes to the next. Example from this project:
```python
sagemaker_chain = (
    {"context": retrieve_fn, "question": RunnablePassthrough()}
    | prompt_template
    | chat_model
    | StrOutputParser()
)
```

### What is Ollama?
Ollama is a tool that lets you run open-source LLMs (like LLaMA 3, Mistral, Gemma) locally on your machine. It exposes a local API that LangChain can talk to — so everything runs on your hardware, no internet or API keys needed.

### Why use chunk_overlap=300?
When splitting text into chunks, important context can span across chunk boundaries. Overlap ensures that the end of one chunk and the start of the next share 300 characters — so no critical information is lost at the seam.

---

## 7. Data Flow — Step by Step

**Ingestion (one-time):**
```
Amazon_SageMaker.pdf
→ PyPDF2 extracts raw text (~N pages)
→ CharacterTextSplitter creates chunks of ~1300 chars with 300 overlap
→ Each chunk → OllamaEmbeddings (llama3) → float vector (4096 dimensions)
→ Stored in ChromaDB at ./chroma_db/Sagemaker/
```

**Query (every user question):**
```
User: "What is SageMaker Studio?"
→ OllamaEmbeddings embeds query → query vector
→ ChromaDB similarity_search_by_vector → top 4 matching chunks
→ Chunks joined as context string
→ Prompt: "You are Sagemaker expert... context={chunks}... question=What is SageMaker Studio?"
→ ChatOllama (llama3) generates answer
→ StrOutputParser returns clean text
→ Streamlit displays answer
```

---

## 8. Design Decisions & Why

| Decision | Reason |
|---|---|
| Use same model (llama3) for both embedding and generation | Consistency — embeddings and queries are in the same vector space |
| chunk_size=1300, overlap=300 | Balances context richness vs token limit; overlap prevents boundary information loss |
| Persistent ChromaDB | Avoid re-embedding on every startup — expensive and slow |
| Append to existing DB instead of recreating | Supports incremental document ingestion without losing existing data |
| `similarity_search_by_vector` over `similarity_search` | More explicit control — embed query first, then search; easier to debug |
| `return_intermediate_steps=True` in AgentExecutor | Transparency — UI can show users HOW the answer was derived |
| Streamlit for UI | Rapid prototyping, minimal boilerplate, built-in chat components |
| `.env` for config | Keeps paths and secrets out of code; easy to adapt for different environments |

---

## 9. Limitations & Potential Improvements

| Limitation | Improvement |
|---|---|
| Only supports PDF files | Add support for `.txt`, `.docx`, `.csv`, web URLs |
| Single collection in ChromaDB | Multi-collection support for different document domains |
| No re-ranking of retrieved chunks | Add cross-encoder re-ranking for better retrieval quality |
| Agent uses `create_openai_functions_agent` (designed for OpenAI) | Switch to `create_react_agent` which is model-agnostic |
| No streaming response in UI | Add `stream=True` to ChatOllama for token-by-token streaming |
| No evaluation/metrics | Add RAG evaluation using RAGAS framework |
| Fixed top-k retrieval | Make k configurable; add MMR (Maximal Marginal Relevance) for diversity |

---

## 10. Interview Q&A — Ready Answers

**Q: What is the difference between RAG and fine-tuning?**
Fine-tuning updates the model's weights with new data — expensive, requires retraining, and the knowledge is baked in. RAG keeps the model frozen and retrieves relevant information at inference time — cheaper, updatable without retraining, and more transparent.

**Q: Why did you use ChromaDB over other vector databases like Pinecone or FAISS?**
ChromaDB is open-source, runs locally with zero setup, supports persistent storage out of the box, and integrates natively with LangChain. For a local/offline pipeline it's the most practical choice. Pinecone is cloud-based (requires API key), FAISS is in-memory only (no persistence without extra code).

**Q: How does similarity search work?**
When a user asks a question, it's converted to a vector using the same embedding model used during ingestion. ChromaDB then computes cosine similarity (or L2 distance) between the query vector and all stored chunk vectors, and returns the top-k most similar chunks.

**Q: What happens if the answer isn't in the documents?**
The system prompt explicitly instructs the LLM: "If you cannot find the answer in the context below, say I don't know." This prevents hallucination — the model won't make up an answer if the retrieved context doesn't contain relevant information.

**Q: What is LangChain LCEL and why use it?**
LCEL is LangChain's pipe-based composition system. It lets you chain components (retriever → prompt → LLM → parser) declaratively using `|`. It's cleaner than manually calling each step, supports async/streaming natively, and makes the data flow easy to read and modify.

**Q: What is the role of the Agent vs the direct RAG chain?**
The direct RAG chain always retrieves from ChromaDB and answers. The Agent adds a reasoning layer — it first decides whether the question is relevant to Sagemaker. If yes, it calls the RAG chain tool. If no, it responds "I don't know" without even querying the vector DB. This prevents irrelevant queries from wasting compute.

**Q: Why chunk_size=1300 and overlap=300?**
LLMs have token limits. Smaller chunks = more precise retrieval but less context per chunk. 1300 characters (~300-350 tokens) is a good balance. The 300-character overlap ensures that sentences or concepts that span chunk boundaries aren't lost — both adjacent chunks will contain that boundary content.

**Q: How do you handle large PDFs with more than 300 chunks?**
The code checks `if len(texts) > 300`. For large documents, it first creates the DB with the first 300 chunks, then on subsequent runs (when the DB already exists), it appends the remaining chunks. This prevents memory issues during initial DB creation.

**Q: What is OllamaEmbeddings and how does it work?**
`OllamaEmbeddings` is a LangChain wrapper around Ollama's embedding API. It sends text to the locally running Ollama server, which uses the llama3 model to generate a high-dimensional float vector representing the semantic meaning of that text. The same model is used for both document chunks and user queries to ensure they're in the same vector space.

**Q: Is this production-ready? What would you change?**
For production I would: (1) replace `create_openai_functions_agent` with a model-agnostic agent, (2) add streaming responses, (3) add RAG evaluation with RAGAS, (4) containerize with Docker, (5) add authentication to the Streamlit UI, (6) use a more scalable vector DB like Weaviate or Qdrant for large document sets.

**Q: What is the purpose of `RunnablePassthrough` in the chain?**
`RunnablePassthrough` passes the input through unchanged. In the chain, the user's question needs to go to both the retriever (to find relevant chunks) AND the prompt (as the actual question). `RunnablePassthrough` handles the "pass question to prompt" part while the lambda handles retrieval — both run in parallel on the same input.

**Q: How is the conversation history managed?**
Streamlit's `st.session_state.messages` stores the full conversation history as a list of dicts with `role`, `output`, and `explanation` keys. On each rerun (Streamlit reruns on every interaction), the history is replayed to rebuild the chat UI. Note: the RAG chain itself is stateless — it doesn't use conversation history for context, each query is independent.

---

## 11. Project Metrics / Numbers to Remember

- PDF used: `Amazon_SageMaker.pdf`
- Chunk size: `1300` characters
- Chunk overlap: `300` characters
- Embedding model: `llama3` (via Ollama)
- Generation model: `llama3` (via Ollama)
- Vector DB: ChromaDB, stored at `./chroma_db/Sagemaker/`
- UI port: `http://localhost:8501`
- Max initial chunks stored: `300` (for large documents)

---

## 12. One-Line Summary for Resume/Interview Intro

> "I built a fully local RAG pipeline using LangChain, Ollama (llama3), and ChromaDB that ingests PDF documents, stores them as vector embeddings, and answers domain-specific questions through a Streamlit chatbot — with a LangChain agent layer for intelligent query routing, all running without any external API or cloud dependency."
