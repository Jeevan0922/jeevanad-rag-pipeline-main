# RAG Pipeline using Locally Hosted LLM with Ollama

> Built by **Jeevan AD**

A Retrieval-Augmented Generation (RAG) pipeline that enhances LLM responses by retrieving relevant context from your own documents — running entirely locally using [Ollama](https://github.com/ollama/ollama) and [LangChain](https://python.langchain.com/).

<div style="text-align: center;">
    <img src="./project_images/rag_pipeline.jpg" alt="RAG Pipeline" width="600" height="400"/>
</div>

## How It Works

1. **Ingest** — PDFs are parsed, chunked, and embedded into a ChromaDB vector store.
2. **Query** — User query is embedded using the same model.
3. **Retrieve** — Most relevant chunks are fetched via vector similarity search.
4. **Generate** — Retrieved context + query is passed to `llama3` via Ollama to produce a grounded response.

## Project Structure

```
rag-pipeline/
│
├── chroma_db/              # Auto-generated vector store (git-ignored)
├── data/                   # Your PDF files go here
├── json/                   # Sample structured data
├── knowledge_transfer/     # Notebooks and experiments
├── project_images/
│
├── agent.py                # LangChain agent with tool routing
├── chat_bot_ui.py          # Streamlit chatbot UI
├── chatbot.py              # RAG chain definitions
├── create_database_from_pdf.py  # Ingest PDFs into ChromaDB
├── int_host_emd.py         # Ollama embedding setup
├── utils.py                # Path utilities
├── requirements.txt
└── .env_template           # Environment variable template
```

## Setup

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/rag-pipeline.git
cd rag-pipeline

conda create -n rag_pipeline python=3.10.15
conda activate rag_pipeline

pip install -r requirements.txt
```

### 2. Configure environment

Copy `.env_template` to `.env` and fill in your paths:

```bash
cp .env_template .env
```

```plaintext
DATA = ["./data/your_file.pdf"]
CHROMA_DIR = "./chroma_db"
REVIEWS_CHROMA_PATHS = ["./chroma_db/your_db_name"]
```

### 3. Install Ollama & pull model

```bash
# Install from https://github.com/ollama/ollama
ollama pull llama3
```

### 4. Ingest your PDFs

```bash
python create_database_from_pdf.py
```

### 5. Launch the chatbot

```bash
streamlit run chat_bot_ui.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Usage

Select a mode in the sidebar:

- **Sagemaker** — RAG chain over your ingested PDF documents
- **Agent** — LangChain agent that routes questions to the right tool

Example questions:
- `What is Amazon SageMaker?`
- `Give a monthly AWS ML accounts cost estimation.`
- `What is SageMaker Studio Usage Costs for Compute Instances?`

Out-of-scope (returns "I don't know"):
- `What ingredients do I need to bake a chocolate cake?`

## License

MIT © [Jeevan AD](https://github.com/<your-username>)

## References

- [LangChain Docs](https://python.langchain.com/docs/introduction/)
- [Ollama](https://github.com/ollama/ollama)
- [Streamlit](https://streamlit.io/)
- [ChromaDB](https://docs.trychroma.com/)
