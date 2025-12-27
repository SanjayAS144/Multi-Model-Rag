# Multi-Modal RAG Pipeline

A production-ready RAG (Retrieval Augmented Generation) system that processes PDFs with text, images, and tables using LangGraph orchestration.

![Multi-Modal RAG Chat Interface](assets/Multi-Modal-RAG-Chat.png)

## 🎥 Demo Video

Watch the complete walkthrough:

[![Multi-Modal RAG Demo](https://img.youtube.com/vi/bSPgmgVZ7Mk/maxresdefault.jpg)](https://www.youtube.com/watch?v=bSPgmgVZ7Mk)

[▶️ Watch Demo on YouTube](https://www.youtube.com/watch?v=bSPgmgVZ7Mk)

## ✨ Features

- **Multi-Modal Processing**: Extracts and processes text, images, and tables from PDFs
- **LangGraph Orchestration**: Advanced workflow with retrieval, generation, and validation agents
- **Vector Search**: ChromaDB for efficient similarity search
- **AI Summarization**: Automatic summarization of images and tables
- **Answer Validation**: Quality checks for relevance, hallucinations, and completeness
- **Streamlit UI**: Interactive web interface for document upload and chat
- **Local LLM Support**: Works with Ollama (default) or Gemini

---

## 🚀 Quick Start Guide

### Step 1: Prerequisites

Before starting, ensure you have:

- **Python 3.10 or higher** installed
- **Ollama** installed on your system

#### Install Ollama (if not already installed)

**macOS:**
```bash
brew install ollama
```

**Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:**
Download from [ollama.com](https://ollama.com)

### Step 2: Start Ollama Service

Make sure Ollama is running:

```bash
ollama serve
```

> **Note:** On macOS/Linux, Ollama typically starts automatically. If you see "address already in use", it's already running!

### Step 3: Clone/Download the Project

```bash
cd /path/to/your/projects
# If you already have it, skip to Step 4
```

### Step 4: Create Virtual Environment

```bash
cd multi-modal-rag-pipeline
python3 -m venv .venv
```

### Step 5: Activate Virtual Environment

**macOS/Linux:**
```bash
source .venv/bin/activate
```

**Windows:**
```bash
.venv\Scripts\activate
```

### Step 6: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install all required packages including:
- LangChain, LangGraph
- Streamlit
- ChromaDB
- Ollama integrations
- Unstructured (for PDF processing)
- And more...

### Step 7: Pull Required Ollama Models

Download the AI models (one-time setup):

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

**Model Details:**
- `qwen2.5:3b` - Fast, efficient language model (~2GB)
- `nomic-embed-text` - Embedding model for vector search (~274MB)

> **Note:** First-time download may take a few minutes depending on your internet speed.

### Step 8: Run the Application

```bash
python3 run_app.py
```

The application will automatically:
1. Set the correct Python path
2. Launch the Streamlit web interface
3. Open your default browser at `http://localhost:8501`

---

## 📖 Using the Application

### Step 1: Upload a PDF Document

1. Look at the **left sidebar**
2. Click on **"📤 Upload Document"** expander
3. Click **"Choose a PDF file"**
4. Select your PDF (can contain text, images, and tables)
5. Click **"🚀 Process Document"**

![Upload Document](assets/Multi-Modal-RAG-Chat.png)

### Step 2: Wait for Processing

The system will:
- Extract all content (text, images, tables)
- Create intelligent chunks
- Generate AI summaries for images and tables
- Store embeddings in ChromaDB

**Processing time:** 1-3 minutes for typical documents

### Step 3: Ask Questions

Once processing is complete:
1. Type your question in the chat input at the bottom
2. Press **Enter** or click **Send**
3. Watch the system work through its workflow:
   - 🔍 Retriever Agent fetches relevant chunks
   - ✨ Generator Agent creates an answer
   - 🔍 Validator Agent checks quality
   - ✅ Final Response Agent returns the answer

### Step 4: View Details (Optional)

Click **"🔍 View Workflow Details"** to see:
- Number of generation attempts
- Number of retrieval attempts
- Documents retrieved
- Validation results

### Step 5: Continue Conversation

Keep asking questions! The system maintains conversation history during your session.

### Step 6: Upload New Document (Optional)

To process a different PDF:
1. Click **"🗑️ Clear Database & Reset"** in the sidebar
2. Upload the new document
3. Start a fresh conversation

---

## ⚙️ Configuration (Optional)

Create a `.env` file to customize settings:

```bash
# LLM Provider (ollama or gemini)
LLM_PROVIDER=ollama

# Ollama Settings
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:3b
OLLAMA_EMBEDDING_MODEL=nomic-embed-text

# ChromaDB Settings
CHROMA_PERSIST_DIR=./chroma_db
CHROMA_COLLECTION_NAME=multimodal_rag

# Retrieval Settings
RETRIEVAL_K=3
RETRIEVAL_SEARCH_TYPE=similarity

# Generation Settings
LLM_TEMPERATURE=0.0
MAX_GENERATION_RETRIES=2
MAX_RETRIEVAL_RETRIES=1

# Document Processing
CHUNK_MAX_CHARACTERS=3000
CHUNK_NEW_AFTER_N_CHARS=2400
CHUNK_COMBINE_UNDER_N_CHARS=500
UNSTRUCTURED_STRATEGY=hi_res
```

### Using Gemini (Alternative to Ollama)

If you prefer Google's Gemini:

```bash
LLM_PROVIDER=gemini
GOOGLE_API_KEY=your-api-key-here
GEMINI_MODEL=gemini-1.5-flash
GEMINI_EMBEDDING_MODEL=models/text-embedding-004
```

Get your API key from [Google AI Studio](https://makersuite.google.com/app/apikey)

---

## 📂 Project Structure

```
multi-modal-rag-pipeline/
├── assets/                     # Screenshots and demo files
├── src/
│   ├── app/
│   │   └── streamlit_app.py   # Web UI
│   ├── config/
│   │   └── settings.py        # Configuration
│   ├── ingestion/             # Document processing layer
│   │   ├── base.py
│   │   ├── text_handler.py    # Text processing
│   │   ├── image_handler.py   # Image processing with AI
│   │   ├── table_handler.py   # Table processing with AI
│   │   ├── document_processor.py
│   │   └── vector_store.py    # ChromaDB wrapper
│   ├── query/                 # RAG query layer
│   │   ├── state.py           # LangGraph state
│   │   ├── graph.py           # Workflow orchestration
│   │   └── agents/            # LangGraph agents
│   │       ├── retriever_agent.py
│   │       ├── generator_agent.py
│   │       ├── validator_agent.py
│   │       └── final_response_agent.py
│   └── utils/                 # Utilities
│       ├── embeddings.py
│       └── llm.py
├── .env                       # Environment config (optional)
├── .gitignore
├── README.md
├── requirements.txt           # Python dependencies
└── run_app.py                # Main launcher script
```

---

## 🤖 How It Works

### Agent Workflow

1. **Retriever Agent**: Searches vector database for relevant document chunks
2. **Generator Agent**: Creates answer using LLM and retrieved context
3. **Validator Agent**: Evaluates answer for:
   - Relevance to the question
   - Hallucinations (unsupported facts)
   - Completeness and quality
4. **Final Response Agent**: Returns validated answer to user

### Validation Decisions

- **Approve**: Answer is good, return to user
- **Regenerate**: Answer has issues, generate again with feedback
- **Retrieve**: Need different context, fetch new documents

---


## 🎬 Demo Video

For a complete walkthrough of features and usage, watch the [demo video on YouTube](https://www.youtube.com/watch?v=bSPgmgVZ7Mk).
