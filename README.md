# Conversational RAG Chatbot with Personal PDFs

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)](https://www.langchain.com/)
[![Groq](https://img.shields.io/badge/Groq-LLM-F55036)](https://groq.com/)

**Chat naturally with one or more PDF documents using Groq-hosted models, local embeddings, and conversational memory.**

[Overview](#overview) • [Features](#features) • [Architecture](#architecture) • [Quick Start](#quick-start) • [Usage](#usage) • [Project Structure](#project-structure)

</div>

---

## Overview

This application is a document-grounded chatbot built with **Streamlit**, **LangChain**, **ChromaDB**, **Google Gemini embeddings**, and **Groq**.

Users upload PDFs, ask questions in natural language, and receive answers generated only from relevant document context. Before searching the document collection, LangChain reformulates follow-up questions using the conversation history, allowing prompts such as **“Explain that in simpler terms”** to remain self-contained.

## Features

- Upload and query multiple PDF documents
- Conversation-aware follow-up questions
- Session-based chat history
- Retrieval-Augmented Generation (RAG)
- Per-session in-memory Chroma vector store (safe for multiple concurrent users)
- Hosted `gemini-embedding-001` embeddings — no local model server required
- Bring your own Google API key, or fall back to the app's shared default key
- Diverse (MMR) retrieval across all uploaded PDFs, with source citations
- Fast Groq inference with `openai/gpt-oss-20b`
- Contextual answers with an expandable chat history
- Password-style Groq API key input
- Grounded responses that return “I don't know” when information is unavailable

## Architecture

### High-Level System Architecture

```mermaid
flowchart LR
    U[User] -->|PDF uploads| UI[Streamlit Web Interface]
    U -->|Groq API key| UI
    U -->|Questions| UI

    UI -->|Read and split| PDF[PyPDFLoader]
    PDF --> CH[Text Chunks]
    CH --> EM[Google Embeddings\ngemini-embedding-001]
    EM --> VC[(ChromaDB\nVector Store)]

    UI -->|User question + session ID| H[R]

    subgraph LangChain RAG Pipeline
        H[History-Aware Retriever] --> VC
        VC -->|Top relevant chunks| DOC[Document Chain]
        MSG[Chat History] --> H
        H -->|Standalone question| DOC
        DOC --> GROQ[Groq Chat Model\nopenai/gpt-oss-20b]
    end

    GROQ -->|Grounded answer| UI
    UI -->|Answer + history| U
```

### Document Ingestion Flow

```mermaid
flowchart TD
    A[PDF files uploaded through Streamlit] --> B[Write each upload to a private temp file]
    B --> C[Extract text with PyPDFLoader]
    C --> D[Split text into 2,000-character chunks]
    D --> E[Apply 200-character chunk overlap]
    E --> F[Generate embeddings with Google Gemini]
    F --> G[(In-memory Chroma collection per session)]
```

### Conversational Query Flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant Prompt as Contextualization Prompt
    participant Retriever as History-Aware Retriever
    participant VectorDB as ChromaDB
    participant Groq as Groq Chat Model
    participant Memory as Session Chat History

    User->>UI: Upload PDF and enter API key
    UI->>VectorDB: Create or load document embeddings
    User->>UI: Ask a follow-up question
    UI->>Memory: Load session history
    UI->>Prompt: Combine question and chat history
    Prompt->>Retriever: Produce standalone question
    Retriever->>VectorDB: Search relevant document chunks
    VectorDB-->>Retriever: Matching context
    Retriever-->>Groq: Question + retrieved context
    Groq-->>UI: Context-grounded answer
    UI->>Memory: Store question and response
    UI-->>User: Display answer and chat history
```

### Component Responsibilities

| Component | Responsibility |
|---|---|
| **Streamlit** | User interface, PDF upload, API key input, session controls, and chat rendering |
| **PyPDFLoader** | Extracts text from uploaded PDF documents |
| **RecursiveCharacterTextSplitter** | Splits documents into overlapping retrieval chunks |
| **Google Gemini Embeddings** | Hosted `gemini-embedding-001` model that turns chunks and queries into vectors |
| **ChromaDB** | Stores embeddings and performs similarity search |
| **History-Aware Retriever** | Rewrites user questions using chat history before retrieval |
| **Create Stuff Documents Chain** | Combines retrieved context with the answer prompt |
| **ChatGroq** | Produces final answers through the Groq-hosted LLM |
| **RunnableWithMessageHistory** | Maintains separate chat history per session ID |

## Tech Stack

- **Application Framework:** Streamlit
- **LLM Orchestration:** LangChain
- **LLM Provider:** Groq
- **Embedding Model:** `gemini-embedding-001` via Google Generative AI
- **Chat Model:** `openai/gpt-oss-20b`
- **Vector Database:** ChromaDB
- **PDF Processing:** PyPDF
- **Configuration:** python-dotenv
- **Language:** Python 3.10+

## Quick Start

### 1. Prerequisites

Install the following before running the application:

- Python 3.10 or newer
- A [Groq API key](https://console.groq.com/)
- A [Google AI Studio API key](https://aistudio.google.com/) (free tier available) — optional in the UI if the host sets a default `GOOGLE_API_KEY`

### 2. Clone the Repository

```bash
git clone https://github.com/erharsh2104/Conversational-RAG-ChatBot-with-Personal-PDF-Groq.git
cd Conversational-RAG-ChatBot-with-Personal-PDF-Groq
```

### 3. Create and Activate a Virtual Environment

**Windows**

```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Set the Default Google API Key (optional)

Create a `.env` file (already git-ignored) next to `app.py`:

```text
GOOGLE_API_KEY=your-google-key
```

On a hosted deployment, set `GOOGLE_API_KEY` as an environment variable or a Streamlit secret instead. Users can still paste their own key in the sidebar, which takes priority over the default.

### 6. Run the Application

```bash
streamlit run app.py
```

Open the local URL printed in the terminal, typically `http://localhost:8501`.

## Usage

1. Enter your **Groq API key** in the password field.
2. Optionally enter your own **Google API key** for embeddings; leave it empty to use the shared default.
3. Enter or change the **session ID** to isolate a conversation.
4. Upload one or more PDF documents.
5. Wait for the documents to be processed and indexed.
6. Enter a question in the chat input.
7. Review the answer and its retrieved sources.

### Example Questions

- “What is the main topic of this document?”
- “Summarize section three.”
- “Which assumptions are stated in the report?”
- “Compare the recommendations in the second and third documents.”
- “Explain the previous answer in simpler terms.”

## Data and Session Behavior

- PDF text is split into chunks of **2,000 characters** with a **200-character overlap**.
- Embeddings live in an in-memory Chroma collection that is unique to each browser session; uploading a different set of PDFs replaces it and clears that session's chat history.
- Each uploaded PDF is written to a private temporary file that is deleted right after it is read.
- Document text is sent to Google's embeddings API. On Google's free tier, submitted content may be used to improve Google products, so avoid sensitive documents there or use a paid-tier key.
- Chat history is stored in Streamlit session state and separated by session ID.
- Session history is process-local and is not persisted to an external database.
- A new Streamlit process or server restart will clear in-memory chat history.

## Project Structure

```text
.
├── app.py             # Streamlit UI and RAG pipeline
├── styles.css         # Neural-terminal theme
├── .streamlit/        # Streamlit theme configuration
├── requirements.txt   # Python dependencies
├── .gitignore         # Excluded local and generated files
└── README.md          # Project documentation
```

## Configuration

The Groq API key is entered directly in the Streamlit interface.

The Google API key is resolved in this order: the key typed in the sidebar, then the `GOOGLE_API_KEY` environment variable (loaded from `.env` via `load_dotenv()`), then Streamlit secrets. The default key is used server-side only and is never shown in the UI. Do not commit credentials to `.env` or application source code.

## Production Considerations

The current project is designed as a practical learning and demonstration application. Before production deployment, consider adding:

- Server-side secret management
- Persistent external chat storage
- Redis or database-backed session handling
- Document deduplication and change detection
- File-size and page-count limits
- Streaming responses
- Source citation with page numbers
- Authentication and per-user access control
- Containerization and health checks
- Monitoring, tracing, and automated tests

## Troubleshooting

### Embedding / indexing fails

- Check that the Google key is valid and the Generative Language API is enabled for it.
- A `429` or quota error means the shared default key's rate limit was hit; paste your own Google key in the sidebar.

### Groq authentication fails

Verify that:

- The API key is valid and active
- There are no extra spaces in the input
- Your Groq account has access to `openai/gpt-oss-20b`

### PDF text cannot be read

The PDF may contain only scanned images. OCR support is required for image-only documents.

### Dependency conflict

Create a fresh virtual environment and reinstall dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## License

This project is available for educational and demonstration use. Add an explicit SPDX license identifier or LICENSE file before commercial distribution.

---

<div align="center">
Built with LangChain, Streamlit, Groq, Google Gemini embeddings, and ChromaDB.
</div>
