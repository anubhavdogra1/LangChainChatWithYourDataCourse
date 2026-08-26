# LangChain: Chat with Your Data (RAG Chatbot)

[View Certificate](https://www.deeplearning.ai/accomplishments/d8efbcd0-ea09-4d3e-8794-116c7d905c17)


An end-to-end **Retrieval-Augmented Generation (RAG)** pipeline and interactive conversational assistant built with **LangChain**, **OpenAI**, **ChromaDB**, and **Panel**. This repository implements document loading, chunking, semantic embedding, vector database indexing, advanced retrieval techniques (MMR, self-querying, contextual compression), conversational memory, and a custom UI dashboard.

---

## 🏆 Course Certification

This project was built following the completion of the coursework.

[View Certiticate](https://www.deeplearning.ai/accomplishments/d8efbcd0-ea09-4d3e-8794-116c7d905c17?usp=sharing)

- **Course**: [LangChain: Chat with Your Data](https://www.deeplearning.ai/short-courses/langchain-chat-with-your-data/) by DeepLearning.AI & LangChain
- **Instructor**: Harrison Chase (Co-founder & CEO, LangChain)

---

## 📑 Table of Contents

- [Architecture Overview](#-architecture-overview)
- [Key Features](#-key-features)
- [Project Pipeline](#-project-pipeline)
  - [1. Document Loading](#1-document-loading)
  - [2. Document Splitting](#2-document-splitting)
  - [3. Vectorstores and Embeddings](#3-vectorstores-and-embeddings)
  - [4. Advanced Retrieval Strategies](#4-advanced-retrieval-strategies)
  - [5. Question Answering (QA Chains)](#5-question-answering-qa-chains)
  - [6. Conversational Chatbot with Memory & UI](#6-conversational-chatbot-with-memory--ui)
- [Tech Stack](#-tech-stack)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Acknowledgments](#-acknowledgments)

---

## 🏗 Architecture Overview

```mermaid
flowchart LR
    A[Raw Data: PDFs, Audio, Web, Notion] --> B[Document Loaders]
    B --> C[Text Splitters / Chunking]
    C --> D[Embedding Model: OpenAIEmbeddings]
    D --> E[(Vector Store: ChromaDB / DocArray)]
    F[User Query] --> G[Retriever: Similarity / MMR / Self-Query / Compression]
    E --> G
    G --> H[Context + Query + Chat History]
    H --> I[LLM: gpt-3.5-turbo]
    I --> J[Synthesized Answer + Source Docs]
```

---

## ✨ Key Features

- **Multi-Source Ingestion**: Load unstructured data from PDFs (`PyPDFLoader`), web pages (`WebBaseLoader`), exported Notion databases (`NotionDirectoryLoader`), and audio files transcribed via Whisper (`OpenAIWhisperParser`).
- **Context-Aware Splitting**: Recursive character splitting, token-based chunking, and markdown header-aware splitting to retain document structural metadata.
- **Vector Search & Embeddings**: Semantic vector storage with Chroma and DocArray using OpenAI embeddings.
- **Advanced Retrieval**:
  - **Maximum Marginal Relevance (MMR)** to balance relevance and information diversity.
  - **Self-Querying Retriever** using LLM-constructed metadata filters.
  - **Contextual Compression** to extract only relevant sentences from retrieved chunks.
- **Conversational Memory**: Multi-turn dialog context management via `ConversationBufferMemory`.
- **Interactive UI**: Multi-tab Panel GUI (`ChatWithYourData_Bot`) featuring conversation view, DB query inspection, source document viewer, and dynamic PDF uploading.

---

## 🔬 Project Pipeline

### 1. Document Loading
Ingests unstructured data from varied formats into standard LangChain `Document` objects containing `page_content` and `metadata`:
- **PDFs**: Stanford CS229 lecture transcripts.
- **YouTube Audio**: Extracted and transcribed with OpenAI Whisper.
- **Web Pages**: Scraped via BeautifulSoup / `WebBaseLoader`.
- **Notion Exports**: Markdown / CSV exports parsed into hierarchical docs.

### 2. Document Splitting
Breaks down large documents into semantic chunks with overlap to preserve context across boundaries:
- `RecursiveCharacterTextSplitter`: Separates on `["\n\n", "\n", " ", ""]` or sentence boundaries.
- `TokenTextSplitter`: Splits directly by token count to align with LLM context windows.
- `MarkdownHeaderTextSplitter`: Groups content under headers and attaches header hierarchy into chunk metadata.

### 3. Vectorstores and Embeddings
- Converts text chunks into numerical vectors using `OpenAIEmbeddings`.
- Persists and indexes embeddings in **ChromaDB** for persistent on-disk retrieval or **DocArray** for fast in-memory lookups.

### 4. Advanced Retrieval Strategies
- **Similarity Search**: Standard cosine/dot-product nearest-neighbor lookup.
- **MMR (Max Marginal Relevance)**: Prevents redundant results when documents contain duplicate passages.
- **Self-Querying**: Translates natural language questions into vector query + metadata filters (e.g., specific lecture or page).
- **Contextual Compression**: Passes candidate chunks through an `LLMChainExtractor` to strip irrelevant text prior to prompt injection.

### 5. Question Answering (QA Chains)
- Explores chain types including:
  - `stuff`: Stuffs all retrieved chunks into a single prompt.
  - `map_reduce`: Summarizes individual chunks and combines summaries.
  - `refine`: Sequentially updates the answer through each retrieved context chunk.

### 6. Conversational Chatbot with Memory & UI
- Leverages `ConversationalRetrievalChain` with `ConversationBufferMemory`.
- Encapsulated in a **Panel** dashboard with 4 tabs:
  1. **Conversation**: Interactive user/bot chat window.
  2. **Database**: Last generated standalone question and search queries.
  3. **Chat History**: Full conversation history log.
  4. **Configure**: File upload widget to ingest custom PDFs dynamically.

---

## 🛠 Tech Stack

- **Core Framework**: LangChain
- **LLMs & Embeddings**: OpenAI (`gpt-3.5-turbo`, `OpenAIEmbeddings`, `Whisper`)
- **Vector Stores**: ChromaDB, DocArrayInMemorySearch
- **Document Parsers**: PyPDF, BeautifulSoup4, yt-dlp, pydub
- **UI / Dashboard**: Panel, Param

---

## 🚀 Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/langchain-chat-with-your-data.git
cd langchain-chat-with-your-data
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

*(Or install core packages directly)*:
```bash
pip install langchain openai chromadb pypdf panel param python-dotenv tiktoken docarray
```

### 3. Configure environment variables
Create a `.env` file in the root directory:
```env
OPENAI_API_KEY=your_openai_api_key_here
```

---

## 💻 Usage

### Run the Interactive Chatbot Dashboard
You can launch the Panel UI within a Jupyter Notebook or as a standalone web server:

```bash
panel serve Chat.ipynb
```

Or execute the Python workflow directly:

```python
from langchain.chains import ConversationalRetrievalChain
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings

# Load Vector Database
vectordb = Chroma(persist_directory='docs/chroma/', embedding_function=OpenAIEmbeddings())

# Setup Memory and LLM
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)

# Build Conversational QA Chain
qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=vectordb.as_retriever(),
    memory=memory
)

# Query
response = qa({"question": "What are the prerequisites for this course?"})
print(response["answer"])
```

---
## ✍️ Contact 

**Anubhav Dogra**

anubhavdogra7@gmail.com

---

## 📄 License

This project is licensed under the **MIT License** — see the LICENSE file for details.

## 📜 Acknowledgments

- Course created by **[DeepLearning.AI](https://www.deeplearning.ai/)** in partnership with **[LangChain](https://www.langchain.com/)**.
- Chatbot UI inspiration: Sophia Yang's [tutorials-LangChain](https://github.com/sophiamyang/tutorials-LangChain).
