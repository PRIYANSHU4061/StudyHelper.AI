# 📚 StudyHelper.AI

StudyHelper.AI is a Retrieval-Augmented Generation (RAG) application that allows users to upload study materials in PDF format and ask questions about the content.

## Features

- Upload PDF study materials
- Automatic text chunking
- Vector embeddings using HuggingFace
- ChromaDB vector storage
- Semantic document retrieval
- LLM-powered question answering
- Streamlit-based user interface
- Source page references for answers

## Tech Stack

- Python
- Streamlit
- LangChain
- ChromaDB
- HuggingFace Embeddings
- Mistral AI / Gemini
- PyPDF

## Project Structure

```
StudyHelper.AI/
│
├── app.py
├── DataBase.py
├── RAG.py
├── requirements.txt
├── README.md
├── uploads/
└── ChromaDB/
```

## Installation

```bash
git clone <your-repo-url>
cd StudyHelper.AI

pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## How It Works

1. Upload a PDF.
2. The PDF is split into chunks.
3. Chunks are converted into embeddings.
4. Embeddings are stored in ChromaDB.
5. User questions are converted into embeddings.
6. Similar chunks are retrieved.
7. Retrieved context is sent to the LLM.
8. The answer is generated and displayed.

## Future Improvements

- Multiple PDF support
- Chat memory
- PDF page hyperlinks
- Voice-based Q&A
- Hybrid search
