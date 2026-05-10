# RAG Document Q&A Chatbot

A Streamlit-based retrieval-augmented generation (RAG) app that answers questions from your own PDFs, text files, and DOCX documents using LangChain, FAISS, and optional Pinecone support.

## Features

- Upload multiple documents (.pdf, .txt, .docx)
- Extract and chunk text automatically
- Build a local FAISS or managed Pinecone vector store
- Query with OpenAI models (Gemini not supported on Python 3.14)
- Keep chat history and inspect source snippets
- Optional Pinecone index reuse or rebuild

## Setup

1. Clone or download the project.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root or set environment variables directly. Example values are in `.env.example`.

```bash
OPENAI_API_KEY=your_openai_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_ENVIRONMENT=us-west1-gcp
PINECONE_INDEX=rag-docs
PINECONE_NAMESPACE=default
```

4. Run locally:

```bash
streamlit run app.py
```

## Environment Variables

- `OPENAI_API_KEY` – required for OpenAI provider
- `PINECONE_API_KEY` – optional, for Pinecone vector store
- `PINECONE_ENVIRONMENT` – optional, for Pinecone vector store
- `PINECONE_INDEX` – optional default index name
- `PINECONE_NAMESPACE` – optional Pinecone namespace

## Deployment

### Hugging Face Spaces

1. Create a new Space and choose `Streamlit`.
2. Upload `app.py`, `requirements.txt`, `README.md`, and `.env.example`.
3. Add secrets for `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `PINECONE_API_KEY`, and `PINECONE_ENVIRONMENT` as needed.

### Vercel

This repository includes a Vercel-compatible backend at `api/qa.py`.

1. Add `vercel.json` to the root of the project.
2. Deploy to Vercel and configure secrets for `PINECONE_API_KEY`, `PINECONE_ENVIRONMENT`, `OPENAI_API_KEY`, and/or `GOOGLE_API_KEY`.
3. Use the serverless endpoints:
   - `POST /api/build` to upload documents and index them in Pinecone
   - `POST /api/query` to query the indexed documents

> Note: The `Streamlit` UI in `app.py` is intended for local development and Hugging Face Spaces. Vercel is used here for a backend API layer.

## Notes

- `google-generativeai` is included to support Gemini embeddings and LLMs via LangChain.
- If you select Pinecone, the app will automatically create the index when needed.
- For fast local experimentation, use FAISS.
