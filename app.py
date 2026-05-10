import os
from io import BytesIO
from typing import List, Optional

from langchain_classic.chains import RetrievalQA

import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, OpenAI

load_dotenv()

st.set_page_config(page_title="RAG Document Q&A", page_icon="🤖", layout="wide")

TITLE = "RAG Document Q&A"
DESCRIPTION = (
    "Upload PDFs, .txt files, and DOCX documents, then ask questions over your own knowledge base. "
    "Supports FAISS locally or Pinecone for managed production storage, plus OpenAI/Gemini model selection."
)
SUPPORTED_EXTENSIONS = [".pdf", ".txt", ".docx"]


def load_pdf(file: BytesIO) -> str:
    from PyPDF2 import PdfReader

    reader = PdfReader(file)
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def load_docx(file: BytesIO) -> str:
    from docx import Document as DocxDocument

    doc = DocxDocument(file)
    return "\n\n".join(paragraph.text for paragraph in doc.paragraphs)


def load_txt(file: BytesIO) -> str:
    try:
        return file.read().decode("utf-8")
    except UnicodeDecodeError:
        return file.read().decode("latin-1")


def load_documents(uploaded_files) -> List[Document]:
    documents: List[Document] = []
    for uploaded_file in uploaded_files:
        name = uploaded_file.name
        if name.lower().endswith(".pdf"):
            content = load_pdf(uploaded_file)
        elif name.lower().endswith(".docx"):
            content = load_docx(uploaded_file)
        elif name.lower().endswith(".txt"):
            content = load_txt(uploaded_file)
        else:
            continue

        if content.strip():
            documents.append(Document(page_content=content, metadata={"source": name}))

    return documents


def get_embeddings(provider: str):
    if provider == "OpenAI":
        return OpenAIEmbeddings()

    # Gemini not supported on Python 3.14
    st.error("Gemini provider is not supported on this Python version. Use OpenAI.")
    return None


def get_llm(provider: str, model_name: str):
    if provider == "OpenAI":
        return OpenAI(temperature=0.1, model_name=model_name)

    # Gemini not supported on Python 3.14
    st.error("Gemini provider is not supported on this Python version. Use OpenAI.")
    return None


def create_vector_store(
    documents: List[Document],
    embeddings,
    use_pinecone: bool,
    pinecone_index: str,
    pinecone_namespace: str,
    overwrite: bool = False,
):
    if embeddings is None:
        return None

    if use_pinecone:
        import pinecone
        from langchain_pinecone import Pinecone

        pinecone_api_key = os.environ.get("PINECONE_API_KEY")
        pinecone_env = os.environ.get("PINECONE_ENVIRONMENT")
        if not pinecone_api_key or not pinecone_env:
            st.error("PINECONE_API_KEY and PINECONE_ENVIRONMENT are required for Pinecone mode.")
            return None

        pinecone.init(api_key=pinecone_api_key, environment=pinecone_env)
        if overwrite and pinecone_index in pinecone.list_indexes():
            pinecone.delete_index(pinecone_index)

        if pinecone_index not in pinecone.list_indexes():
            pinecone.create_index(pinecone_index, dimension=1536, metric="cosine")

        return Pinecone.from_documents(
            documents,
            embeddings,
            index_name=pinecone_index,
            namespace=pinecone_namespace,
        )

    return FAISS.from_documents(documents, embeddings)


def get_retrieval_chain(provider: str, model_name: str, vector_store):
    if vector_store is None:
        return None

    llm = get_llm(provider, model_name)
    if llm is None:
        return None

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 4}),
        return_source_documents=True,
    )


def render_sources(source_docs: List[Document]):
    if not source_docs:
        return

    st.markdown("### Source documents")
    for i, doc in enumerate(source_docs[:5], start=1):
        source = doc.metadata.get("source", "unknown")
        excerpt = doc.page_content[:400].replace("\n", " ")
        st.markdown(f"**{i}. {source}**")
        st.write(excerpt + ("..." if len(doc.page_content) > 400 else ""))


def render_chat_history():
    for message in st.session_state.get("chat_history", []):
        st.chat_message("user").write(message["user"])
        st.chat_message("assistant").write(message["assistant"])


def initialize_state():
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "vector_store" not in st.session_state:
        st.session_state["vector_store"] = None
    if "provider" not in st.session_state:
        st.session_state["provider"] = "OpenAI"
    if "model_name" not in st.session_state:
        st.session_state["model_name"] = "gpt-4.1-mini"
    if "vector_store_type" not in st.session_state:
        st.session_state["vector_store_type"] = "FAISS"


def main():
    initialize_state()

    st.title(TITLE)
    st.write(DESCRIPTION)

    with st.sidebar:
        st.header("Configuration")
        provider = st.selectbox("Provider", ["OpenAI"], index=0)
        st.session_state["provider"] = provider

        vector_store_type = st.selectbox("Vector store", ["FAISS", "Pinecone"], index=0 if st.session_state["vector_store_type"] == "FAISS" else 1)
        st.session_state["vector_store_type"] = vector_store_type

        pinecone_index = st.text_input("Pinecone index name", value=os.environ.get("PINECONE_INDEX", "rag-docs"))
        pinecone_namespace = st.text_input("Pinecone namespace", value=os.environ.get("PINECONE_NAMESPACE", "default"))
        reuse_index = st.checkbox("Reuse existing Pinecone index if available", value=True)

        chunk_size = st.slider("Chunk size", min_value=300, max_value=1500, value=800, step=100)
        chunk_overlap = st.slider("Chunk overlap", min_value=50, max_value=300, value=100, step=25)

        if provider == "OpenAI":
            openai_models = ["gpt-4.1-mini", "gpt-4o-mini", "gpt-3.5-turbo"]
            model_name = st.selectbox(
                "OpenAI model",
                openai_models,
                index=openai_models.index(st.session_state["model_name"]) if st.session_state["model_name"] in openai_models else 0,
            )
            openai_key = st.text_input("OpenAI API Key", type="password", value=os.environ.get("OPENAI_API_KEY", ""))
            if openai_key:
                os.environ["OPENAI_API_KEY"] = openai_key

        st.session_state["model_name"] = model_name

    st.markdown("## Upload documents")
    uploaded_files = st.file_uploader(
        "Upload PDFs, text files, or DOCX documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )

    if st.button("Build knowledge base"):
        if not uploaded_files:
            st.warning("Please upload at least one document before building the knowledge base.")
        else:
            with st.spinner("Extracting text, splitting content, and building the vector store..."):
                documents = load_documents(uploaded_files)
                if not documents:
                    st.error("Unable to read any content from the uploaded files.")
                    return

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    length_function=len,
                )
                chunks = splitter.split_documents(documents)
                embeddings = get_embeddings(provider)
                vector_store = create_vector_store(
                    chunks,
                    embeddings=embeddings,
                    use_pinecone=(vector_store_type == "Pinecone"),
                    pinecone_index=pinecone_index,
                    pinecone_namespace=pinecone_namespace,
                    overwrite=not reuse_index,
                )

                if vector_store is not None:
                    st.session_state["vector_store"] = vector_store
                    st.session_state["chat_history"] = []
                    st.success("Knowledge base built successfully.")
                    st.write(f"Documents loaded: {len(documents)}")
                    st.write(f"Chunks created: {len(chunks)}")
                else:
                    st.error("Failed to create the vector store.")

    if st.session_state["vector_store"] is not None:
        question = st.text_input("Ask a question about your documents")
        if st.button("Answer") and question:
            with st.spinner("Generating a response from the knowledge base..."):
                qa = get_retrieval_chain(provider, model_name, st.session_state["vector_store"])
                if qa is not None:
                    result = qa({"query": question})
                    answer = result.get("result", "No answer returned.")
                    sources = result.get("source_documents", [])
                    st.session_state["chat_history"].append({"user": question, "assistant": answer})
                    st.markdown("### Answer")
                    st.write(answer)
                    render_sources(sources)
                else:
                    st.error("Unable to create the retrieval chain with the current provider.")

    if st.session_state["chat_history"]:
        st.markdown("## Conversation")
        render_chat_history()

    if st.button("Reset conversation"):
        st.session_state["chat_history"] = []
        st.experimental_rerun()

    st.markdown("---")
    st.markdown(
        "#### Deployment notes\n"
        "This app is ready for Hugging Face Spaces with Streamlit. "
        "Set `OPENAI_API_KEY` for OpenAI or `GOOGLE_API_KEY` for Gemini, and add Pinecone secrets if using Pinecone."
    )


if __name__ == "__main__":
    main()
