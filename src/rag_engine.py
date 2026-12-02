
import os
import uuid

import pymupdf as fitz
import chromadb
from google import genai
from google.genai import types


# -------------------------------
# Configuration
# -------------------------------

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"

DATABASE_PATH = "database/chroma_db"
COLLECTION_NAME = "machineguard_manuals"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
BATCH_SIZE = 16
TOP_K = 4


# -------------------------------
# Initialize Gemini and ChromaDB
# -------------------------------

def initialize_clients(api_key):
    if not api_key:
        raise ValueError(
            "Gemini API key is missing. Check your .env file."
        )

    gemini_client = genai.Client(api_key=api_key)

    chroma_client = chromadb.PersistentClient(
        path=DATABASE_PATH
    )

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return gemini_client, collection


# -------------------------------
# Extract text from PDF
# -------------------------------

def extract_pdf_pages(pdf_bytes):
    pages = []

    pdf_document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    try:
        for page_index, page in enumerate(pdf_document):
            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "page": page_index + 1,
                    "text": text
                })
    finally:
        pdf_document.close()

    return pages


# -------------------------------
# Split text into chunks
# -------------------------------

def split_text(text):
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + CHUNK_SIZE, text_length)

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == text_length:
            break

        start = end - CHUNK_OVERLAP

    return chunks


# -------------------------------
# Generate Gemini embeddings
# -------------------------------

def generate_embeddings(
    gemini_client,
    texts,
    task_type
):
    response = gemini_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    return [
        embedding.values
        for embedding in response.embeddings
    ]


# -------------------------------
# Process and store PDF
# -------------------------------

def process_pdf(
    gemini_client,
    collection,
    pdf_bytes,
    filename
):
    pages = extract_pdf_pages(pdf_bytes)

    if not pages:
        raise ValueError(
            "No readable text found in this PDF. "
            "It may be a scanned PDF."
        )

    documents = []
    metadatas = []

    for page_data in pages:
        chunks = split_text(page_data["text"])

        for chunk_index, chunk in enumerate(chunks):
            documents.append(chunk)

            metadatas.append({
                "source": filename,
                "page": page_data["page"],
                "chunk": chunk_index
            })

    if not documents:
        raise ValueError("No text chunks were generated.")

    # Remove previously indexed chunks from this file.
    existing = collection.get(
        where={"source": filename}
    )

    if existing["ids"]:
        collection.delete(
            ids=existing["ids"]
        )

    # Embed and store in batches.
    total_chunks = len(documents)

    for start in range(0, total_chunks, BATCH_SIZE):
        end = start + BATCH_SIZE

        batch_documents = documents[start:end]
        batch_metadatas = metadatas[start:end]

        embeddings = generate_embeddings(
            gemini_client,
            batch_documents,
            "RETRIEVAL_DOCUMENT"
        )

        ids = [
            str(uuid.uuid4())
            for _ in batch_documents
        ]

        collection.add(
            ids=ids,
            documents=batch_documents,
            metadatas=batch_metadatas,
            embeddings=embeddings
        )

    return {
        "filename": filename,
        "pages": len(pages),
        "chunks": total_chunks
    }


# -------------------------------
# Retrieve relevant documents
# -------------------------------

def retrieve_documents(
    gemini_client,
    collection,
    question,
    top_k=TOP_K
):
    if collection.count() == 0:
        return []

    query_embeddings = generate_embeddings(
        gemini_client,
        [question],
        "RETRIEVAL_QUERY"
    )

    results = collection.query(
        query_embeddings=query_embeddings,
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved = []

    if not results["documents"]:
        return retrieved

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved.append({
            "text": document,
            "source": metadata.get("source", "Unknown"),
            "page": metadata.get("page", "Unknown"),
            "distance": distance
        })

    return retrieved


# -------------------------------
# Generate answer using Gemini
# -------------------------------

def generate_answer(
    gemini_client,
    question,
    retrieved_documents
):
    if not retrieved_documents:
        return (
            "I could not find relevant information in the "
            "uploaded maintenance manuals. Please upload "
            "a relevant manual or ask a different question."
        )

    context_parts = []

    for index, item in enumerate(retrieved_documents, start=1):
        context_parts.append(
            f"[Source {index}: {item['source']}, "
            f"Page {item['page']}]\n"
            f"{item['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are MachineGuard AI, an industrial maintenance
information assistant.

Answer the user's question using ONLY the context
provided below.

Rules:
1. Do not invent technical facts or procedures.
2. If the context does not contain the answer, clearly
   say that the uploaded manuals do not provide enough
   information.
3. Explain the answer in simple English.
4. Mention the source filename and page number when
   referring to information.
5. Never recommend bypassing machine safety systems.
6. Do not present generated advice as a replacement
   for a qualified maintenance technician.
7. If a procedure is safety-critical, advise the user
   to follow the official manual and site safety rules.

CONTEXT:
{context}

USER QUESTION:
{question}

Provide a clear and helpful answer:
"""

    response = gemini_client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    answer = response.text

    if not answer:
        return "The AI could not generate an answer. Please try again."

    return answer


# -------------------------------
# Complete RAG question-answering
# -------------------------------

def answer_question(
    gemini_client,
    collection,
    question
):
    retrieved_documents = retrieve_documents(
        gemini_client,
        collection,
        question
    )

    answer = generate_answer(
        gemini_client,
        question,
        retrieved_documents
    )

    return answer, retrieved_documents
