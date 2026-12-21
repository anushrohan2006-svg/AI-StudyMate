import numpy as np
import faiss
from google.genai import types


EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"


def create_embeddings(client, chunks):

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=chunks,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=768
        )
    )

    vectors = np.array(
        [item.values for item in response.embeddings],
        dtype="float32"
    )

    faiss.normalize_L2(vectors)

    return vectors


def create_vector_store(client, chunks):

    vectors = create_embeddings(client, chunks)

    index = faiss.IndexFlatIP(768)

    index.add(vectors)

    return index


def search_documents(client, index, chunks, question):

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768
        )
    )

    query_vector = np.array(
        [response.embeddings[0].values],
        dtype="float32"
    )

    faiss.normalize_L2(query_vector)

    scores, indices = index.search(query_vector, 3)

    results = [
        chunks[i]
        for i in indices[0]
        if i >= 0
    ]

    return "\n\n".join(results)


def generate_pdf_answer(client, context, question):

    prompt = f"""
    You are an AI Study Assistant.

    Answer the student's question using the
    following PDF content.

    PDF CONTENT:
    {context}

    STUDENT QUESTION:
    {question}

    Instructions:
    - Use simple English.
    - Give clear explanations.
    - Use examples where necessary.
    - If the answer is not available in the PDF,
      clearly say so.
    """

    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt
    )

    return response.text