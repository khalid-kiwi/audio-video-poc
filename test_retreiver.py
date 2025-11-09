import psycopg2
import random
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv() 

# -------------------------------
# Database Config
# -------------------------------
DB_CONFIG = {
    "host": "localhost",
    "port": "5432",
    "database": "postgres",
    "user": "postgres",
    "password": "kiwitech"
}
TABLE_NAME = "audio_video_combined_new"

# -------------------------------
# Embedding Model (Gemma)
# -------------------------------
embedding_model_name = "google/embeddinggemma-300m"
embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

# -------------------------------
# Helper: Generate random 16-digit ID
# -------------------------------
def generate_16_digit_id():
    return str(random.randint(10**15, 10**16 - 1))

# -------------------------------
# Retriever Function
# -------------------------------
def retrieve_similar_chunks(query, top_k=5):
    query_embedding = embeddings.embed_query(query)
    vector_str = "[" + ",".join([str(x) for x in query_embedding]) + "]"

    conn = psycopg2.connect(**DB_CONFIG)
    cursor = conn.cursor()

    cursor.execute(f"""
        SELECT id, parent_chunk_id, parent_chunk_text, video_description
        FROM {TABLE_NAME}
        ORDER BY embedding <-> '{vector_str}'::vector
        LIMIT %s;
    """, (top_k,))

    results = cursor.fetchall()
    cursor.close()
    conn.close()

    # Deduplicate parent chunks
    seen_parents = set()
    unique_contexts = []
    for r in results:
        parent_id = r[1]
        if parent_id not in seen_parents:
            seen_parents.add(parent_id)
            unique_contexts.append({
                "parent_chunk_text": r[2],
                "video_description": r[3]
            })

    return unique_contexts

# -------------------------------
# Generate Response (OpenAI)
# -------------------------------
def generate_response_openai(query, contexts):
    context_text = "\n\n".join([
        f"- Parent Chunk: {ctx['parent_chunk_text']}\n  Video Description: {ctx['video_description']}"
        for ctx in contexts
    ])

    system_prompt = (
        "You are an intelligent assistant that answers questions using the provided context. "
        "Only use the context information to generate accurate, concise responses."
    )

    user_prompt = f"""
Context:
{context_text}

Question:
{query}

Answer:
"""

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3,
    )

    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ])

    return response.content.strip()

# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    user_query = input("Enter your query: ").strip()

    print("\n🔍 Retrieving relevant data from pgvector...")
    retrieved_contexts = retrieve_similar_chunks(user_query, top_k=5)
    print(f"✅ Retrieved {len(retrieved_contexts)} unique parent chunks")

    print("\n🧠 Generating response from OpenAI...")
    final_response = generate_response_openai(user_query, retrieved_contexts)

    print("\n================= RESPONSE =================")
    print(final_response)
    print("===========================================")
