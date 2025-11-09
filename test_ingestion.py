import os
import json
import random
import psycopg2
import pandas as pd
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

# ===========================================
#  Helper: Generate a 16-digit random ID (string)
# ===========================================
def generate_16_digit_id():
    return str(random.randint(10**15, 10**16 - 1))

# ===========================================
#  File paths
# ===========================================
audio_file = '/home/kiwitech/Downloads/asad-bhai/narrative-synthetic-data-500_Audio.csv'
video_file = '/home/kiwitech/Downloads/asad-bhai/narrative-synthetic-data-500_Video.csv'

# ===========================================
#  Initialize Hugging Face token and embeddings
# ===========================================

embedding_model_name = "google/embeddinggemma-300m"

# Embedding model for child chunks
gemma_embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

# Semantic chunker setup
chunker = SemanticChunker(
    embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"),
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=95
)

# ===========================================
#  Load and merge CSV files
# ===========================================
audio_df = pd.read_csv(audio_file, encoding='latin1')
video_df = pd.read_csv(video_file, encoding='latin1')

merged_df = pd.merge(audio_df, video_df, on='datetime', how='inner')
merged_df['combined_description'] = (
    'Audio Transcription: ' + merged_df['transcription'] +
    ' | Video Description: ' + merged_df['video_description']
)

# ===========================================
#  PostgreSQL Database Setup
# ===========================================
DB_CONFIG = {
    "host": "localhost",
    "port": "5432",
    "database": "postgres",
    "user": "postgres",
    "password": "kiwitech"
}

# Connect to PostgreSQL
conn = psycopg2.connect(**DB_CONFIG)
cursor = conn.cursor()

# Enable pgvector (if not already)
cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")

# Create table if it doesn’t exist
cursor.execute("""
CREATE TABLE IF NOT EXISTS audio_video_combined_new (
    id TEXT PRIMARY KEY,
    parent_chunk_id TEXT,
    child_chunk_id TEXT,
    parent_chunk_text TEXT,
    child_chunk_text TEXT,
    video_description TEXT,
    embedding VECTOR(768)  -- 768 dimensions for embeddinggemma-300m
);
""")
conn.commit()

# ===========================================
#  Process, chunk, embed, and insert
# ===========================================
for parent_idx, row in enumerate(merged_df.iterrows(), 1):
    _, row = row
    parent_chunk_id = f"chunk_{parent_idx}"
    parent_chunk_text = row['combined_description']

    # Split into audio + video
    parts = parent_chunk_text.split(' | ')
    audio_part = parts[0].replace('Audio Transcription: ', '')
    video_description = parts[1].replace('Video Description: ', '')

    # Create semantic chunks from audio text
    child_chunks = chunker.split_text(audio_part)

    for child_idx, child_text in enumerate(child_chunks, 1):
        embedding_vector = gemma_embeddings.embed_query(child_text)
        record_id = generate_16_digit_id()

        # Insert one row at a time
        cursor.execute("""
            INSERT INTO audio_video_combined_new
            (id, parent_chunk_id, child_chunk_id, parent_chunk_text, child_chunk_text, video_description, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO NOTHING;
        """, (
            record_id,
            parent_chunk_id,
            f"{parent_chunk_id}_{child_idx}",
            parent_chunk_text,
            child_text,
            video_description,
            embedding_vector
        ))
        conn.commit()

print("✅ All embeddings inserted successfully into audio_video_combined_new")

# Close connection
cursor.close()
conn.close()
