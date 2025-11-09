import os
import logging
import asyncio
from typing import List, Optional
from typing_extensions import TypedDict
from dotenv import load_dotenv
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.node_parser import SentenceSplitter
import pandas as pd

class HybridIngestState(TypedDict):
    excel_path: str
    docs: Optional[List[Document]]
    chunks: Optional[List[Document]]
    vector_store: Optional[PGVectorStore]
    vector_index: Optional[VectorStoreIndex]

def load_excel(state: HybridIngestState) -> HybridIngestState:
    """
    Load the Excel file and parse into Document objects.
    Each row becomes one Document with video_description as content and other fields as metadata.
    """
    try:
        # Skip the first 4 header lines as in original pipeline
        df = pd.read_excel(state["excel_path"], skiprows=4)
        df.columns = [
            "id", "datetime", "user_id", "device_id", "location",
            "video_description", "duration_ms", "frame_count",
            "resolution", "format"
        ]

        # Drop any empty rows
        df = df[df['video_description'].notna()]

        docs = []
        for _, row in df.iterrows():
            try:
                metadata = {
                    "id": str(row["id"]),
                    "datetime": str(row["datetime"]),
                    "user_id": str(row["user_id"]),
                    "device_id": str(row["device_id"]),
                    "location": str(row["location"]),
                    "duration_ms": int(row["duration_ms"]),
                    "frame_count": int(row["frame_count"]),
                    "resolution": str(row["resolution"]),
                    "format": str(row["format"])
                }
                # ✅ Use text= for llama_index Document
                doc = Document(text=row["video_description"], metadata=metadata)
                docs.append(doc)
            except Exception as inner_e:
                logging.warning(f"Skipping invalid row due to error: {inner_e}")
        
        state["docs"] = docs
        logging.info(f"✅ Loaded {len(docs)} valid documents from Excel.")
    except Exception as e:
        logging.error(f"Failed to load Excel: {e}")
        state["docs"] = []
    return state


def process_documents(state: HybridIngestState) -> HybridIngestState:
    """
    Process documents into chunks that are optimized for hybrid search.
    Uses sentence splitting for more natural text segments.
    """
    docs = state.get("docs", [])
    if not docs:
        state["chunks"] = []
        return state

    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50, separator=" ")

    chunks = []
    for doc in docs:
        try:
            # ✅ Use doc.text (not page_content)
            doc_chunks = splitter.split_text(doc.text)
            for chunk in doc_chunks:
                chunks.append(Document(text=chunk, metadata=doc.metadata))
        except Exception as e:
            logging.warning(f"Error splitting document: {e}")

    state["chunks"] = chunks
    logging.info(f"✅ Created {len(chunks)} chunks from {len(docs)} documents.")
    return state


async def init_vector_store(state: HybridIngestState) -> HybridIngestState:
    """Initialize the vector store with hybrid search capabilities."""
    load_dotenv()

    POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
    POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")
    POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
    POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", 5432))
    POSTGRES_DB = os.getenv("POSTGRES_DB", "postgres")

    try:
        # Initialize vector store with hybrid search enabled
        vector_store = PGVectorStore.from_params(
            database=POSTGRES_DB,
            host=POSTGRES_HOST,
            password=POSTGRES_PASSWORD,
            port=POSTGRES_PORT,
            user=POSTGRES_USER,
            table_name="video_vectors_hybrid",
            embed_dim=1536,  # OpenAI embedding dimension
            hybrid_search=True,  # Enable hybrid search
            text_search_config="english",  # Configure for English text
            hnsw_kwargs={
                "hnsw_m": 16,
                "hnsw_ef_construction": 64,
                "hnsw_ef_search": 40,
                "hnsw_dist_method": "vector_cosine_ops",
            }
        )
        
        state["vector_store"] = vector_store
        logging.info("✅ Initialized PGVectorStore with hybrid search capabilities.")
    except Exception as e:
        logging.error(f"Failed to initialize PGVectorStore: {e}")
        state["vector_store"] = None
    
    return state


async def index_documents(state: HybridIngestState) -> HybridIngestState:
    """Index documents into the vector store with both vector and text search capabilities."""
    chunks = state.get("chunks", [])
    vector_store = state.get("vector_store")
    
    if not chunks or not vector_store:
        logging.warning("No chunks or vector store available for indexing.")
        return state

    try:
        # Initialize embedding model
        embed_model = OpenAIEmbedding(
            model="text-embedding-3-small",
            api_key=os.getenv("OPENAI_API_KEY")
        )

        # Create storage context and index
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        # Create index and add documents
        index = VectorStoreIndex.from_documents(
            chunks,
            storage_context=storage_context,
            embed_model=embed_model,
            show_progress=True
        )
        
        state["vector_index"] = index
        logging.info(f"✅ Indexed {len(chunks)} chunks into hybrid search store.")
    except Exception as e:
        logging.error(f"Failed to index documents: {e}")
        state["vector_index"] = None
    
    return state


async def run_hybrid_ingestion(excel_path: str) -> HybridIngestState:
    """Run the complete hybrid ingestion pipeline."""
    state: HybridIngestState = {"excel_path": excel_path}
    
    # Sequential processing steps
    state = load_excel(state)
    state = process_documents(state)
    
    # Async processing steps
    state = await init_vector_store(state)
    state = await index_documents(state)
    
    return state


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    excel_path = "narrative-synthetic-data-500.xlsx"
    
    state = asyncio.run(run_hybrid_ingestion(excel_path))
    
    if state.get("vector_index"):
        print("\n✅ Hybrid ingestion pipeline completed successfully!")
        print(f"Total documents processed: {len(state.get('docs', []))}")
        print(f"Total chunks created: {len(state.get('chunks', []))}")
    else:
        print("\n❌ Hybrid ingestion pipeline failed. Check the logs for details.")
