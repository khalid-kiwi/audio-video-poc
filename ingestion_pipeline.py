import os
import logging
import asyncio
from typing import List, Optional
from typing_extensions import TypedDict
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGEngine, PGVectorStore

# ------------------------------
# State Schema
# ------------------------------
class IngestState(TypedDict):
    excel_path: str
    docs: Optional[List[Document]]
    chunks: Optional[List[Document]]
    pg_engine: Optional[PGEngine]
    pg_store: Optional[PGVectorStore]

# ------------------------------
# Step 1: Load Excel
# ------------------------------
def load_excel(state: IngestState) -> IngestState:
    """
    Load the Excel file and parse into Document objects.
    Each row becomes one Document with video_description as content and other fields as metadata.
    """
    try:
        import pandas as pd
        # The actual header is at row index 3 → skip the first 4 header lines (0,1,2,3)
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
                doc = Document(page_content=row["video_description"], metadata=metadata)
                docs.append(doc)
            except Exception as inner_e:
                logging.warning(f"Skipping invalid row due to error: {inner_e}")
        state["docs"] = docs
        logging.info(f"✅ Loaded {len(docs)} valid documents from Excel.")
    except Exception as e:
        logging.error(f"Failed to load Excel: {e}")
        state["docs"] = []
    return state

# ------------------------------
# Step 2: Chunk Documents
# ------------------------------
def chunk_documents(state: IngestState) -> IngestState:
    """Split documents into smaller chunks."""
    docs = state.get("docs", [])
    if not docs:
        state["chunks"] = []
        return state

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    for chunk in chunks:
        chunk.metadata = chunk.metadata or {}
    state["chunks"] = chunks
    return state

# ------------------------------
# Step 3: Initialize PGVectorStore
# ------------------------------
async def async_init_pgvector_store(state: IngestState) -> IngestState:
    """Create PGVectorStore and table if not exist."""
    load_dotenv()

    POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
    POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")
    POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
    POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", 5432))
    POSTGRES_DB = os.getenv("POSTGRES_DB", "postgres")

    conn_str = (
        f"postgresql+asyncpg://{POSTGRES_USER}:{POSTGRES_PASSWORD}@"
        f"{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    )

    try:
        pg_engine = PGEngine.from_connection_string(url=conn_str)
        state["pg_engine"] = pg_engine

        VECTOR_SIZE = 1536
        # Skip creation if table already exists
        try:
            await pg_engine.ainit_vectorstore_table(
                table_name="video_vectors",
                vector_size=VECTOR_SIZE
            )
        except Exception as table_error:
            if "already exists" in str(table_error):
                logging.info("✅ Table already exists, skipping creation.")
            else:
                raise table_error

        embedding = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        pg_store = await PGVectorStore.create(
            engine=pg_engine,
            table_name="video_vectors",
            embedding_service=embedding
        )
        state["pg_store"] = pg_store
    except Exception as e:
        logging.error(f"Failed to initialize PGVectorStore: {e}")
        state["pg_store"] = None
    return state

# ------------------------------
# Step 4: Index Chunks into PGVector
# ------------------------------
async def async_index_chunks(state: IngestState) -> IngestState:
    """Embed and store documents into PGVector."""
    pg_store: PGVectorStore = state.get("pg_store")
    chunks = state.get("chunks", [])
    if not chunks or not pg_store:
        logging.warning("No chunks or pg_store available for indexing.")
        return state

    try:
        await pg_store.aadd_documents(chunks)  # Use async method
        logging.info(f"✅ Indexed {len(chunks)} document chunks into pgvector.")
    except Exception as e:
        logging.error(f"Failed to index chunks: {e}")
    return state

# ------------------------------
# Build LangGraph
# ------------------------------
ingest_graph = StateGraph(IngestState)
ingest_graph.add_node("LoadExcel", load_excel)
ingest_graph.add_node("ChunkDocs", chunk_documents)
ingest_graph.add_node("InitPG", async_init_pgvector_store)
ingest_graph.add_node("IndexDocs", async_index_chunks)

ingest_graph.add_edge(START, "LoadExcel")
ingest_graph.add_edge("LoadExcel", "ChunkDocs")
ingest_graph.add_edge("ChunkDocs", "InitPG")
ingest_graph.add_edge("InitPG", "IndexDocs")
ingest_graph.add_edge("IndexDocs", END)

# ------------------------------
# Run Pipeline
# ------------------------------
async def run_pipeline(excel_path: str):
    state: IngestState = {"excel_path": excel_path}
    state = load_excel(state)
    state = chunk_documents(state)
    state = await async_init_pgvector_store(state)
    state = await async_index_chunks(state)
    return state

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    excel_path = "narrative-synthetic-data-500.xlsx"
    asyncio.run(run_pipeline(excel_path))
