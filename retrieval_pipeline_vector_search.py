# retrieval_pipeline.py
from typing import List, Optional
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_postgres import PGEngine, PGVectorStore
import os
import logging
import asyncio
from dotenv import load_dotenv

class RetrievalState(TypedDict):
    query: str
    query_embedding: Optional[List[float]]
    retrieved_docs: Optional[List[Document]]
    answer: Optional[str]
    pg_engine: Optional[PGEngine]
    pg_store: Optional[PGVectorStore]

def init_vector_store(state: RetrievalState) -> RetrievalState:
    """
    Initialize connection to the PGVectorStore (same table as ingestion).
    """
    load_dotenv()
    POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
    POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")
    POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
    POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", 5432))
    POSTGRES_DB = os.getenv("POSTGRES_DB", "postgres")
    connection_string = (
        f"postgresql+asyncpg://{POSTGRES_USER}:{POSTGRES_PASSWORD}@"
        f"{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    )
    try:
        pg_engine = PGEngine.from_connection_string(url=connection_string)
        state["pg_engine"] = pg_engine
        embedding = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=os.getenv("OPENAI_API_KEY"))
        pg_store = asyncio.get_event_loop().run_until_complete(
            PGVectorStore.create(
                engine=pg_engine,
                table_name="video_vectors",
                embedding_service=embedding
            )
        )
        state["pg_store"] = pg_store
    except Exception as e:
        logging.error(f"Failed to initialize PGVectorStore: {e}")
        state["pg_store"] = None
    return state

def embed_query(state: RetrievalState) -> RetrievalState:
    """
    Embed the user query into a vector.
    """
    query = state["query"]
    try:
        embedding = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=os.getenv("OPENAI_API_KEY"))
        state["query_embedding"] = embedding.embed_query(query)
    except Exception as e:
        logging.error(f"Failed to embed query: {e}")
        state["query_embedding"] = None
    return state

def retrieve_documents(state: RetrievalState) -> RetrievalState:
    """
    Retrieve top-k similar document chunks from the vector store.
    """
    pg_store: PGVectorStore = state["pg_store"]
    query_vec = state["query_embedding"]
    if not query_vec or not pg_store:
        state["retrieved_docs"] = []
        return state
    try:
        docs = pg_store.similarity_search_by_vector(query_vec, k=5)
        state["retrieved_docs"] = docs
    except Exception as e:
        logging.error(f"Failed to retrieve documents: {e}")
        state["retrieved_docs"] = []
    return state

def generate_answer(state: RetrievalState) -> RetrievalState:
    """
    Generate a response using GPT-4, given the query and retrieved document content.
    """
    query = state["query"]
    docs = state.get("retrieved_docs", [])
    
    # Construct context from retrieved documents
    context = "\n".join([doc.page_content for doc in docs])
    
    system_prompt = (
        "You are an AI assistant that answers questions based on provided context."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {query}"
    
    try:
        chat = ChatOpenAI(
            model_name="gpt-4o-mini",  # lightweight, faster version of GPT-4
            temperature=0.0,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        # ✅ Correct invocation syntax in latest LangChain
        response = chat.invoke(messages)
        state["answer"] = response.content
    except Exception as e:
        import traceback
        logging.error(f"Failed to generate answer: {e}\n{traceback.format_exc()}")
        state["answer"] = "Error generating answer."
    
    return state

# Build LangGraph workflow for retrieval
retrieval_graph = StateGraph(RetrievalState)
retrieval_graph.add_node("InitStore", init_vector_store)
retrieval_graph.add_node("EmbedQuery", embed_query)
retrieval_graph.add_node("RetrieveDocs", retrieve_documents)
retrieval_graph.add_node("GenerateAnswer", generate_answer)
retrieval_graph.add_edge(START, "InitStore")
retrieval_graph.add_edge("InitStore", "EmbedQuery")
retrieval_graph.add_edge("EmbedQuery", "RetrieveDocs")
retrieval_graph.add_edge("RetrieveDocs", "GenerateAnswer")
retrieval_graph.add_edge("GenerateAnswer", END)

# ✅ Compile the graph before invoking
app = retrieval_graph.compile()

# Example usage
state = {"query": "Based on the audio conversation between Priya, Raj, and Ava about scheduling a follow-up meeting, which video scene is likely playing during this exchange?"}
result = app.invoke(state)
print(result["answer"])
