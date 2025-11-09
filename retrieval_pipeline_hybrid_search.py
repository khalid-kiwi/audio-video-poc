import os
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core.query_engine import RetrieverQueryEngine


def init_vector_store() -> PGVectorStore:
    load_dotenv()

    return PGVectorStore.from_params(
        database=os.getenv("POSTGRES_DB", "postgres"),
        host=os.getenv("POSTGRES_HOST", "localhost"),
        password=os.getenv("POSTGRES_PASSWORD", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", 5432)),
        user=os.getenv("POSTGRES_USER", "postgres"),
        table_name="data_video_vectors_hybrid",
        embed_dim=1536,
        hybrid_search=True,
        text_search_config="english",
    )


def hybrid_search(query: str):
    vector_store = init_vector_store()

    # Configure LLM + Embedding globally (✅ new way)
    Settings.embed_model = OpenAIEmbedding(
        model="text-embedding-3-small",
        api_key=os.getenv("OPENAI_API_KEY")
    )

    Settings.llm = OpenAI(
        model="gpt-4o-mini",
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0
    )

    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
    )

    retriever = index.as_retriever(
        vector_store_query_mode="hybrid",  # ✅ built-in hybrid mode
        similarity_top_k=5
    )

    print('--------------->> ',retriever)

    # ✅ No llm argument here anymore
    query_engine = RetrieverQueryEngine(retriever=retriever)

    response = query_engine.query(query)

    print("\n🔍 Query:", query)
    print("\n📝 Answer:", str(response))
    print("\n📚 Sources:")
    for node in response.source_nodes:
        print(f"- {node.text[:150]}...")


if __name__ == "__main__":
    test_query = "who asked to schedule a follow up meeting?"
    hybrid_search(test_query)
