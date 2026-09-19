import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Resolve paths relative to workspace root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
VECTOR_DB_DIR = os.path.join(PROJECT_ROOT, "vectorstore", "aeris_chroma_db")

def test_retrieval():
    print("==================================================")
    print("🔍 Testing AERIS RAG Vector Database Retrieval...")
    print(f"📁 Database Location: {VECTOR_DB_DIR}")
    print("==================================================")

    if not os.path.exists(VECTOR_DB_DIR):
        print(f"❌ Error: Vector database not found at '{VECTOR_DB_DIR}'. Run build_rag_vectorstore.py first.")
        return

    # 2. Load Local Embedding Model
    print("🧠 Loading Embedding Model (bge-small-en-v1.5)...")
    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    # 3. Connect to Persistent Chroma DB
    vector_store = Chroma(
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embedding_model
    )

    # 4. Define Test Domain Query
    query = "What are the recommended operating limits or safety procedures for high EGT thermal excursion in Lycoming engines?"
    print(f"\n❓ Query: '{query}'\n")

    # 5. Retrieve Top 3 Relevant Context Chunks
    results = vector_store.similarity_search(query, k=3)

    print("==================================================")
    print("🔎 RETRIEVED SEARCH RESULTS")
    print("==================================================")
    for i, doc in enumerate(results, 1):
        source = doc.metadata.get('source_doc', 'Unknown')
        category = doc.metadata.get('category', 'Unknown')
        page = doc.metadata.get('page', 'Unknown')
        
        print(f"\n[Result {i}] Document: {source} | Category: {category} | Page: {page}")
        print("-" * 50)
        print(f"{doc.page_content.strip()}")
        print("-" * 50)

if __name__ == "__main__":
    test_retrieval()