import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

import os
from dotenv import load_dotenv

# Load variables from .env file
load_dotenv()

# Access key cleanly
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("❌ GROQ_API_KEY is missing! Please check your .env file.")

# Updated path resolution in agent scripts
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

# Correct relative paths
UNIFIED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "outputs", "AERIS_unified_engine_output.csv")
VECTOR_DB_DIR = os.path.join(PROJECT_ROOT, "vectorstore", "aeris_chroma_db")

def create_groq_rag_chain():
    print("🧠 Loading Local Embeddings (bge-small-en-v1.5)...")
    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    # 3. Connect to Persistent Chroma DB
    print(f"💾 Connecting to Vector Database at '{VECTOR_DB_DIR}'...")
    vector_store = Chroma(
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embedding_model
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # 4. Strict Military SOP Grounding System Prompt
    system_prompt = (
        "You are the AERIS AI Decision-Support Agent for Military UAV Engine Maintenance.\n"
        "Use ONLY the provided context from military airworthiness directives and Lycoming engine manuals to answer the query.\n"
        "If the context does not contain enough information, state that clearly. Do NOT invent procedures.\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 5. Initialize Free Groq Model with direct API Key
    print("🚀 Initializing Free Groq LLM (llama-3.3-70b-versatile)...")
    llm = ChatGroq(
        model_name="openai/gpt-oss-120b",
        temperature=0.0,
        groq_api_key=GROQ_API_KEY
    )

    # 6. Construct Retrieval Chain
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

if __name__ == "__main__":
    print("==================================================")
    print("⚡ Starting AERIS Groq RAG Query Test...")
    print("==================================================")
    
    chain = create_groq_rag_chain()
    
    if chain:
        test_query = "What actions are required when an engine experiences an EGT thermal excursion during flight?"
        print(f"\n❓ Query: '{test_query}'\n")
        
        response = chain.invoke({"input": test_query})
        
        print("==================================================")
        print("🤖 AERIS AGENT RESPONSE (Powered by Groq)")
        print("==================================================")
        print(response["answer"])
        print("\n📚 SOURCE DOCUMENTS USED:")
        for doc in response["context"]:
            source = doc.metadata.get('source_doc', 'Unknown')
            page = doc.metadata.get('page', 'N/A')
            print(f"- Document: {source} | Page: {page}")
        print("==================================================")