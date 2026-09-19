import os
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Determine the root directory of the workspace ('aeris')
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

# 2. Define absolute paths based on project root
BASE_DOC_DIR = os.path.join(PROJECT_ROOT, "RAGKnowlegdeBase")
VECTOR_DB_DIR = os.path.join(PROJECT_ROOT, "vectorstore", "aeris_chroma_db")

def build_vector_database():
    all_chunks = []
    
    # 500 characters chunk size with 50 characters overlap
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len
    )
    
    print("==================================================")
    print("🚀 Starting AERIS RAG Ingestion Pipeline...")
    print(f"📁 Target Document Directory: {BASE_DOC_DIR}")
    print("==================================================")
    
    if not os.path.exists(BASE_DOC_DIR):
        print(f"❌ Error: Directory '{BASE_DOC_DIR}' does not exist.")
        return

    # Find all PDFs recursively inside subfolders
    pdf_files = glob.glob(os.path.join(BASE_DOC_DIR, "**", "*.pdf"), recursive=True)
    
    if not pdf_files:
        print(f"❌ Error: No PDF files found inside '{BASE_DOC_DIR}'.")
        return

    print(f"📄 Found {len(pdf_files)} PDF document(s) to process:\n")
    
    for file_path in pdf_files:
        filename = os.path.basename(file_path)
        subfolder = os.path.basename(os.path.dirname(file_path))
        
        print(f" Processing: {filename} (Folder: {subfolder})")
        
        try:
            loader = PyPDFLoader(file_path)
            pages = loader.load()
            
            # Tag metadata on page chunks
            for page in pages:
                page.metadata["source_doc"] = filename
                page.metadata["category"] = subfolder
                
            chunks = text_splitter.split_documents(pages)
            all_chunks.extend(chunks)
            print(f"   └── Generated {len(chunks)} text chunks.")
        except Exception as e:
            print(f"   ⚠️ Failed to read '{filename}': {e}")

    print("\n--------------------------------------------------")
    print(f"📊 Total Chunks Generated Across All PDFs: {len(all_chunks)}")
    print("--------------------------------------------------")

    if not all_chunks:
        print("❌ Error: No text chunks extracted. Aborting vector store creation.")
        return

    # Load local embedding model (bge-small-en-v1.5)
    print("🧠 Loading Embedding Model (bge-small-en-v1.5)...")
    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    # Save to ChromaDB
    print(f"💾 Saving Persistent Chroma Vector Database to '{VECTOR_DB_DIR}'...")
    vector_store = Chroma.from_documents(
        documents=all_chunks,
        embedding=embedding_model,
        persist_directory=VECTOR_DB_DIR
    )
    
    print("==================================================")
    print("✅ Ingestion Complete! Vector DB is ready.")
    print("==================================================")

if __name__ == "__main__":
    build_vector_database()