import os
import time
from tenacity import retry, stop_after_attempt, wait_exponential
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

# Load environment variables
load_dotenv()

# Configuration
PDF_PATH = "الامتحان_فيزياء_2_ثانوي_ترم_1_ذاكرولي_251119_162932 occccr.pdf"
DB_DIR = "chroma_db"

def ingest_data():
    if not os.path.exists(PDF_PATH):
        print(f"Error: {PDF_PATH} not found.")
        return
    
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GOOGLE_API_KEY not found.")
        return

    print("Loading PDF...")
    loader = PyPDFLoader(PDF_PATH)
    raw_docs = loader.load()
    print(f"Loaded {len(raw_docs)} pages.")

    print("Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=100,
        length_function=len,
    )
    docs = text_splitter.split_documents(raw_docs)
    print(f"Created {len(docs)} chunks.")

    print("Initializing Google Embeddings (models/text-embedding-004)...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=api_key)
    
    vectorstore = Chroma(
        embedding_function=embeddings,
        persist_directory=DB_DIR
    )
    
    # Process text for embedding
    texts = [d.page_content for d in docs]
    metadatas = [d.metadata for d in docs]

    batch_size = 50 # Local handles larger batches
    total_batches = len(texts) // batch_size + 1
    
    print(f"Ingesting in {total_batches} batches...")

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        batch_metadatas = metadatas[i:i+batch_size]
        
        print(f"  Batch {i//batch_size + 1}/{total_batches}...")
        try:
            vectorstore.add_texts(texts=batch_texts, metadatas=batch_metadatas)
        except Exception as e:
            print(f"  Error: {e}")

    print(f"Ingestion complete. Total DB count: {vectorstore._collection.count()}")

if __name__ == "__main__":
    ingest_data()
