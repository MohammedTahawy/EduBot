import os
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

DB_DIR = "chroma_db"

def verify_db():
    if not os.path.exists(DB_DIR):
        print(f"❌ Database directory '{DB_DIR}' not found. Did you run ingest.py?")
        return

    try:
        # Match the ingestion configuration
        print("Loading Google Embeddings (models/text-embedding-004)...")
        embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
        
        vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
        
        # Count
        count = vectorstore._collection.count()
        
        if count == 0:
            print("⚠️ Database exists but is EMPTY.")
        else:
            print(f"✅ Success! Found {count} chunks in the database.")
            
            # Peek
            print("\n🔍 Sample Content (First 200 chars):")
            res = vectorstore._collection.peek(limit=1)
            if res and res['documents']:
                print(f"Content: {res['documents'][0][:200]}...")
                print(f"Metadata: {res['metadatas'][0]}")
            
            # Test Query for General Content
            query = "Chapter"
            print(f"\n🧪 Testing Query: '{query}'")
            results = vectorstore.similarity_search(query, k=3)
            if results:
                for i, res in enumerate(results):
                    print(f"\nMatch #{i+1} (Page {res.metadata.get('page_label', 'Unknown')}):")
                    print("-" * 20)
                    print(res.page_content[:400]) # First 400 chars
                    print("-" * 20)
            else:
                print("⚠️ No matches found for test query.")

    except Exception as e:
        print(f"❌ Error verifying DB: {e}")

if __name__ == "__main__":
    verify_db()
