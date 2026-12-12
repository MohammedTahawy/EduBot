import os
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

DB_DIR = "chroma_db"
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("Error: GOOGLE_API_KEY not found.")
    exit()

print("Initializing Google Embeddings...")
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=api_key)

print(f"Connecting to ChromaDB at {DB_DIR}...")
vectorstore = Chroma(
    embedding_function=embeddings,
    persist_directory=DB_DIR
)

collection = vectorstore._collection
count = collection.count()
print(f"Total documents in DB: {count}")

if count > 0:
    print("\n--- Sample Document 1 (Head) ---")
    # Peek at the first few items
    data = collection.peek(limit=3)
    
    docs = data['documents']
    metadatas = data['metadatas']
    
    for i, (doc, meta) in enumerate(zip(docs, metadatas)):
        print(f"\n[Chunk {i+1}] Page: {meta.get('page', 'Unknown')}")
        print(f"Content Preview (first 500 chars):\n{doc[:500]}...")
        print("-" * 40)
        
    print("\n--- Search Test: 'Force' / 'قوة' ---")
    try:
        results = vectorstore.similarity_search("Force", k=2)
        print("\nTop match for 'Force':")
        print(results[0].page_content[:300])
        
        results_ar = vectorstore.similarity_search("قوة", k=2)
        print("\nTop match for 'قوة' (Force in Arabic):")
        print(results_ar[0].page_content[:300])
    except Exception as e:
        print(f"Search failed: {e}")

else:
    print("Database is empty!")
