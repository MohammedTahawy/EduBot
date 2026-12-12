import os
import pytesseract
from pdf2image import convert_from_path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from tqdm import tqdm

# Load Env
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# Configuration
PDF_PATH = "Physics_English_Sec3.pdf"
DB_DIR = "chroma_db"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

def ingest_ocr():
    if not os.path.exists(PDF_PATH):
        print(f"Error: {PDF_PATH} not found.")
        return

    print(f"Starting OCR Ingestion for {PDF_PATH}...")
    print("This may take a while depending on CPU and page count.")

    # --- CACHING LOGIC ---
    CACHE_FILE = "ocr_cache.json"
    import json
    from langchain_core.documents import Document

    if os.path.exists(CACHE_FILE):
        print(f"Found cached OCR data in {CACHE_FILE}. Loading...")
        with open(CACHE_FILE, "r") as f:
            cached_data = json.load(f)
        
        docs = []
        for item in cached_data:
            docs.append(Document(page_content=item["content"], metadata=item["metadata"]))
        print(f"Loaded {len(docs)} pages from cache.")
    
    else:
        # 1. Convert PDF to Images
        print("Converting PDF pages to images...")
        try:
            images = convert_from_path(PDF_PATH)
            print(f"Converted {len(images)} pages.")
        except Exception as e:
            print(f"Error converting PDF: {e}")
            return

        # 2. Extract Text via Tesseract
        print("Extracting text with Tesseract (OCR)...")
        docs = []
        cached_data = []

        for i, img in enumerate(tqdm(images, desc="OCR Processing")):
            # Extract text
            text = pytesseract.image_to_string(img, lang='eng') # English PDF
            
            # Simple cleanup
            text = text.strip()
            if len(text) < 50: # Skip empty/noise pages
                continue
            
            metadata = {"page": i + 1, "source": PDF_PATH}
            docs.append(Document(page_content=text, metadata=metadata))
            cached_data.append({"content": text, "metadata": metadata})

        # Save to Cache
        print(f"Saving OCR results to {CACHE_FILE}...")
        with open(CACHE_FILE, "w") as f:
            json.dump(cached_data, f, ensure_ascii=False, indent=2)
        
        print(f"Extracted content from {len(docs)} valid pages.")

    # 3. Split Text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, 
        chunk_overlap=CHUNK_OVERLAP
    )
    splits = text_splitter.split_documents(docs)
    print(f"Created {len(splits)} text chunks.")

    # 4. Embed & Store
    if not api_key:
        print("Error: GOOGLE_API_KEY missing. Cannot embed.")
        return

    print("Initializing Google Embeddings & ChromaDB...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2-preview", google_api_key=api_key, transport="rest")
    
    vectorstore = Chroma(embedding_function=embeddings, persist_directory=DB_DIR)
    
    batch_size = 90
    print(f"Adding {len(splits)} chunks to Chroma in batches to avoid rate limits...")
    import time
    for i in tqdm(range(0, len(splits), batch_size), desc="Embedding documents"):
        batch = splits[i:i + batch_size]
        success = False
        while not success:
            try:
                vectorstore.add_documents(batch)
                success = True
                time.sleep(3)  # Small backoff 
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "Quota exceeded" in err_str or "Exhausted" in err_str:
                    print("\nRate limit hit (429)! Google free tier quota exceeded. Sleeping for 60 seconds...")
                    time.sleep(60)
                else:
                    raise e
                    
    print(f"Ingestion Complete! Vector Database saved to {DB_DIR}")

if __name__ == "__main__":
    ingest_ocr()
