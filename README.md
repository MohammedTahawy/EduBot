# EduBot — OCR Document Intelligence & RAG Knowledge Assistant

[![Live Demo](https://img.shields.io/badge/Live_Demo-Interactive_Studio-2563EB.svg?style=for-the-badge)](https://mohammedtahawy.github.io/EduBot/)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green.svg)
![ChromaDB](https://img.shields.io/badge/Vector_DB-ChromaDB-orange.svg)
![Groq](https://img.shields.io/badge/LLM-Groq_Llama_3.3_70B-red.svg)
![Docker](https://img.shields.io/badge/Docker-Nginx_Ready-2496ED.svg)

**EduBot** is an end-to-end **Document Intelligence and Retrieval-Augmented Generation (RAG)** platform engineered to ingest scanned/physical textbooks via OCR, index structured semantic embeddings into ChromaDB, and serve multi-turn contextual Q&A with ultra-low latency.

---

## Architecture

```mermaid
flowchart LR
    A[Scanned PDF Textbooks] --> B[pdf2image + PyTesseract OCR]
    B --> C[JSON Disk Cache & Noise Filtering]
    C --> D[RecursiveCharacterTextSplitter]
    D --> E[Google Generative AI Embeddings]
    E --> F[(ChromaDB Vector Store)]
    G[User Query / Image Upload] --> H[Streamlit UI]
    H --> I[History-Aware Retriever]
    F --> I
    I --> J[Groq Llama-3.3-70B / Gemini]
    J --> H
```

## Key Features
- **Local OCR Pipeline (`ingest_ocr.py`):** Converts scanned PDF pages into high-resolution images (`pdf2image`), extracts text via `PyTesseract`, filters noisy pages, and persists an intermediate JSON cache to prevent reprocessing.
- **Rate-Limited Batch Embeddings:** Chunks text with `RecursiveCharacterTextSplitter` and batches 768-dimensional Google Generative AI embeddings with exponential backoff for resilient ingestion into `ChromaDB`.
- **History-Aware Conversational RAG (`bot.py`):** Uses LangChain's `create_history_aware_retriever` + Groq `llama-3.3-70b-versatile` for sub-second multi-turn explanations and prerequisite mapping.
- **Production Deployment:** Containerized with `Dockerfile` and `docker-compose.yml`, served behind an `Nginx` reverse proxy (`nginx_edubot.conf`) with WebSocket support and PM2 process supervision.

## Tech Stack
- **Core:** Python, LangChain, Streamlit
- **OCR & Vision:** PyTesseract, OpenCV, Pillow, `pdf2image`
- **LLMs & Embeddings:** Groq API (`llama-3.3-70b-versatile`), Google Gemini Embeddings
- **Vector Store:** ChromaDB
- **Deployment:** Docker, Docker Compose, Nginx, Linux VPS, PM2

## Quick Start

```bash
# 1. Clone and install dependencies
git clone https://github.com/MohammedTahawy/EduBot.git
cd EduBot
pip install -r requirements_prod.txt

# 2. Configure environment variables
cp .env.example .env
# Add your GOOGLE_API_KEY and GROQ_API_KEY

# 3. Ingest textbook PDFs into ChromaDB
python ingest_ocr.py

# 4. Launch the Streamlit application
streamlit run bot.py
```

Or run with Docker:
```bash
docker compose up --build -d
```

---
*Built by [Mohamed Abdulhamid Tahawy](https://mohammedtahawy.github.io) during AI Engineering at Abs.ai.*
