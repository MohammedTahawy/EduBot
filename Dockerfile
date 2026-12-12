# Base Image: Lightweight Python 3.12
FROM python:3.12-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
  PYTHONUNBUFFERED=1

# Working Directory
WORKDIR /app

# Install System Dependencies
# tesseract-ocr: For OCR functionality
# libtesseract-dev: Tesseract headers
# build-essential/gcc: For compiling python libs
# libsqlite3-dev: For ChromaDB compatibility
# curl: For healthchecks
RUN apt-get update && apt-get install -y \
  tesseract-ocr \
  libtesseract-dev \
  build-essential \
  libsqlite3-dev \
  curl \
  && rm -rf /var/lib/apt/lists/*

# Install Python Dependencies
# We copy requirements first to leverage Docker cache
COPY requirements_prod.txt .
RUN pip install --no-cache-dir -r requirements_prod.txt

# (Optional) SQLite fix not needed on modern python:3.12-slim usually
# RUN pip install --no-cache-dir pysqlite3

# Copy Application Code
COPY . .

# Expose Streamlit Port
EXPOSE 8501

# Healthcheck to restart if stuck
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Start Command
CMD ["streamlit", "run", "bot.py", "--server.port=8501", "--server.address=0.0.0.0"]
