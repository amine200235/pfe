FROM python:3.11-slim

WORKDIR /app

# System deps for psycopg2-binary
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 curl \
 && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first (avoids pulling the massive CUDA wheel)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining deps
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" psycopg2-binary numpy Pillow python-multipart

COPY . .

ENV FL_PORT=8000
EXPOSE 8000

CMD ["python", "main.py"]
