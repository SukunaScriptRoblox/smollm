FROM python:3.10-slim

RUN apt-get update && apt-get install -y build-essential python3-dev wget && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# DOWNLOAD MODEL DURING BUILD (This prevents the timeout)
RUN wget -O model.gguf "https://huggingface.co/QuantFactory/SmolLM-360M-Instruct-GGUF/resolve/main/SmolLM-360M-Instruct.Q4_K_M.gguf?download=true"

COPY . .

CMD ["python", "app.py"]
