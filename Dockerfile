FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data ./data
COPY golden_dataset.json ./

ENV PYTHONUNBUFFERED=1
ENV OLLAMA_HOST=http://localhost:11434

EXPOSE 8501

CMD ["python", "src/main.py", "--help"]
