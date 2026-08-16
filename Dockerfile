FROM python:3.11-slim

WORKDIR /app

# System deps for torch + hdbcli
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Create data directory for SQLite + synthetic data
RUN mkdir -p /app/data

EXPOSE 5000

CMD ["python", "main.py"]
