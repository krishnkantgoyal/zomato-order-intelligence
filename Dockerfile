# Slim Python base image
FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so this layer is cached when only the code changes.
# requirements.txt points pip at the CPU-only PyTorch index.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then copy the code, data and saved models.
COPY . .

ENV PYTHONPATH=/app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
