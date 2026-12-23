FROM python:3.12-slim

WORKDIR /app

# requirements.txt is a hash-pinned lock file (generated from pyproject.toml).
# It points pip at the CPU-only PyTorch index itself.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
