FROM python:3.12-slim

WORKDIR /app

# CPU-only PyTorch first (~200 MB instead of multi-GB CUDA wheels), then the rest.
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.6" \
    && pip install --no-cache-dir -r requirements.txt

# Only what serving needs: code + trained artifacts (no raw data, no training deps).
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
