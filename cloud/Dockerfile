# API de nuvem + página de borda (Cloud Run). Construir a partir da raiz do repo,
# depois de gerar web/ com `uv run python scripts/build_web.py`:
#   docker build -f cloud/Dockerfile -t edgeml-cloud .
#   docker run --rm -p 8080:8080 edgeml-cloud
# Versões iguais às do uv.lock (e do container de borda).
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir onnxruntime==1.32.0 numpy==2.5.5 pillow==13.0.0 \
    fastapi==0.163.1 "uvicorn[standard]==0.54.0" python-multipart==0.0.34
# só o pré-processamento do pacote (sem torch)
COPY src/edgeml/__init__.py src/edgeml/preprocess.py /app/edgeml/
COPY cloud/app.py /app/app.py
# página, runtime WASM, as três variantes e as imagens de teste; a API usa o FP32
COPY web/ /app/web/
ENV MODEL_PATH=/app/web/models/fp32.onnx WEB_DIR=/app/web PORT=8080 PYTHONUNBUFFERED=1
RUN useradd -r app
USER app
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT} --workers 1"]
