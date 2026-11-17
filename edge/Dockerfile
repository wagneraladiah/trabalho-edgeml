# Imagem mínima de inferência (sem torch) para simular o dispositivo de borda.
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir onnxruntime numpy pillow psutil pandas pyyaml
COPY src/ /app/src/
ENV PYTHONPATH=/app/src
ENTRYPOINT ["python", "-m", "edgeml.benchmark"]
