# Imagem mínima de inferência (sem torch) para simular o dispositivo de borda.
# Versões iguais às do uv.lock, para comparar com as medições no host.
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir onnxruntime==1.32.0 numpy==2.5.5 pillow pyyaml
COPY src/ /app/src/
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "-m", "edgeml.benchmark"]
