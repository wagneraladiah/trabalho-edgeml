"""API de inferência para a nuvem (FastAPI + ONNX Runtime)."""
from fastapi import FastAPI, UploadFile

app = FastAPI(title="edgeml-cloud")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile):
    """TODO: pré-processar imagem, rodar sessão ONNX, retornar classe e tempo de inferência."""
    raise NotImplementedError
