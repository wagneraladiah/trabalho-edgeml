"""Quantização pós-treino com onnxruntime.quantization."""


def dynamic_int8(model_path: str, out_path: str) -> str:
    """TODO: quantize_dynamic."""
    raise NotImplementedError


def static_int8(model_path: str, out_path: str, calibration_loader) -> str:
    """TODO: quantize_static com CalibrationDataReader (~500 imagens do treino)."""
    raise NotImplementedError
