"""Fine-tuning (transfer learning) da MobileNetV3-Small. Rodar no Google Colab."""


def build_model(name: str, num_classes: int):
    """TODO: carregar backbone do torchvision com pesos ImageNet e trocar a cabeça."""
    raise NotImplementedError


def train(cfg: dict, model_name: str) -> str:
    """TODO: treinar e salvar checkpoint em models/. Retorna o caminho."""
    raise NotImplementedError
