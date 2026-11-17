"""Knowledge distillation: professor (ResNet50) -> aluno (MobileNetV3)."""


def distill(teacher, student, loaders, temperature: float = 4.0, alpha: float = 0.7):
    """TODO: loss = alpha * KL(soft) * T^2 + (1 - alpha) * CE(hard)."""
    raise NotImplementedError
