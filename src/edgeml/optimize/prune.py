"""Poda com torch.nn.utils.prune, seguida de fine-tuning curto."""


def prune(model, amount: float = 0.3, structured: bool = False):
    """TODO: aplicar poda L1 global ou estruturada por canal."""
    raise NotImplementedError
