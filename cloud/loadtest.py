"""Cliente que mede latência fim a fim (rede + inferência) contra a API na nuvem."""


def run(url: str, images: list[str], runs: int = 200) -> dict:
    """TODO: httpx.post em /predict; separar tempo de rede do tempo de inferência retornado pela API."""
    raise NotImplementedError
