import torch
from polygons.train_federated import fedavg


def test_fedavg_pondera_por_ejemplos():
    a, b = {"w": torch.zeros(3)}, {"w": torch.ones(3)}
    assert torch.allclose(fedavg([a, b], [1, 1])["w"], torch.full((3,), 0.5))
    assert torch.allclose(fedavg([a, b], [1, 3])["w"], torch.full((3,), 0.75))


def test_fedavg_un_nodo_es_identidad():
    a = {"w": torch.randn(4)}
    assert torch.equal(fedavg([a], [20])["w"], a["w"])
