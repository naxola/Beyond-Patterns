import torch
from polygons.model_pointer import PointerModel, tour_loss


def test_teacher_logits_igual_que_forward():
    torch.manual_seed(0)
    m = PointerModel()
    n = torch.tensor([4, 7] * 8)
    pts = torch.rand(16, 7, 2)
    tours = torch.zeros(16, 7, dtype=torch.long)
    for i, k in enumerate(n.tolist()):
        tours[i, :k] = torch.randperm(k)
    grads = []
    for fn in (lambda: m(pts, n, tours)[0], lambda: m.teacher_logits(pts, n, tours)):
        m.zero_grad()
        loss = tour_loss(fn(), tours, n)
        loss.backward()
        grads.append((loss.detach(), [p.grad.clone() for p in m.parameters()]))
    assert torch.allclose(grads[0][0], grads[1][0], atol=1e-5)
    for a, b in zip(grads[0][1], grads[1][1]):
        assert torch.allclose(a, b, atol=1e-4)
