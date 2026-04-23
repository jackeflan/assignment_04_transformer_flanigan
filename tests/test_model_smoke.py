import torch

from model import StreamflowTransformer


def test_transformer_forward_shape():
    model = StreamflowTransformer(num_features=13, d_model=32, nhead=4, num_layers=1)
    x = torch.randn(5, 30, 13)
    y = model(x)
    assert y.shape == (5,)

