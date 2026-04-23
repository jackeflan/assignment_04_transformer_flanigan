import torch

from model import StreamflowLSTM


def test_lstm_forward_shape():
    model = StreamflowLSTM(num_features=13, hidden_size=32, num_layers=1)
    x = torch.randn(5, 30, 13)
    y = model(x)
    assert y.shape == (5,)
