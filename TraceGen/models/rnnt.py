# models/rnnt.py
import torch
import torch.nn as nn

def load_rnnt():
    class MiniRNNT(nn.Module):
        def __init__(self, input_dim=80, hidden_dim=256, num_classes=29):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(input_dim, hidden_dim, 5, 2, 2),
                nn.ReLU(),
                nn.Conv1d(hidden_dim, hidden_dim, 3, 2, 1),
                nn.ReLU(),
            )
            self.encoder = nn.LSTM(
                hidden_dim, hidden_dim, 2, batch_first=True, bidirectional=True
            )
            self.fc = nn.Linear(hidden_dim * 2, num_classes)
            self.softmax = nn.LogSoftmax(dim=-1)

        def forward(self, x):
            x = x.transpose(1, 2)
            x = self.conv(x)
            x = x.transpose(1, 2)
            out, _ = self.encoder(x)
            return self.softmax(self.fc(out))

    model = MiniRNNT().eval()
    if torch.cuda.is_available():
        model = model.cuda()

    device = next(model.parameters()).device

    dummy = torch.randn(1, 300, 80, device=device)

    def input_fn():
        return ((dummy,), {})

    return model, input_fn
