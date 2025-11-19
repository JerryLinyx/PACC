# models/rnnt.py
import os
import torch
import torch.nn as nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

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
            # Remove LogSoftmax for CrossEntropyLoss (which expects logits)
            # self.softmax = nn.LogSoftmax(dim=-1) 

        def forward(self, x, labels=None):
            # x: [B, T, C]
            x = x.transpose(1, 2) # [B, C, T]
            x = self.conv(x)
            x = x.transpose(1, 2) # [B, T', C]
            out, _ = self.encoder(x)
            return self.fc(out) # Return logits

    # 1. Load Model (Training Mode)
    model = MiniRNNT()
    model.train()

    # 2. Wrap in FSDP
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        model = model.to(device)
        device_id = device
    else:
        device = torch.device("cpu")
        device_id = None

    fsdp_model = FSDP(
        model,
        device_id=device_id,
        use_orig_params=True,
    )

    # 3. Input Generator
    def input_fn():
        batch_size = 8
        seq_len = 300
        input_dim = 80
        vocab_size = 29
        
        x = torch.randn(batch_size, seq_len, input_dim)
        
        # Output seq len after conv: 300 -> 150 -> 75
        out_seq_len = 75 
        
        # Labels for CrossEntropy: [B, T']
        y = torch.randint(0, vocab_size, (batch_size, out_seq_len))
        
        return ((x,), {"labels": y})

    return fsdp_model, input_fn
