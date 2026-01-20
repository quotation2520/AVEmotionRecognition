import torch
import torch.nn as nn

class TimeBasedPositionalEncoding(nn.Module):
    def __init__(self, d_model, eta=50, max_seconds=10):
        super().__init__()
        self.d_model = d_model
        max_len = int(eta * max_seconds)

        position = torch.arange(0, max_len).unsqueeze(1).float()  # frame indices
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        # x.shape = (B, T, D)
        T = x.size(1)
        return x + self.pe[:, :T, :]

class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        self.position_embeddings = nn.Embedding(max_len, d_model)
        self.max_len = max_len

    def forward(self, x):
        # x: (B, T, D)
        seq_len = x.size(1)
        if seq_len > self.max_len:
            print(f"Warning: Sequence length {seq_len} exceeds max_len {self.max_len}. Truncating to max_len.")
            x = x[:, :self.max_len, :]
            seq_len = self.max_len

        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)  # (1, T)
        pos_embeds = self.position_embeddings(positions)                # (1, T, D)
        return x + pos_embeds
    