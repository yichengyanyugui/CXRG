import torch
from torch import nn


class GatedTextAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim), nn.Sigmoid())

    def forward(self, visual, text):
        if text.size(0) == 0:
            return torch.zeros_like(visual)
        attended, _ = self.attention(visual, text, text, need_weights=False)
        return self.gate(attended) * attended


class MMFM(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.retrieved = GatedTextAttention(dim, heads)
        self.history = GatedTextAttention(dim, heads)
        self.norm = nn.LayerNorm(dim)

    def forward(self, global_token, current_patches, evidence, prior_tokens):
        visual = torch.cat((global_token.reshape(1, -1), current_patches), dim=0)
        return self.norm(visual + self.retrieved(visual, evidence) + self.history(visual, prior_tokens))
