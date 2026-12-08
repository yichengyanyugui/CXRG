import torch
from torch import nn
from torch.nn import functional as F


class ProjectionHead(nn.Module):
    """Pointwise projection of valid (unpadded) tokens, including one-token batches."""

    def __init__(self, input_dim, dim):
        super().__init__()
        self.input = nn.Linear(input_dim, 2 * dim)
        self.norm = nn.BatchNorm1d(2 * dim)
        self.output = nn.Linear(2 * dim, dim)

    def forward(self, tokens):
        shape = tokens.shape[:-1]
        x = self.input(tokens.flatten(0, -2))
        if self.training and x.size(0) == 1:
            x = F.batch_norm(x, self.norm.running_mean, self.norm.running_var,
                             self.norm.weight, self.norm.bias, training=False, eps=self.norm.eps)
        else:
            x = self.norm(x)
        return self.output(F.relu(x)).reshape(*shape, -1)


class MVAFM(nn.Module):
    """A study contains its anchor first, then current auxiliary and prior views."""

    def __init__(self, dim, heads, num_views):
        super().__init__()
        self.view_embedding = nn.Embedding(num_views, dim)
        self.time_embedding = nn.Embedding(2, dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim), nn.Sigmoid())
        self.norm = nn.LayerNorm(dim)

    def forward(self, globals_, views, is_prior, counts):
        tokens = globals_ + self.view_embedding(views) + self.time_embedding(is_prior.long())
        outputs = []
        for study in tokens.split(counts):
            query = study[:1]
            if len(study) == 1:
                outputs.append(query)
                continue
            context = study[1:]
            attended, _ = self.attention(query, context, context, need_weights=False)
            weight = self.gate(torch.cat((query, attended), dim=-1))
            outputs.append(self.norm(query + weight * attended))
        return torch.cat(outputs)
