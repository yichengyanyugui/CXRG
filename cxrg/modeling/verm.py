from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F


class VERM(nn.Module):
    """Candidates in retrieval order; each is (sentence vectors, redundancy keys)."""

    def __init__(self, dim, heads, reject_threshold):
        super().__init__()
        if not 0 < reject_threshold < 1:
            raise ValueError("reject_threshold must be between 0 and 1")
        self.threshold = reject_threshold
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.local_score = nn.Linear(dim, 1)
        self.score = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 1))
        self.null_score = nn.Parameter(torch.tensor(0.0))
        self.update = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, global_token, current_patches, candidates, use_counts=True):
        if not candidates:
            return current_patches[:0]
        vectors = [entry[0].to(current_patches) for entry in candidates]
        z = torch.cat(vectors)
        unit = F.normalize(z.float(), dim=-1)
        global_scores = unit @ F.normalize(global_token.float(), dim=-1)
        local, _ = self.attention(z, current_patches, current_patches, need_weights=False)
        r = self.local_score(local).squeeze(-1)
        report_counts = Counter()
        for _, keys in candidates:
            report_counts.update(set(keys))
        counts = r.new_tensor([report_counts[key] for _, keys in candidates for key in keys])
        if not use_counts:
            counts = torch.zeros_like(counts)
        features = torch.stack((global_scores.to(r), r, counts), dim=-1)
        logits = self.score(features).squeeze(-1).float()
        fused = self.norm(z + self.update(local))
        sizes = [len(v) for v in vectors]
        evidence = []
        confidences = []
        for values, scores in zip(fused.split(sizes), logits.split(sizes)):
            weights = torch.cat((self.null_score.float().reshape(1), scores)).softmax(0)
            evidence.append(weights[1:].to(values) @ values)
            confidences.append(weights[0])
        evidence = torch.stack(evidence)
        if not self.training:
            evidence = evidence[torch.stack(confidences) < self.threshold]
        return evidence
