# utils/loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, out1, out2, label):
        dist = F.pairwise_distance(out1, out2)
        loss = torch.mean((1-label) * torch.pow(dist,2) + label * torch.pow(torch.clamp(self.margin - dist, min=0.0), 2))
        return loss
