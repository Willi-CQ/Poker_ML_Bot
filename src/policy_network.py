import torch
from torch import nn

from decisions import ACTIONS, FEATURE_COUNT


HIDDEN_SIZE = 128


class PokerPolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(FEATURE_COUNT, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, 64),
            nn.ReLU(),
            nn.Linear(64, len(ACTIONS)),
        )

    def forward(self, features, legal_mask):
        logits = self.layers(features)
        return logits.masked_fill(legal_mask == 0, float("-inf"))
