"""A postflop actor and critic for 200-BB Slumbot sessions."""

import hashlib

import torch
from torch import nn

from evaluate_policy import load_policy
from agent import PolicyAgent
from decisions import ACTIONS, FEATURE_COUNT, STREETS
from preflop_all_in import CONTEXT_INDEX
from slumbot import BIG_BLIND, STARTING_STACK


RECENT_ACTIONS = 6
ACTOR_PRIOR_LIMIT = 2.0
EXTRA_FEATURES = 3 + len(STREETS) * 3 + RECENT_ACTIONS * (3 + len(ACTIONS) + len(STREETS))


def postflop_features(info, history_starting_stack=STARTING_STACK):
    pot, stack, opponent_stack, bet, opponent_bet = info.features[CONTEXT_INDEX:CONTEXT_INDEX + 5]
    owed = min(stack, max(0.0, opponent_bet - bet))
    extras = [
        owed / (2 * pot + owed),
        min(stack, opponent_stack),
        STARTING_STACK / BIG_BLIND / 200,  # Constant input used by the frozen Slumbot head.
    ]
    for street in STREETS:
        aggression = [
            row for row in info.action_history
            if row["street"] == street and row["action_kind"] in ("bet", "raise")
        ]
        own = sum(row["position"] == info.position for row in aggression)
        extras.extend((
            min(own, 8) / 8,
            min(len(aggression) - own, 8) / 8,
            0 if not aggression else 1 if aggression[-1]["position"] == info.position else -1,
        ))
    recent = info.action_history[-RECENT_ACTIONS:]
    extras.extend([0] * ((RECENT_ACTIONS - len(recent)) * (3 + len(ACTIONS) + len(STREETS))))
    for row in recent:
        bet_to = row["bet_to"] / history_starting_stack
        extras.extend([1 if row["position"] == info.position else -1, bet_to, bet_to / (2 * pot)])
        extras.extend(int(row["action_kind"] == action) for action in ACTIONS)
        extras.extend(int(row["street"] == street) for street in STREETS)
    return info.features + tuple(extras)


class PostflopHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(FEATURE_COUNT + EXTRA_FEATURES, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
        )
        self.actor = nn.Linear(32, len(ACTIONS))
        self.critic = nn.Linear(32, 1)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)
        nn.init.zeros_(self.critic.weight)
        nn.init.zeros_(self.critic.bias)

    def forward(self, features):
        hidden = self.trunk(features)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)


def postflop_probabilities(base_logits, adjustment, exploration):
    legal = torch.isfinite(base_logits)
    relative = base_logits - base_logits.amax(dim=-1, keepdim=True)
    logits = (relative.clamp_min(-ACTOR_PRIOR_LIMIT) + adjustment).masked_fill(~legal, float("-inf"))
    probabilities = logits.softmax(dim=-1)
    return (1 - exploration) * probabilities + exploration * legal / legal.sum(dim=-1, keepdim=True)


class PilotPolicy(PolicyAgent):
    def __init__(self, base, head, exploration, history_starting_stack=STARTING_STACK):
        super().__init__(base.policy_network, base.all_in_head)
        self.head = head
        self.exploration = exploration
        self.history_starting_stack = history_starting_stack

    def base_logits(self, info):
        return super().action_logits(info)

    def action_logits(self, info):
        logits = self.base_logits(info)
        if info.street == "preflop":
            return logits
        features = postflop_features(info, self.history_starting_stack)
        adjustment, _ = self.head(logits.new_tensor(features))
        return postflop_probabilities(logits, adjustment, self.exploration).log()


def load_pilot_policy(base_path, head_path, exploration=0.0, *, history_starting_stack=STARTING_STACK):
    base, metadata = load_policy(base_path)
    checkpoint = torch.load(head_path, map_location="cpu", weights_only=True)
    if checkpoint["base_sha256"] != metadata["sha256"]:
        raise ValueError("The postflop head requires the exact frozen base checkpoint")
    head = PostflopHead()
    head.load_state_dict(checkpoint["postflop_state_dict"])
    head.eval()
    return PilotPolicy(base, head, exploration, history_starting_stack), metadata


def load_slumbot_policy(base_path, postflop_path=None, call_fold_path=None, *, history_starting_stack=STARTING_STACK):
    if call_fold_path is not None:
        from slumbot_call_fold import load_call_fold_policy

        if postflop_path is None:
            raise ValueError("The Call-or-Fold head requires a postflop checkpoint")
        policy, metadata = load_call_fold_policy(
            base_path, postflop_path, call_fold_path, history_starting_stack=history_starting_stack,
        )
    elif postflop_path is not None:
        policy, metadata = load_pilot_policy(base_path, postflop_path, history_starting_stack=history_starting_stack)
    else:
        return load_policy(base_path)
    for name, path in (("postflop_head", postflop_path), ("call_fold_head", call_fold_path)):
        if path is not None:
            metadata[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return policy, metadata
