import math
import random

import torch

from decisions import ACTIONS, InformationState
from policy_network import PokerPolicyNetwork


def select_action(information_state: InformationState, rng=None):
    # Temporary random policy; the learned model will decide here later.
    if rng is None:
        rng = random

    return rng.choice(information_state.legal_actions)


def agent(information_state, rng=None, decision_records=None):
    action_kind = select_action(information_state, rng)

    record_decision(information_state, action_kind, decision_records)

    return action_kind


class PolicyAgent:
    def __init__(self, policy_network: PokerPolicyNetwork, all_in_head=None):
        self.policy_network = policy_network
        self.all_in_head = all_in_head
        self.generator = torch.Generator(device="cpu")
        self.log_probabilities = []

    def begin_episode(self, seed):
        self.generator.manual_seed(seed)
        self.log_probabilities = []

    def action_logits(self, information_state):
        features = torch.tensor(
            information_state.features,
            dtype=torch.float32,
        )
        legal_mask = torch.tensor(
            [action in information_state.legal_actions for action in ACTIONS],
            dtype=torch.bool,
        )

        logits = self.policy_network(features, legal_mask)
        if self.all_in_head is not None:
            return self.all_in_head.adjust_logits(information_state, logits)
        return logits

    def __call__(self, information_state, rng=None, decision_records=None):
        logits = self.action_logits(information_state)
        probabilities = torch.softmax(logits, dim=-1)
        action_index = torch.multinomial(
            probabilities,
            num_samples=1,
            generator=self.generator,
        ).squeeze(0)

        action_kind = ACTIONS[action_index.item()]
        if torch.is_grad_enabled():
            log_probabilities = torch.log_softmax(logits, dim=-1)
            self.log_probabilities.append(log_probabilities[action_index])
        if decision_records is not None:
            recorded_probabilities = {
                action: float(probabilities[index].detach().item())
                for index, action in enumerate(ACTIONS)
            }
            record_decision(
                information_state,
                action_kind,
                decision_records,
                recorded_probabilities,
            )

        return action_kind


def record_decision(
    information_state,
    action_kind,
    decision_records,
    action_probabilities=None,
):
    if decision_records is not None:
        if action_probabilities is None:
            legal_count = len(information_state.legal_actions)
            uniform_probability = 1 / legal_count if legal_count else 0.0
            action_probabilities = {
                action: uniform_probability
                if action in information_state.legal_actions
                else 0.0
                for action in ACTIONS
            }

        selected_probability = action_probabilities[action_kind]
        top_probability = max(action_probabilities.values(), default=0.0)
        entropy = -sum(
            probability * math.log(probability)
            for probability in action_probabilities.values()
            if probability > 0
        )
        decision_records.append(
            {
                "step": len(decision_records),
                "information_state": {
                    "features": list(information_state.features),
                    "legal_actions": list(information_state.legal_actions),
                    "history_length": information_state.history_length,
                    "street": information_state.street,
                    "position": information_state.position,
                    "starting_hand": information_state.starting_hand,
                    "starting_hand_bucket": information_state.starting_hand_bucket,
                },
                "action_kind": action_kind,
                "action_probabilities": action_probabilities,
                "selected_action_probability": selected_probability,
                "top_action_probability": top_probability,
                "policy_entropy": entropy,
            }
        )
