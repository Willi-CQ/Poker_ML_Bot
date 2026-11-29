"""Price an immediate fold against a call or raise at the first large turn opportunity."""

import numpy as np
import torch

from raise_control_policy import CALL, RAISE, features
from decisions import ACTIONS
from evaluate_policy import PolicyAgent

FOLD = ACTIONS.index("fold")
FEATURES = ("intercept", "equity_centered", "price_fraction_centered", "facing_raise", "planned_raise")
FORMAT = "turn-first-50bb-action-conditioned-fold-v1"
CAP = 0.5
SCALE_BB = 50.0


def design(x, move):
    return [1., x[1], x[4], x[5], float(move == "raise")]


def fraction(weights, x, move):
    gain = np.dot(weights, design(x, move))
    return float(CAP * np.clip(gain / SCALE_BB, 0., 1.))


def transfer_to_fold(original, qc, qr):
    if qc == qr == 0.:
        return original
    probs = original.softmax(0)
    adjusted = probs.clone()
    adjusted[FOLD] += qc * probs[CALL] + qr * probs[RAISE]
    adjusted[CALL] *= 1. - qc
    adjusted[RAISE] *= 1. - qr
    return adjusted.log()


class TurnFoldPolicy(PolicyAgent):
    def __init__(self, parent, weights):
        super().__init__(parent.policy_network, parent.all_in_head)
        self.reference = parent
        self.weights = np.asarray(weights, dtype=float)
        if self.weights.shape != (len(FEATURES),) or not np.isfinite(self.weights).all():
            raise ValueError("Invalid turn fold coefficients")

    def action_logits(self, info):
        original = self.reference.action_logits(info)
        if info.street != "turn":
            return original
        x = features(info)
        if x is None:
            return original
        qc, qr = (fraction(self.weights, x, a) for a in ("call", "raise"))
        return transfer_to_fold(original, qc, qr)


def load_turn_fold(parent, path, parent_sha):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["format"], saved["parent_sha256"], saved["features"], saved["cap"], saved["scale_bb"]) != (
            FORMAT, parent_sha, list(FEATURES), CAP, SCALE_BB):
        raise ValueError("Turn fold checkpoint is incompatible with its parent")
    return TurnFoldPolicy(parent, saved["weights"].tolist())
