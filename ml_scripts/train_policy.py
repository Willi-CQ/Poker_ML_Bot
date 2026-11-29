import argparse
import json
import math
import re
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent import PolicyAgent
from decisions import ACTIONS
from evaluate_preflop_all_ins import AllInSpot, value_call
from game import STARTING_STACK
from main import start_hand
from opponents import OPPONENTS
from policy_network import PokerPolicyNetwork
from preflop_all_in import is_all_in_decision


def hand_reward(finished):
    agent_player = next(
        player
        for player in (finished["small_blind"], finished["big_blind"])
        if player["name"] == "Player 1"
    )
    return (agent_player["stack"] - STARTING_STACK) / STARTING_STACK


def update_policy(policy_network, optimizer, batch, all_in_losses=(), all_in_multiplier=0.0):
    if len(batch) > 1:
        baseline = sum(episode_return for _, episode_return in batch) / len(batch)
    else:
        baseline = 0.0
    loss_terms = []

    for log_probabilities, episode_return in batch:
        advantage = episode_return - baseline
        for log_probability in log_probabilities:
            loss_terms.append(-log_probability * advantage)

    losses = []
    if loss_terms:
        losses.append(torch.stack(loss_terms).mean())
    if all_in_losses:
        losses.append(all_in_multiplier * torch.stack(all_in_losses).mean())
    if not losses:
        return 0.0

    loss = sum(losses)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()


def all_in_policy_loss(policy, information, call_ev):
    best_action = "call" if call_ev > 0 else "fold"
    log_probabilities = policy.action_logits(information).log_softmax(dim=-1)
    return -log_probabilities[ACTIONS.index(best_action)] * abs(call_ev) / STARTING_STACK


def train(
    episodes,
    batch_size,
    seed,
    learning_rate,
    resume_checkpoint=None,
    opponent="random",
    preflop_all_in_multiplier=0.0,
    all_in_equity_samples=1024,
    run_label=None,
):
    if episodes <= 0:
        raise ValueError("episodes must be greater than zero")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    if opponent not in OPPONENTS:
        raise ValueError(f"Unknown opponent: {opponent}")
    if not math.isfinite(preflop_all_in_multiplier) or preflop_all_in_multiplier < 0:
        raise ValueError("preflop_all_in_multiplier must be finite and nonnegative")
    if preflop_all_in_multiplier and opponent != "gongsta_cfr":
        raise ValueError("preflop_all_in_multiplier uses the Gongsta preflop strategy")
    if all_in_equity_samples < 1:
        raise ValueError("all_in_equity_samples must be positive")
    if run_label is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_label):
        raise ValueError("run_label must contain only letters, digits, dashes, and underscores")

    torch.manual_seed(seed)
    policy_network = PokerPolicyNetwork()
    policy_agent = PolicyAgent(policy_network)
    optimizer = torch.optim.Adam(
        policy_network.parameters(),
        lr=learning_rate,
    )

    if resume_checkpoint is not None:
        checkpoint = torch.load(
            resume_checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        if "all_in_outcome" in checkpoint:
            raise ValueError("Fit the outcome head with train_preflop_outcome.py using its frozen base")
        if "policy_state_dict" in checkpoint:
            policy_network.load_state_dict(checkpoint["policy_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            print(f"Resuming model and optimizer from {resume_checkpoint}")
        else:
            # The first pilot saved only model weights, not Adam's state.
            policy_network.load_state_dict(checkpoint)
            print(
                f"Loaded model weights from {resume_checkpoint}; "
                "starting a fresh optimizer state"
            )

    base_rollout_dir = PROJECT_ROOT / "dataset" / "training_rollouts"
    base_checkpoint_dir = PROJECT_ROOT / "models"
    if opponent == "random":
        rollout_dir = base_rollout_dir
        checkpoint_dir = base_checkpoint_dir
    else:
        rollout_dir = base_rollout_dir / opponent
        checkpoint_dir = base_checkpoint_dir / opponent
    if run_label is not None:
        rollout_dir /= run_label
        checkpoint_dir /= run_label
    rollout_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    rollout_path = rollout_dir / f"rollout_run_seed_{seed}.jsonl"
    metrics_path = rollout_dir / f"metrics_run_seed_{seed}.jsonl"
    checkpoint_path = checkpoint_dir / f"policy_seed_{seed}.pt"

    for output_path in (rollout_path, metrics_path, checkpoint_path):
        if output_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing run output: {output_path}"
            )

    batch = []
    all_in_losses = []
    all_in_call_targets = 0
    all_in_information = None

    def choose_with_all_in_signal(information_state, rng=None, decision_records=None):
        nonlocal all_in_information
        action = policy_agent(information_state, rng=rng, decision_records=decision_records)
        if is_all_in_decision(information_state):
            all_in_information = information_state
            # The expected action value replaces the sampled hand reward at this decision.
            policy_agent.log_probabilities.pop()
        return action

    choose = choose_with_all_in_signal if preflop_all_in_multiplier else policy_agent
    all_in_config = {
        "multiplier": preflop_all_in_multiplier,
        "equity_samples": all_in_equity_samples,
    } if preflop_all_in_multiplier else None

    with (
        rollout_path.open("w", encoding="utf-8") as rollout_file,
        metrics_path.open("w", encoding="utf-8") as metrics_file,
    ):
        for episode_index in range(episodes):
            episode_seed = seed + episode_index
            policy_agent.begin_episode(episode_seed + 3)
            all_in_information = None

            finished = start_hand(
                seed=episode_seed,
                agent_policy=choose,
                episode_writer=rollout_file,
                opponent_policy=OPPONENTS[opponent],
                opponent_name=opponent,
            )
            episode_return = hand_reward(finished)
            batch.append((policy_agent.log_probabilities.copy(), episode_return))
            if all_in_information is not None:
                seat = "small_blind" if all_in_information.position == "button_sb" else "big_blind"
                spot = AllInSpot(episode_seed, all_in_information, tuple(finished[seat]["cards"]))
                call_ev = value_call(spot, all_in_equity_samples)["call_ev_vs_fold_chips"]
                if call_ev != 0:
                    all_in_losses.append(all_in_policy_loss(policy_agent, all_in_information, call_ev))
                    all_in_call_targets += int(call_ev > 0)

            is_batch_end = len(batch) == batch_size
            is_training_end = episode_index == episodes - 1
            if is_batch_end or is_training_end:
                loss = update_policy(
                    policy_network, optimizer, batch, all_in_losses, preflop_all_in_multiplier,
                )
                checkpoint = {
                    "policy_state_dict": policy_network.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "run_seed": seed,
                    "opponent": opponent,
                    "episodes_completed": episode_index + 1,
                }
                if all_in_config is not None:
                    checkpoint["preflop_all_in_training"] = all_in_config
                torch.save(checkpoint, checkpoint_path)

                mean_return = sum(item[1] for item in batch) / len(batch)
                metrics = {
                    "schema_version": 1,
                    "seed": seed,
                    "opponent": opponent,
                    "episodes_completed": episode_index + 1,
                    "batch_size": len(batch),
                    "mean_reward": mean_return,
                    "loss": loss,
                }
                if all_in_config is not None:
                    metrics["preflop_all_in_training"] = {
                        **all_in_config,
                        "call_targets": all_in_call_targets,
                        "fold_targets": len(all_in_losses) - all_in_call_targets,
                    }
                metrics_file.write(json.dumps(metrics) + "\n")
                metrics_file.flush()
                print(
                    f"episode {episode_index + 1}/{episodes}, "
                    f"mean reward {mean_return:.3f}, loss {loss:.4f}"
                )
                batch.clear()
                all_in_losses.clear()
                all_in_call_targets = 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="load policy weights and, when available, optimizer state",
    )
    parser.add_argument(
        "--opponent",
        choices=tuple(OPPONENTS),
        default="random",
        help="opponent policy for this training run",
    )
    parser.add_argument(
        "--preflop-all-in-multiplier", type=float, default=0.0,
        help="weight the expected-value training signal for fold or call against a Gongsta shove",
    )
    parser.add_argument("--all-in-equity-samples", type=int, default=1024)
    parser.add_argument("--run-label", help="store this run in a named subfolder below the opponent")
    args = parser.parse_args()

    train(
        episodes=args.episodes,
        batch_size=args.batch_size,
        seed=args.seed,
        learning_rate=args.learning_rate,
        resume_checkpoint=args.resume,
        opponent=args.opponent,
        preflop_all_in_multiplier=args.preflop_all_in_multiplier,
        all_in_equity_samples=args.all_in_equity_samples,
        run_label=args.run_label,
    )
