# this file starts a game and runs through one hand
import json
import random
from pathlib import Path

from card_deck import card_numbers, card_types, deck
from agent import agent
from decisions import (
    action_from_kind,
    make_information_state,
)
from dealer import Mix
from game import STARTING_STACK, Big_Blind, Button, Small_Blind, player_count
from gongsta_cfr import begin_gongsta_hand, gongsta_hand_diagnostics
from hand import play_hand
from opponents import OPPONENTS


def start_hand(
    seed=1,
    output_dir=None,
    agent_policy=None,
    episode_writer=None,
    opponent_policy=None,
    opponent_name="random",
    agent_position=None,
    write_rollout=True,
):
    if agent_policy is None:
        agent_policy = agent
    if opponent_policy is None:
        try:
            opponent_policy = OPPONENTS[opponent_name]
        except KeyError as error:
            raise ValueError(f"Unknown opponent: {opponent_name}") from error

    strategies = {
        "Player 1": agent_policy,
        "Player 2": opponent_policy,
    }

    players = player_count()
    if agent_position is None:
        player_order = Button(players, random.Random(seed))
    elif agent_position == "button_sb":
        player_order = players
    elif agent_position == "big_blind":
        player_order = players[::-1]
    else:
        raise ValueError(f"Unknown agent position: {agent_position}")
    small_blind = Small_Blind(player_order)
    big_blind = Big_Blind(player_order)

    small_blind_player = {"name": small_blind, "position": "button_sb", "stack": STARTING_STACK}
    big_blind_player = {"name": big_blind,  "position": "big_blind", "stack": STARTING_STACK}

    # We start by letting the dealer shuffle the cards
    deck_rng = random.Random(seed + 1)
    combination = Mix(deck(card_types, card_numbers), deck_rng)

    bot_rng = random.Random(seed + 2)
    agent_rng = random.Random(seed + 3)
    decision_records = [] if write_rollout else None
    if opponent_name == "gongsta_cfr":
        begin_gongsta_hand()

    def distributor(player, opponent, pot, board, street, legal, action_history):
        strategy = strategies[player["name"]]

        if player["name"] == "Player 1":
            information_state = make_information_state(
                player,
                opponent,
                pot,
                board,
                street,
                legal,
                action_history=action_history,
            )
            action_kind = strategy(
                information_state,
                rng=agent_rng,
                decision_records=decision_records,
            )
            return action_from_kind(action_kind, player, opponent, legal)

        return strategy(
            player,
            opponent,
            pot,
            board,
            street,
            legal,
            rng=bot_rng,
            action_history=action_history,
        )

    finished = play_hand(
        combination,
        small_blind_player,
        big_blind_player,
        distributor,
    )
    if not write_rollout:
        return finished

    agent_player = next(
        player
        for player in (finished["small_blind"], finished["big_blind"])
        if player["name"] == "Player 1"
    )
    reward = (agent_player["stack"] - STARTING_STACK) / STARTING_STACK

    episode = {
        "schema_version": 3,
        "seed": seed,
        "opponent": opponent_name,
        "reward": reward,
        "action_history": finished["action_history"],
        "decisions": decision_records,
    }
    if opponent_name == "gongsta_cfr":
        episode["opponent_diagnostics"] = gongsta_hand_diagnostics()

    if episode_writer is not None:
        episode_writer.write(json.dumps(episode) + "\n")
        episode_writer.flush()
    else:
        if output_dir is None:
            output_dir = Path(__file__).resolve().parent.parent / "dataset"
        else:
            output_dir = Path(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"rollout_seed_{seed}.jsonl"

        with output_path.open("w", encoding="utf-8") as dataset_file:
            dataset_file.write(json.dumps(episode) + "\n")

    return finished

if __name__ == "__main__":
    seed = 1
    finished = start_hand(seed=seed)
    print("seed:", seed)
    for line in finished["log"]:
        print(line)
    print("winner:", finished["winner"])
    print(finished["small_blind"]["name"], finished["small_blind"]["stack"])
    print(finished["big_blind"]["name"], finished["big_blind"]["stack"])
