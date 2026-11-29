# Heads-up no-limit hold’em against Slumbot

Can a poker agent improve its showdown forecasts and turn those forecasts into better betting decisions? This repository contains a Python poker simulator, a PyTorch agent, and a series of controlled experiments against Slumbot. The local agent learned from chip returns using policy gradients. Its training opponents included scripted policies and a fixed strategy trained with Counterfactual Regret Minimization (CFR). The CFR strategy comes from [Gongsta/Poker-AI](https://github.com/Gongsta/Poker-AI).

## Findings

| Experiment | Observation |
| --- | --- |
| Showdown calibration | On 716 river decisions from 5,000 fresh Slumbot hands, supervised calibration reduced the three-class Brier score from 0.3460 to 0.3068. Both forecasts were scored against the same revealed outcomes. |
| Frozen agent | Across 10,000 additional hands at 200 big blinds per player, the final policy returned **−59.17 big blinds per 100 hands**. The 95% interval across consecutive 100-hand blocks was **−89.23 to −29.11**. |
| Loss concentration | The 182 hands with matched final pots of at least 100 big blinds accounted for 5,554 of the 5,917 big blinds lost net. The five prespecified changes in play all had uncertainty intervals spanning zero after adjustment for multiple comparisons. |

The [research paper](paper/ten-thousand-hands.pdf) gives the experimental design, counterfactual estimates and uncertainty intervals. The final trial includes its [preregistered protocol](evaluations/slumbot-a-consistency-6500000/manifest.json), [hand-level results](evaluations/slumbot-a-consistency-6500000/hands.csv) and [decision replay](ml_scripts/audit_a_consistency.py).

## Reproduce the results

From the repository root, this command recomputes the headline numbers from the released observations using the Python standard library.

```sh
python paper/analysis/verify_results.py
```

To run the simulator, tests and frozen-policy replay, use Python 3.12 in a virtual environment. The strict replay compares the sampled actions and their recorded probabilities at each decision. The reference environment used CPython 3.12.13 on Windows x86-64 with the versions in `requirements.txt`.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python ml_scripts/audit_a_consistency.py
```

The replay reads the bundled anonymous hand histories offline. For a short local training run against a scripted opponent:

```sh
python ml_scripts/train_policy.py --opponent random --seed 5000 --episodes 32 --batch-size 8
```

The optional CFR opponent requires the pinned upstream submodule and its dependencies:

```sh
git submodule update --init third_party/gongsta_poker_ai
python -m pip install -r requirements-gongsta.txt
python ml_scripts/train_policy.py --opponent gongsta_cfr --seed 5000 --episodes 32 --batch-size 8
```

## Repository guide

| Location | Contents |
| --- | --- |
| [src](src/) | Heads-up rules, hand evaluation, legal-action masking, opponent adapters and policy network. |
| [ml_scripts](ml_scripts/) | Policy training, showdown calibration, trial collection and replay tools. |
| [models](models/) and [evaluations](evaluations/) | The trained base policy, frozen decision models, final trial ledger and test inputs. |
| [paper](paper/) | Research paper, LaTeX source, figures, analysis code and portable datasets for the experiments. |
| [tests](tests/) | Regression tests for game state, settlement, policy changes, experimental design and replay. |
