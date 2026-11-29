"""Recalculate the headline results from the published hand and decision tables."""

import csv
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parents[1] / "data"
OUTCOMES = ("win", "tie", "loss")


def read_rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def brier_score(rows, prefix):
    return mean(
        sum((float(row[prefix + outcome]) - (row["target"] == outcome)) ** 2 for outcome in OUTCOMES)
        for row in rows
    )


def main():
    forecasts = read_rows("overnight_fallback_river.csv")
    parent = brier_score(forecasts, "")
    calibrated = brier_score(forecasts, "supervised_")
    print(f"Showdown forecasts: {len(forecasts):,} river decisions. Brier score {parent:.4f} to {calibrated:.4f}.")

    hands = read_rows("a_consistency_hands.csv")
    decisions = sum(int(row["decisions"]) for row in hands)
    net = sum(float(row["net_bb"]) for row in hands)
    big_pots = [row for row in hands if float(row["pot_bb"]) >= 100]
    net_big_pots = sum(float(row["net_bb"]) for row in big_pots)
    print(f"Final trial: {len(hands):,} hands, {decisions:,} decisions, {net:,.0f} BB net ({100 * net / len(hands):.2f} BB/100).")
    print(f"Pots of at least 100 BB: {len(big_pots)} hands, {net_big_pots:,.0f} BB net ({net_big_pots / net:.1%} of net loss).")


if __name__ == "__main__":
    main()
