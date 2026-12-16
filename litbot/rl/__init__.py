"""Stretch goal: a linear value function trained from self-play outcomes."""

from litbot.rl.value import (
    LinearValue,
    evaluate_model,
    features,
    train_and_validate,
    train_from_games,
)

__all__ = [
    "LinearValue",
    "evaluate_model",
    "features",
    "train_and_validate",
    "train_from_games",
]
