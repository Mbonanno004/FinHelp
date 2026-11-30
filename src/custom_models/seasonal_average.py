"""
Small comparison model: seasonal average, trained on only 100 people.

This is deliberately much simpler than the main neural network. It uses just TWO ideas:

  1. Recent average.  Start from what the person spent per category over their last
     3 months (the same idea as the "3-month average" baseline).
  2. Seasonal factor. Spending changes through the year (holidays, summer travel, ...).
     For every calendar month and category we learn ONE number: how much bigger or
     smaller than the recent average that month usually turns out to be.

        prediction = recent average  x  seasonal factor for (month, category)

What it does NOT have (compared with the main model): no layers or neurons, no
gradient descent, no dropout, no scale-free inputs, no income or trend information,
and it only looks at 3 months of history and 100 of the 350 training people.

Train it (takes well under a second):
    python -m src.custom_models.seasonal_average
"""

from pathlib import Path

import numpy as np

from src.data import CATEGORIES, Windows, load_splits

NAME = "Seasonal average (100 people)"
DESCRIPTION = ("3-month average per category x a learned per-month seasonal factor. "
               "Two steps, no neural network. Trained on only 100 people.")
HISTORY = 3                  # months of history it looks at (main model uses 6)
MAX_PEOPLE = 100             # how many training people to use (main model uses 350)
WEIGHTS_PATH = Path(__file__).resolve().parents[2] / "models" / "seasonal_average.npz"

N_CAT = len(CATEGORIES)


def recent_average(hist: np.ndarray) -> np.ndarray:
    """Step 1: average spending per category over the history window, shape (N, 11).
    (The last column of `hist` is income, so we keep only the first N_CAT columns.)"""
    return hist[:, :, :N_CAT].mean(axis=1)


def train(max_people: int = MAX_PEOPLE) -> dict:
    splits = load_splits(history=HISTORY)
    train_w = splits["train"]
    people = sorted(train_w.meta["sample_id"].unique())[:max_people]
    train_w = train_w.subset(train_w.meta["sample_id"].isin(people))

    base = recent_average(train_w.history)               # (N, 11) what we'd predict with no seasonality

    # Step 2: for each calendar month and category, factor = total actual / total predicted.
    # Adding up first and dividing once (instead of averaging many ratios) keeps tiny
    # base values from producing huge, unstable factors.
    factors = np.ones((12, N_CAT))                       # default 1.0 = "no seasonal change"
    for m in range(1, 13):
        rows = train_w.month == m
        actual_total = train_w.target[rows].sum(axis=0)
        base_total = base[rows].sum(axis=0)
        has_data = base_total > 0                        # avoid dividing by zero
        factors[m - 1, has_data] = actual_total[has_data] / base_total[has_data]

    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(WEIGHTS_PATH, factors=factors)
    return {"people": len(people), "examples": len(train_w), "saved to": str(WEIGHTS_PATH)}


def is_trained() -> bool:
    return WEIGHTS_PATH.exists()


def load():
    """Return a function: Windows -> predicted dollars, shape (N, 11)."""
    factors = np.load(WEIGHTS_PATH)["factors"]           # (12, 11)

    def predict(w: Windows) -> np.ndarray:
        return recent_average(w.history) * factors[w.month - 1]   # pick each row's month

    return predict


if __name__ == "__main__":
    print(train())
