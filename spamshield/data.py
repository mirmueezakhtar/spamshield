"""Load and clean the SMS Spam Collection."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "sms_spam.tsv"


def load_messages(path=DATA_PATH):
    """Return a frame with `text` and `is_spam` (0 or 1), without duplicates.

    About 400 messages appear more than once. They are dropped before the
    train/test split so that the same text cannot land on both sides.
    """
    frame = pd.read_csv(
        path, sep="\t", names=["label", "text"], quoting=3, encoding="utf-8"
    )
    frame["text"] = frame["text"].str.strip()
    frame = frame.drop_duplicates(subset="text").reset_index(drop=True)
    frame["is_spam"] = (frame["label"] == "spam").astype(int)
    return frame[["text", "is_spam"]]
