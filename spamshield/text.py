"""Text normalisation shared by training and prediction."""
import re

URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
MONEY = re.compile(r"[£$€]\s?\d[\d,.]*")
PHONE = re.compile(r"\b\d{5,}\b")
NUMBER = re.compile(r"\b\d+\b")


def normalise(text):
    """Lowercase, and replace links, prices and numbers with fixed tokens.

    The exact number in a scam text changes every time, but the fact that
    there is a phone number or a price is a strong signal.
    """
    text = URL.sub(" urltoken ", text)
    text = MONEY.sub(" moneytoken ", text)
    text = PHONE.sub(" phonetoken ", text)
    text = NUMBER.sub(" numtoken ", text)
    return text.lower()
