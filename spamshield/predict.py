"""Classify a message and show which words drove the decision.

Usage: python -m spamshield.predict "Congratulations! You won a prize"
"""
import argparse
from functools import lru_cache

import joblib
import numpy as np

from .train import MODEL_PATH, train

READABLE = {
    "urltoken": "[link]",
    "moneytoken": "[price]",
    "phonetoken": "[phone number]",
    "numtoken": "[number]",
}


@lru_cache(maxsize=1)
def get_model():
    """Load the saved model, training it first if it is not there yet."""
    if not MODEL_PATH.exists():
        train()
    return joblib.load(MODEL_PATH)


def _word_weights(model):
    classifier = model.named_steps["model"]
    if hasattr(classifier, "calibrated_classifiers_"):
        return np.mean(
            [c.estimator.coef_.ravel() for c in classifier.calibrated_classifiers_],
            axis=0,
        )
    return classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]


def _readable(term):
    return " ".join(READABLE.get(word, word) for word in term.split())


def classify(text, top=5):
    """Return the label, spam probability and strongest spam signals."""
    if not text or not text.strip():
        raise ValueError("Message is empty")
    model = get_model()
    probability = float(model.predict_proba([text])[0, 1])
    vectoriser = model.named_steps["tfidf"]
    row = vectoriser.transform([text]).tocoo()
    names = vectoriser.get_feature_names_out()
    weights = _word_weights(model)
    scores = [(names[j], v * weights[j]) for j, v in zip(row.col, row.data)]
    signals = sorted((s for s in scores if s[1] > 0), key=lambda s: -s[1])[:top]
    is_spam = probability >= 0.5
    return {
        "label": "spam" if is_spam else "ham",
        "spam_probability": round(probability, 4),
        "signals": [_readable(term) for term, _ in signals] if is_spam else [],
    }


def main():
    parser = argparse.ArgumentParser(description="Check one message for spam.")
    parser.add_argument("message")
    result = classify(parser.parse_args().message)
    print(f"{result['label'].upper()}  (spam probability {result['spam_probability']:.1%})")
    if result["signals"]:
        print("Signals: " + ", ".join(result["signals"]))


if __name__ == "__main__":
    main()
