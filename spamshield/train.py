"""Train both models, compare them and save the winner.

Usage: python -m spamshield.train
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data import ROOT, load_messages
from .text import normalise

MODEL_PATH = ROOT / "models" / "spamshield.joblib"
REPORT_DIR = ROOT / "results"
SEED = 42


def _tfidf():
    return TfidfVectorizer(preprocessor=normalise, ngram_range=(1, 2), sublinear_tf=True)


def candidates():
    """The two pipelines being compared."""
    return {
        "Multinomial Naive Bayes": Pipeline(
            [("tfidf", _tfidf()), ("model", MultinomialNB(alpha=0.1))]
        ),
        # LinearSVC has no predict_proba, so it is wrapped in a calibrator.
        "Linear SVM": Pipeline(
            [
                ("tfidf", _tfidf()),
                (
                    "model",
                    CalibratedClassifierCV(
                        LinearSVC(class_weight="balanced", random_state=SEED), cv=5
                    ),
                ),
            ]
        ),
    }


def train(save=True):
    frame = load_messages()
    x_train, x_test, y_train, y_test = train_test_split(
        frame["text"],
        frame["is_spam"],
        test_size=0.2,
        stratify=frame["is_spam"],
        random_state=SEED,
    )

    results, fitted = {}, {}
    for name, pipeline in candidates().items():
        cv_f1 = cross_val_score(pipeline, x_train, y_train, cv=5, scoring="f1").mean()
        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_test)
        fitted[name] = pipeline
        results[name] = {
            "cv_f1": round(float(cv_f1), 4),
            "accuracy": round(accuracy_score(y_test, predicted), 4),
            "precision": round(precision_score(y_test, predicted), 4),
            "recall": round(recall_score(y_test, predicted), 4),
            "f1": round(f1_score(y_test, predicted), 4),
        }

    # Chosen on cross-validation, so the test set stays untouched by the choice.
    best = max(results, key=lambda name: results[name]["cv_f1"])
    model = fitted[best]

    if save:
        MODEL_PATH.parent.mkdir(exist_ok=True)
        REPORT_DIR.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        report = {
            "messages": len(frame),
            "spam": int(frame["is_spam"].sum()),
            "test_messages": len(x_test),
            "best_model": best,
            "results": results,
        }
        (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        ConfusionMatrixDisplay.from_predictions(
            y_test, model.predict(x_test), display_labels=["ham", "spam"], cmap="Blues"
        )
        plt.title(f"{best}: test set")
        plt.tight_layout()
        plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=130)
        plt.close()
    return model, results, best


def main():
    _, results, best = train()
    print(f"{'Model':<26}{'CV F1':>8}{'Acc':>8}{'Prec':>8}{'Recall':>8}{'F1':>8}")
    for name, row in results.items():
        print(
            f"{name:<26}{row['cv_f1']:>8.4f}{row['accuracy']:>8.4f}"
            f"{row['precision']:>8.4f}{row['recall']:>8.4f}{row['f1']:>8.4f}"
        )
    print(f"\nSaved {best} to {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
