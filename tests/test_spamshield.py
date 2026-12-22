import pytest

from app import app
from spamshield.data import load_messages
from spamshield.predict import classify
from spamshield.text import normalise

SPAM = "URGENT! You have won a £1000 prize. Call 09061701461 now to claim."
HAM = "Class is moved to 11 tomorrow, can you bring my notes?"


def test_data_has_no_duplicates():
    frame = load_messages()
    assert len(frame) > 5000
    assert not frame["text"].duplicated().any()
    assert set(frame["is_spam"]) == {0, 1}


def test_normalise_replaces_links_prices_and_numbers():
    result = normalise("Win £500 at www.example.com or call 09061701461")
    assert result.split() == ["win", "moneytoken", "at", "urltoken", "or", "call", "phonetoken"]


def test_spam_and_ham():
    spam, ham = classify(SPAM), classify(HAM)
    assert spam["label"] == "spam" and spam["signals"]
    assert ham["label"] == "ham" and ham["signals"] == []


def test_empty_message_is_rejected():
    with pytest.raises(ValueError):
        classify("   ")


def test_api():
    client = app.test_client()
    assert client.get("/").status_code == 200
    assert client.post("/api/classify", json={"message": SPAM}).get_json()["label"] == "spam"


@pytest.mark.parametrize("payload", [{}, {"message": ""}, {"message": 5}, [], {"message": "x" * 2001}])
def test_api_rejects_bad_input(payload):
    assert app.test_client().post("/api/classify", json=payload).status_code == 400
