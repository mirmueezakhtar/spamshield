# SpamShield

SpamShield checks an SMS and tells you if it looks like spam, how sure it is, and which words gave it away. It works as a web app, a desktop window, a command line tool and a small JSON API.

![SpamShield checking a prize scam message](results/screenshot.png)

## Results

Two models are trained on the same data and compared on 1,032 messages they have never seen:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Multinomial Naive Bayes | 98.45% | 97.46% | 89.84% | 0.935 |
| **Linear SVM** | **99.42%** | **98.41%** | **96.88%** | **0.976** |

Only about 12% of the messages are spam, so accuracy alone is misleading: a model that always says "not spam" would already score about 88%. F1 is the number to look at. In cross-validation the two models are almost tied (F1 of 0.948 and 0.949), so part of the gap in this table comes from the particular test split.

![Confusion matrix](results/confusion_matrix.png)

## Run it

You need Python 3.11 or newer.

```bash
git clone https://github.com/mirmueezakhtar/spamshield.git
cd spamshield
pip install -r requirements.txt

python -m spamshield.train   # trains both models and saves the best one
python app.py                # web app on http://127.0.0.1:5000
```

Other ways to use it:

```bash
python gui.py                                                # desktop window
python -m spamshield.predict "You won a prize, call 09061701461"
pytest                                                       # tests
```

API:

```bash
curl -X POST http://127.0.0.1:5000/api/classify \
  -H "Content-Type: application/json" \
  -d '{"message": "You won a prize, call 09061701461"}'
```

The answer has `label`, `spam_probability` and `signals`.

## How it works

1. **Clean the data.** Repeated messages are removed before splitting, so the same text cannot be in both training and test data.
2. **Normalise.** Links, prices and phone numbers become fixed tokens. A scammer changes the number every time, but the presence of a phone number is still a clue.
3. **TF-IDF.** Each message becomes a vector of single words and word pairs, where rare and telling words weigh more.
4. **Classify.** The model with the best cross-validation F1 is saved. The SVM is wrapped in a calibrator because it does not give probabilities by itself.
5. **Explain.** Each word's TF-IDF value is multiplied by its weight in the model. The highest ones are shown as signals.

## Project structure

```
spamshield/    data loading, text cleaning, training, prediction
app.py         Flask web app and API
gui.py         Tkinter desktop app
data/          the dataset
results/       metrics and plots, written by the train command
tests/         pytest tests
```

## Limits

- The training messages are English and mostly from the UK and Singapore, collected before 2012. Newer scams, and messages in Urdu or Roman Urdu, will be missed more often.
- It is a learning project. Do not use it as your only protection against fraud.

## Data and licence

The data is the [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Tiago Almeida and José María Gómez Hidalgo, shared through the UCI Machine Learning Repository under CC BY 4.0. The code is under the [MIT licence](LICENSE).
