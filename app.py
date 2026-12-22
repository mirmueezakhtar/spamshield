"""SpamShield web app. Run `python app.py` and open http://127.0.0.1:5000"""
from flask import Flask, jsonify, render_template, request

from spamshield.predict import classify

MAX_LENGTH = 2000
app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html", max_length=MAX_LENGTH)


@app.post("/api/classify")
def api_classify():
    payload = request.get_json(silent=True)
    message = payload.get("message") if isinstance(payload, dict) else None
    if not isinstance(message, str) or not message.strip():
        return jsonify(error="Send a non-empty 'message'."), 400
    if len(message) > MAX_LENGTH:
        return jsonify(error=f"Message is longer than {MAX_LENGTH} characters."), 400
    return jsonify(classify(message))


if __name__ == "__main__":
    app.run()
