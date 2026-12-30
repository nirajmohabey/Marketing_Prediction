from collections import deque
from math import isfinite
from pickle import UnpicklingError
from threading import BoundedSemaphore, Lock
from time import monotonic

from flask import Flask, jsonify, render_template, request

if __package__:
    from . import util
else:
    import util


app = Flask(__name__)
app.config.update(DEBUG=False, MAX_CONTENT_LENGTH=4096)
_slots = BoundedSemaphore(2)
_recent = deque(maxlen=60)
_lock = Lock()


def load_model():
    return util.load_bundle()["model"]


@app.before_request
def require_artifact():
    if request.endpoint in {"index", "predict", "get_PROD_CD", "get_SLSMAN_CD"}:
        try:
            load_model()
        except (OSError, ValueError, TypeError, EOFError, ImportError, AttributeError, UnpicklingError):
            return jsonify(error="Sales model unavailable. Train the model and restart."), 503


@app.get("/product_code")
def get_PROD_CD():
    return jsonify(PROD_CD=util.get_PROD_CD())


@app.get("/salesman_code")
def get_SLSMAN_CD():
    return jsonify(SLSMAN_CD=util.get_SLSMAN_CD())


@app.get("/")
@app.get("/predict")
def index():
    return render_template("index.html", products=util.get_PROD_CD(), sellers=util.get_SLSMAN_CD())


def parse_features(form):
    fields = {"PROD_CD": 32, "SLSMAN_CD": 32, "PLAN_MONTH": 2, "TARGET_IN_EA": 20}
    if set(form) != set(fields) or any(
        len(form.getlist(key)) != 1 or not 1 <= len(form[key]) <= limit
        for key, limit in fields.items()
    ):
        raise ValueError
    product = util.get_PROD_CD().index(form["PROD_CD"])
    salesperson = util.get_SLSMAN_CD().index(form["SLSMAN_CD"])
    month = int(form["PLAN_MONTH"])
    target = float(form["TARGET_IN_EA"])
    if not 1 <= month <= 12 or not isfinite(target) or not 0 <= target <= 1_000_000_000:
        raise ValueError
    return [product, salesperson, month, target]


@app.post("/predict")
def predict():
    with _lock:
        now = monotonic()
        if len(_recent) == _recent.maxlen and now - _recent[0] < 60:
            return jsonify(error="Try again later"), 429
        _recent.append(now)
    if request.content_length is not None and request.content_length > app.config["MAX_CONTENT_LENGTH"]:
        return jsonify(error="Request too large"), 413
    if request.mimetype != "application/x-www-form-urlencoded":
        return jsonify(error="Expected an encoded form"), 415
    if not _slots.acquire(blocking=False):
        return jsonify(error="Prediction busy"), 429
    try:
        try:
            features = parse_features(request.form)
        except ValueError:
            return jsonify(error="Invalid prediction fields"), 400
        try:
            prediction = float(load_model().predict([features])[0])
            if not isfinite(prediction):
                raise ValueError("Nonfinite estimate")
        except (ValueError, IndexError, TypeError, RuntimeError, OverflowError):
            return jsonify(error="Prediction unavailable"), 503
        return render_template("index.html", products=util.get_PROD_CD(), sellers=util.get_SLSMAN_CD(),
                               prediction_text=f"Achievement {round(prediction, 3)}",
                           latest=util.get_latest_sale(request.form["PROD_CD"], request.form["SLSMAN_CD"]))
    finally:
        _slots.release()


if __name__ == "__main__":
    from waitress import serve

    load_model()
    serve(app, host="127.0.0.1", port=5000, threads=4, connection_limit=32,
          max_request_body_size=app.config["MAX_CONTENT_LENGTH"])
