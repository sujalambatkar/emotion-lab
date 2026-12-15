"""Optional Python server: the SAME pipeline as the web page, but running real
Keras training on the server. Teachers can use it for full live training.

    pip install -r requirements.txt
    python app.py          then open http://localhost:5000

The LMS version does NOT need this file: it is the static folder web/.
Endpoints
    GET  /api/dataset               counts per emotion
    POST /api/train {epochs}        start training in the background
    GET  /api/train/status          live epoch / loss / accuracy numbers
    GET  /api/evaluate              real accuracy + confusion matrix
    POST /api/predict (image file)  face box + emotion + scores, or "no face found"
Nothing a student sends is stored: pictures are read from memory and thrown away.
"""
import threading
import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
import emotion_core as ec

app = Flask(__name__, static_folder="web", static_url_path="")
STATE = {"model": None, "running": False, "history": [], "error": None}


def get_model():
    if STATE["model"] is None:
        STATE["model"] = ec.keras.models.load_model("EmojiScavenger.keras", compile=False)
    return STATE["model"]


@app.get("/")
def home():
    return send_from_directory("web", "index.html")


@app.get("/api/dataset")
def dataset():
    return jsonify(ec.count_per_class("data"))


def _train_job(epochs):
    try:
        X, y = ec.load_dataset("data", "train")
        Xv, yv = ec.load_dataset("data", "test")
        model = ec.build_cnn()
        STATE["history"] = []
        ec.train(model, X, y, Xv, yv, epochs, on_epoch=lambda n, logs: STATE["history"].append({"epoch": n, **logs}))
        ec.save_model(model, "EmojiScavenger.keras")
        STATE["model"] = model
    except Exception as e:           # show the problem to the student instead of hiding it
        STATE["error"] = str(e)
    STATE["running"] = False


@app.post("/api/train")
def train():
    if STATE["running"]:
        return jsonify({"error": "training is already running"}), 409
    epochs = int((request.get_json(silent=True) or {}).get("epochs", 10))
    STATE.update(running=True, error=None)
    threading.Thread(target=_train_job, args=(epochs,), daemon=True).start()
    return jsonify({"started": True, "epochs": epochs})


@app.get("/api/train/status")
def status():
    return jsonify({"running": STATE["running"], "history": STATE["history"], "error": STATE["error"]})


@app.get("/api/evaluate")
def evaluate():
    X, y = ec.load_dataset("data", "test")
    return jsonify(ec.evaluate(get_model(), X, y))


@app.post("/api/predict")
def predict():
    data = np.frombuffer(request.files["image"].read(), np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "that file is not a picture"}), 400
    result = ec.predict_emotion(get_model(), frame)
    return jsonify(result or {"message": "no face found"})


if __name__ == "__main__":
    app.run(port=5000)
