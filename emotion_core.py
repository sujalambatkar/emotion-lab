"""
emotion_core.py  -  the machine-learning part of the Facial Expression app.

Everything a student needs to understand is in this one file, as small
functions with plain names. The web page (app.py) only CALLS these functions.

The model is the same CNN as the Grovator / Grok Learning course
(`train.py` / `test.py`), and the dataset is the same FER2013 folder layout:

    data/train/<emotion>/*.png     (48 x 48 grayscale faces)
    data/test/<emotion>/*.png
"""
import os

# The course uses `tensorflow.keras` (Keras 2). Newer TensorFlow ships Keras 3,
# so we ask for the classic one. This must happen BEFORE importing tensorflow.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import glob
import json
import time
import zipfile

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

keras = tf.keras

# ---------------------------------------------------------------- settings --
# Folder names are in alphabetical order. This is the SAME order the course's
# flow_from_directory() uses, so class 0 = angry, 1 = disgusted, and so on.
EMOTIONS = ["angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"]
IMG_SIZE = 48          # every face is shrunk to 48 x 48 pixels
BATCH_SIZE = 64        # how many pictures the model studies at once

# OpenCV ships a ready-made face finder (a "Haar cascade"), same as the course.
_FACE_FINDER = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


# ------------------------------------------------------------ 1. the data --
def load_dataset(data_dir, split="train", max_per_class=None, seed=0):
    """Read the pictures of one split ('train' or 'test') into NumPy arrays.

    Returns
        X: array (n, 48, 48, 1) of pixel values between 0 and 1
        y: array (n,) of class numbers (0 = angry ... 6 = surprised)
    Use max_per_class to load only a few pictures per emotion (fast mode).
    """
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for number, emotion in enumerate(EMOTIONS):
        files = sorted(glob.glob(os.path.join(data_dir, split, emotion, "*")))
        if max_per_class and len(files) > max_per_class:
            files = list(rng.choice(files, max_per_class, replace=False))
        for path in files:
            images.append(preprocess(np.array(Image.open(path).convert("L"))))
            labels.append(number)
    X = np.array(images, dtype="float32")[..., None]
    return X, np.array(labels, dtype="int64")


def count_per_class(data_dir):
    """How many pictures does each emotion have? (for the bar chart)"""
    out = {}
    for split in ("train", "test"):
        out[split] = {e: len(glob.glob(os.path.join(data_dir, split, e, "*")))
                      for e in EMOTIONS}
    return out


def preprocess(gray_face):
    """Make one face ready for the model.

    1. resize to 48 x 48 pixels (the model only accepts this size)
    2. divide by 255 so every pixel is a number between 0 (black) and 1 (white)
    """
    small = cv2.resize(gray_face, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return small.astype("float32") / 255.0


# ---------------------------------------------------------- 2. the model ----
def build_cnn():
    """The CNN from the course, layer by layer."""
    model = keras.Sequential([
        # Look for tiny details (edges, corners) in the picture
        keras.layers.Conv2D(32, (3, 3), activation="relu", input_shape=(48, 48, 1)),
        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),          # keep the strongest signals
        keras.layers.Dropout(0.25),                 # randomly "forget" some, to avoid memorising
        # Combine details into bigger shapes (an eye, a mouth)
        keras.layers.Conv2D(128, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(128, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Dropout(0.25),
        # Put all the clues in one long list and decide
        keras.layers.Flatten(),
        keras.layers.Dense(1024, activation="relu"),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(len(EMOTIONS), activation="softmax"),  # 7 scores that add up to 1
    ])
    # (the "legacy" Adam is the same algorithm, just faster on Apple chips)
    adam = getattr(keras.optimizers, "legacy", keras.optimizers).Adam
    model.compile(loss="categorical_crossentropy",
                  optimizer=adam(learning_rate=0.001),
                  metrics=["accuracy"])
    return model


def load_course_model(keras_file):
    """Load the course's EmojiScavenger.keras.

    That file was saved by an older Keras, whose weight layout newer versions
    cannot read. So we build the same CNN and copy the weights in by hand.
    """
    model = build_cnn()
    import h5py
    with zipfile.ZipFile(keras_file) as z, z.open("model.weights.h5") as f:
        with h5py.File(f, "r") as h5:
            # layers that own weights, in order: conv2d ... conv2d_3, dense, dense_1
            names = ["conv2d", "conv2d_1", "conv2d_2", "conv2d_3", "dense", "dense_1"]
            layers = [l for l in model.layers if l.weights]
            for layer, name in zip(layers, names):
                group = h5["_layer_checkpoint_dependencies\\" + name + "/vars"]
                layer.set_weights([group["0"][()], group["1"][()]])
    return model


def model_summary_rows(model):
    """The model as a plain list, for drawing a friendly diagram."""
    rows = []
    for layer in model.layers:
        rows.append({
            "name": layer.__class__.__name__,
            "output": [d for d in layer.output.shape[1:]],
            "params": int(layer.count_params()),
        })
    return rows


# -------------------------------------------------------- 3. training -------
def train(model, X_train, y_train, X_val, y_val, epochs=10, on_epoch=None):
    """Teach the model. Each 'epoch' is one full pass over the training pictures.

    on_epoch(epoch_number, {"loss":..,"accuracy":..,"val_loss":..,"val_accuracy":..})
    is called after every epoch so a web page can draw live charts.
    Returns the history (lists of numbers per epoch).
    """
    class Report(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if on_epoch:
                on_epoch(epoch + 1, {k: float(v) for k, v in (logs or {}).items()})

    # Same helpers as the course: stop early when it stops improving.
    callbacks = [Report(),
                 keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                               restore_best_weights=True)]
    history = model.fit(X_train, keras.utils.to_categorical(y_train, len(EMOTIONS)),
                        batch_size=BATCH_SIZE, epochs=epochs, verbose=0,
                        validation_data=(X_val, keras.utils.to_categorical(y_val, len(EMOTIONS))),
                        callbacks=callbacks)
    return {k: [float(v) for v in vals] for k, vals in history.history.items()}


# ------------------------------------------------------- 4. evaluating ------
def evaluate(model, X, y):
    """Test the model on pictures it has NEVER trained on.

    Returns the real measured accuracy, a confusion matrix
    (rows = true emotion, columns = what the model said) and
    the accuracy for each emotion separately.
    """
    probs = model.predict(X, batch_size=256, verbose=0)
    guess = probs.argmax(axis=1)
    n = len(EMOTIONS)
    matrix = np.zeros((n, n), dtype=int)
    for true, said in zip(y, guess):
        matrix[true, said] += 1
    per_class = {EMOTIONS[i]: float(matrix[i, i] / max(matrix[i].sum(), 1)) for i in range(n)}
    loss = float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-7, 1))))
    return {"accuracy": float((guess == y).mean()), "loss": loss,
            "confusion_matrix": matrix.tolist(), "per_class_accuracy": per_class,
            "n_images": int(len(y))}


def save_model(model, path="EmojiScavenger.keras"):
    model.save(path)
    return {"file": os.path.basename(path), "bytes": os.path.getsize(path)}


# ------------------------------------------------- 5. faces and predicting ---
def detect_face(frame_bgr):
    """Find the biggest face in a camera picture. Returns (x, y, w, h) or None."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = _FACE_FINDER.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return int(x), int(y), int(w), int(h)


def predict_emotion(model, frame_bgr):
    """Picture in -> {"box":..., "emotion":..., "scores": {...}} or None if no face."""
    box = detect_face(frame_bgr)
    if box is None:
        return None
    x, y, w, h = box
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    face = preprocess(gray[y:y + h, x:x + w])
    probs = model.predict(face[None, :, :, None], verbose=0)[0]
    return {"box": [x, y, w, h],
            "emotion": EMOTIONS[int(probs.argmax())],
            "scores": {e: float(p) for e, p in zip(EMOTIONS, probs)}}


def feature_maps(model, gray_face_48, layer_index):
    """What does one layer 'see'? Returns its feature maps as (h, w, channels)."""
    probe = keras.Model(model.inputs, model.layers[layer_index].output)
    return probe.predict(gray_face_48[None, :, :, None], verbose=0)[0]
