"""Turn the Python results into the static web package in web/.

    python export_for_web.py [--model EmojiScavenger.keras] [--history training_history.json]

Writes into web/data/ :
    weights.bin        the CNN weights as plain 32-bit numbers (loaded by TensorFlow.js)
    face_cascade.json  OpenCV's face finder, converted so the browser can run it
    samples.bin        a few real dataset pictures (so students can see and fine-tune on them)
    results.json       numbers measured by Python: accuracy, confusion matrix, curves, counts, ...

Every number in results.json is measured here, never typed in by hand.
"""
import argparse, json, os, sys
import xml.etree.ElementTree as ET
import numpy as np
import cv2
import emotion_core as ec

OUT = "web/data"


def convert_cascade():
    """OpenCV's Haar face finder (XML) -> a compact JSON the browser can read."""
    xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    root = ET.parse(xml).getroot().find("cascade")
    feats = []
    for f in root.find("features"):
        flat = []
        for r in f.find("rects"):
            x, y, w, h, wt = r.text.strip().rstrip(".").split()
            flat += [int(x), int(y), int(w), int(h), float(wt.rstrip("."))]
        feats.append(flat)
    stages = []
    for s in root.find("stages"):
        weak = []
        for wc in s.find("weakClassifiers"):
            nodes = wc.find("internalNodes").text.split()
            leaves = wc.find("leafValues").text.split()
            weak.append([int(nodes[2]), float(nodes[3]), float(leaves[0]), float(leaves[1])])
        stages.append({"threshold": float(s.find("stageThreshold").text), "weak": weak})
    return {"size": 24, "features": feats, "stages": stages}


def pack_weights(model):
    """All weights, one after another, as float32 (order = layer order)."""
    parts, shapes = [], []
    for layer in model.layers:
        for w in layer.get_weights():
            parts.append(w.astype("<f4").ravel())
            shapes.append(list(w.shape))
    return np.concatenate(parts).tobytes(), shapes


def pick_samples(per_class_train, per_class_test):
    """Real pictures from the dataset (random but repeatable)."""
    Xtr, ytr = ec.load_dataset("data", "train", per_class_train, seed=1)
    Xte, yte = ec.load_dataset("data", "test", per_class_test, seed=2)
    to_u8 = lambda X: np.round(X[..., 0] * 255).astype("uint8")
    return to_u8(Xtr), ytr, to_u8(Xte), yte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EmojiScavenger.keras")
    ap.add_argument("--history", default="training_history.json")
    ap.add_argument("--course-model", default=None, help="the course's own EmojiScavenger.keras (for comparison)")
    ap.add_argument("--train-samples", type=int, default=60, help="per emotion")
    ap.add_argument("--test-samples", type=int, default=40, help="per emotion")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    model = ec.keras.models.load_model(a.model, compile=False)
    weights, shapes = pack_weights(model)
    open(f"{OUT}/weights.bin", "wb").write(weights)

    json.dump(convert_cascade(), open(f"{OUT}/face_cascade.json", "w"), separators=(",", ":"))

    Xtr, ytr, Xte, yte = pick_samples(a.train_samples, a.test_samples)
    # layout: train pictures, train labels, test pictures, test labels
    blob = Xtr.tobytes() + ytr.astype("uint8").tobytes() + Xte.tobytes() + yte.astype("uint8").tobytes()
    open(f"{OUT}/samples.bin", "wb").write(blob)

    # Real evaluation on the FULL held-out test folder
    Xfull, yfull = ec.load_dataset("data", "test")
    evaluation = ec.evaluate(model, Xfull, yfull)
    # The same evaluation on just the small sample set, so the browser can check its own maths
    Xs = Xte.astype("float32")[..., None] / 255.0
    sample_eval = ec.evaluate(model, Xs, yte)
    sample_probs = model.predict(Xs[:20], verbose=0).tolist()

    hist = json.load(open(a.history)) if os.path.exists(a.history) else None
    results = {
        "emotions": ec.EMOTIONS,
        "class_counts": ec.count_per_class("data"),
        "weight_shapes": shapes,
        "layers": ec.model_summary_rows(model),
        "total_params": int(model.count_params()),
        "model_file": {"name": os.path.basename(a.model), "bytes": os.path.getsize(a.model)},
        "evaluation": evaluation,
        "sample_evaluation": sample_eval,
        "sample_probs_first20": sample_probs,
        "n_train_samples": int(len(ytr)), "n_test_samples": int(len(yte)),
        "training": hist,
        "course_reference_accuracy": 0.735,   # the number quoted in the course slides, shown only as a reference
    }
    if a.course_model:
        cm = ec.load_course_model(a.course_model)
        results["course_model_evaluation"] = ec.evaluate(cm, Xfull, yfull)
    json.dump(results, open(f"{OUT}/results.json", "w"))
    print("exported. test accuracy (full test folder):", evaluation["accuracy"])


if __name__ == "__main__":
    main()
