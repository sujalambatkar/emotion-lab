"""Train the CNN from scratch on the real dataset and save the results.

    python train_model.py --epochs 25
Writes: EmojiScavenger.keras, training_history.json
"""
import argparse, json, time
import emotion_core as ec

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--per-class", type=int, default=None, help="use fewer pictures per emotion")
ap.add_argument("--out", default="EmojiScavenger.keras")
a = ap.parse_args()

X, y = ec.load_dataset("data", "train", a.per_class)
Xv, yv = ec.load_dataset("data", "test", a.per_class)
print("train", X.shape, "validation", Xv.shape, flush=True)
model = ec.build_cnn()
t0 = time.time()
def show(n, logs):
    print(f"epoch {n}: loss {logs['loss']:.3f} acc {logs['accuracy']:.3f} "
          f"val_loss {logs['val_loss']:.3f} val_acc {logs['val_accuracy']:.3f} "
          f"({time.time()-t0:.0f}s)", flush=True)
hist = ec.train(model, X, y, Xv, yv, epochs=a.epochs, on_epoch=show)
result = ec.evaluate(model, Xv, yv)
info = ec.save_model(model, a.out)
json.dump({"history": hist, "evaluation": result, "file": info, "epochs_run": len(hist["loss"]),
           "seconds": time.time() - t0}, open("training_history.json", "w"))
print("FINAL val accuracy", result["accuracy"], info, flush=True)
