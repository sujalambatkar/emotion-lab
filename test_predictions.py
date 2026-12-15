"""Check predict_emotion() on whole pictures (face + background), including pictures with NO face.

Real dataset faces are placed on a larger scene (the way a camera would see them),
then emotion_core.predict_emotion() must find the face and name the emotion.
"""
import glob, json, os, cv2, numpy as np
import emotion_core as ec

os.makedirs("test_images", exist_ok=True)
model = ec.keras.models.load_model("EmojiScavenger.keras", compile=False)
rng = np.random.default_rng(7)

def scene(face48, size=480):
    """Put a 48x48 dataset face on a 4:3 picture, with some surroundings."""
    big = cv2.resize(face48, (200, 200), interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(big, 60, 60, 60, 60, cv2.BORDER_REPLICATE)
    bg = np.full((360, 480), 120, np.uint8); bg += (np.linspace(0, 40, 480)[None, :]).astype(np.uint8)
    y, x = (360 - padded.shape[0]) // 2, (480 - padded.shape[1]) // 2
    bg[max(y, 0):max(y, 0) + padded.shape[0], max(x, 0):max(x, 0) + padded.shape[1]] = padded[:360, :480]
    return cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)

rows = []
cases = []
for emo in ec.EMOTIONS:
    files = sorted(glob.glob(f"data/test/{emo}/*"))
    for f in [files[3], files[40]][:2 if emo in ("happy", "sad", "surprised", "angry") else 1]:
        cases.append((emo, f))
for k, (emo, f) in enumerate(cases):
    img = scene(cv2.imread(f, 0)); path = f"test_images/face_{k:02d}_{emo}.png"; cv2.imwrite(path, img)
    cases[k] = (emo, path)
# pictures with no face
noface = {"noise": rng.integers(0, 255, (360, 480, 3), dtype=np.uint8),
          "plain_gray": np.full((360, 480, 3), 128, np.uint8),
          "gradient": np.repeat(np.tile(np.linspace(0, 255, 480).astype(np.uint8), (360, 1))[..., None], 3, 2)}
for name, img in noface.items():
    path = f"test_images/noface_{name}.png"; cv2.imwrite(path, img); cases.append(("(no face)", path))

print(f"{'file':32} {'true':10} {'said':10} {'confidence':>10}  result")
good = found = n_face = 0
out = []
for true, path in cases:
    r = ec.predict_emotion(model, cv2.imread(path))
    name = os.path.basename(path)
    if r is None:
        said, conf, res = "no face found", "-", ("OK" if true == "(no face)" else "MISSED FACE")
    else:
        said, conf = r["emotion"], f"{max(r['scores'].values()):.0%}"
        res = "wrong (no face there!)" if true == "(no face)" else ("correct" if said == true else "different")
    if true != "(no face)":
        n_face += 1; found += r is not None; good += (r is not None and said == true)
    print(f"{name:32} {true:10} {said:10} {conf:>10}  {res}")
    out.append({"file": name, "true": true, "said": said, "conf": conf, "result": res})
print(f"\nfaces found: {found}/{n_face}   correct emotion: {good}/{n_face}   no-face pictures handled: "
      f"{sum(o['said']=='no face found' for o in out if o['true']=='(no face)')}/{len(noface)}")
json.dump(out, open("test_images/python_results.json", "w"), indent=1)
