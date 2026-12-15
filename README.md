# Facial Expression Lab (Application 3)

A teaching app for the Grovator / Grok Learning *Applied AI* course. Students go through the 4 steps of building an AI application: understand the problem, get data, train a CNN, then test and use it on a live camera. It uses the course's own model design (4 convolution layers, 7 emotions, FER2013 data).

## Two ways to use it

| | Who | Needs Python? |
|---|---|---|
| **`web/` folder** (static) | Students, in the LMS | No. Runs in any modern browser |
| **`app.py`** (Flask, optional) | Teacher or advanced students | Yes. Real Keras training |

### Put it on the LMS
1. Zip the `web/` folder contents so `index.html` is at the top level: `cd web && zip -r ../facial-expression-lms.zip . -x ".DS_Store"` (about 11 MB).
2. Upload and unzip it wherever your LMS hosts web content, or host the folder on any static host, then add the link or an `<iframe>` to the lesson. For the camera in an iframe, add `allow="camera"`.
3. The page must be served over **https** (or localhost) or browsers will block the camera. A laptop webcam is all that is needed. There is no photo upload.
4. It needs no internet after loading. TensorFlow.js is bundled in `web/lib/`.

I could not test on the Grovator LMS itself. If it only accepts SCORM packages, tell me and I will wrap the folder.

### Run on your own computer
```
cd web && python3 -m http.server 8000      # then open http://localhost:8000
```
(Opening `index.html` by double-click will not work: browsers block loading the model from a file.)

### Full Python version
```
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
ln -s /path/to/facial_expression/data data        # FER2013: data/train/<emotion>/*.png, data/test/...
.venv/bin/python train_model.py --epochs 30       # ~20 min on a laptop CPU, writes EmojiScavenger.keras
.venv/bin/python export_for_web.py               # refreshes web/data with the new model and results
.venv/bin/python app.py                          # optional server on http://localhost:5000
```

## What is real and what is not
- Every number shown comes from running code: Python measured the accuracy, confusion matrix and training curves (`web/data/results.json`), and the browser recomputes accuracy itself with the same weights (it matched Python to 7 decimal places).
- **Measured test accuracy of the shipped model: 61.6%** on 7,178 unseen pictures. The course quotes 73.5%; its own saved `EmojiScavenger.keras` measures 62.6% here. The page says so.
- The in-browser "Train" button does **fast training**: the CNN's convolution layers stay fixed and only the last layer learns from 420 pictures. Full from-scratch training (about 17 minutes of CPU here) is shown as recorded curves from a real run.

## Folder layout
```
emotion_core.py      the ML functions (load_dataset, preprocess, build_cnn, train, evaluate, detect_face, predict_emotion)
train_model.py       trains and saves EmojiScavenger.keras
export_for_web.py    turns the model + measured results into web/data
app.py               optional Flask server
test_predictions.py  checks face pictures and no-face pictures (needs the dataset)
web/                 the LMS package: index.html, styles.css, app.js, haar.js, lib/, data/
```

## Try this (5 experiments)
1. **Fewer vs more epochs.** In step 3d set epochs to 2, then 30. Watch validation accuracy and the gap to training accuracy.
2. **Overfitting.** Look at the recorded Python curves: where does the validation loss stop improving?
3. **Poor lighting.** Test the camera in a dim room, then with a lamp. Does the confidence change?
4. **Which emotions get mixed up?** Find the brightest squares off the diagonal in the confusion matrix. Why might sad and fearful be confused?
5. **Teach it.** Mark 5 wrong guesses as wrong, retrain, and compare accuracy before and after. Why does a few examples change so little?

## Privacy
Camera pictures stay in the page. Nothing is uploaded or stored. The camera starts only when a student clicks.
