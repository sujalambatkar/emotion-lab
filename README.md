# Emotion Lab

A web page that helps 6th graders understand machine learning. Students teach a computer to recognise four facial expressions (happy, sad, angry, surprised), then test it live on video.

## Run it

You need Python 3 and a webcam.

- **Mac:** double-click `start.command`.
- **Any system:** run `python3 -m http.server 8765` in this folder, then open http://localhost:8765

## How to use it

1. **Teach:** start the camera and hold each feeling's button to collect about 30 pictures. Press **Train the computer**.
2. **Test:** make a face at the camera. The guess updates live, and each one stays on screen for at least 2 seconds.

Fill the oval with your face and make big, clear expressions. The computer will sometimes guess wrong, which is worth discussing in class.

## How it works

A small neural network, already trained on face pictures, turns each picture into 1,024 numbers. Training in the browser learns which numbers go with which feeling. Pictures stay on your computer and are not saved or uploaded.

## Files

- `index.html`: the page
- `model.js`, `weights.bin`: the pre-trained layers
- `tf.min.js`: [TensorFlow.js](https://github.com/tensorflow/tfjs) 4.22.0 (Apache-2.0)
